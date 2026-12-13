"""Loop training model pembanding.

Sama dengan model usulan (agar adil): data dan window, ukuran batch, jumlah window per epoch, jumlah epoch
maksimum, early stopping (patience) pada subset validasi yang sama, seed, AMP, checkpoint terbaik/terakhir.
Mengikuti paper/kode resmi masing-masing: optimizer, learning rate, jadwal lr (lradj), loss, gradient clipping.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

import config as C
from pipelines.baselines.common import amp_dtype, forecast_loss, make_optimizer, make_scheduler
from pipelines.common import paths as P
from pipelines.common.logging_utils import log


class BaselineTrainer:
    def __init__(self, model, data, run: str, name: str, model_kwargs: dict):
        self.model, self.data, self.run, self.name = model, data, run, name
        self.model_kwargs = model_kwargs
        self.cfg = C.BASELINES[name]
        self.loss_name = self.cfg["loss"]
        self.optim_cfg = self.cfg["optim"]
        self.dev = data.device
        tc = C.TRAIN
        self.q = torch.tensor(C.MODEL["quantiles"], device=self.dev)
        self.rng = np.random.default_rng(tc["seed"])
        self.w_train = data.windows("train")
        w_val = data.windows("val")
        if len(w_val) > tc["val_samples"]:          # subset validasi identik dengan model usulan (seed sama)
            w_val = w_val[np.sort(self.rng.choice(len(w_val), tc["val_samples"], replace=False))]
        self.w_val = w_val
        self.steps_per_epoch = max(1, min(tc["samples_per_epoch"], len(self.w_train)) // tc["batch_size"])
        self.micro = int(self.cfg.get("micro_batch") or tc["batch_size"])
        self.opt = make_optimizer(model, self.optim_cfg)
        self.sched = make_scheduler(self.opt, self.optim_cfg, self.steps_per_epoch, tc["epochs"])
        self.amp = amp_dtype() if self.dev.type == "cuda" else None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp == torch.float16)
        self.mdir, self.tdir = P.model_dir(run), P.train_dir(run)
        self.mdir.mkdir(parents=True, exist_ok=True)
        self.tdir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []
        self.best, self.wait, self.start_epoch, self.step = float("inf"), 0, 1, 0

    # ------------------------------------------------------------------ core
    def _forward(self, b):
        if self.amp is not None:
            with torch.autocast(device_type="cuda", dtype=self.amp):
                return self.model(b)
        return self.model(b)

    def _step(self, w: np.ndarray, id_dropout: float):
        """Satu langkah optimizer pada batch w; dengan micro-batch, gradien diakumulasi dan loss diberi
        bobot jumlah titik teramati sehingga setara dengan loss rata-rata batch penuh."""
        bats = [self.data.batch(w[j:j + self.micro], train=True, id_dropout=id_dropout)
                for j in range(0, len(w), self.micro)]
        n_valid = [b["y_valid"].float().sum() for b in bats]
        n_tot = torch.stack(n_valid).sum().clamp_min(1.0)
        lf_sum = torch.zeros((), device=self.dev)
        aux_sum = torch.zeros((), device=self.dev)
        self.opt.zero_grad(set_to_none=True)
        for b, nv in zip(bats, n_valid):
            out = self._forward(b)
            lf = forecast_loss(self.loss_name, out, b, self.q, self.model.y_sd) * (nv.clamp_min(1.0) / n_tot)
            aux = out["aux"] * (len(b["y"]) / len(w)) if out["aux"] is not None else torch.zeros((), device=self.dev)
            self.scaler.scale(lf + aux).backward()
            lf_sum, aux_sum = lf_sum + lf.detach(), aux_sum + aux.detach()
        return lf_sum + aux_sum, lf_sum, aux_sum

    @torch.no_grad()
    def evaluate(self, windows: np.ndarray, bs: int | None = None) -> dict:
        """Loss validasi = kriteria forecast model itu sendiri (tanpa regularisasi), plus MAE siang."""
        self.model.eval()
        bs = bs or getattr(self.model, "eval_batch_size", None) or C.FORECAST["batch_size"]
        tot = {"loss": 0.0, "n": 0.0, "ae": 0.0, "n_day": 0.0, "ae_kw": 0.0}
        for i in range(0, len(windows), bs):
            b = self.data.batch(windows[i:i + bs])
            out = self._forward(b)
            n = float(b["y_valid"].float().sum())
            tot["loss"] += float(forecast_loss(self.loss_name, out, b, self.q, self.model.y_sd)) * max(n, 1.0)
            tot["n"] += n
            med = out["q"][..., len(self.q) // 2]
            md = b["m"] * b["y_valid"].float()
            ae = (med - b["y"]).abs() * md
            tot["ae"] += float(ae.sum())
            tot["ae_kw"] += float((ae * b["kwp"][:, None]).sum())
            tot["n_day"] += float(md.sum())
        self.model.train()
        return {"loss": tot["loss"] / max(tot["n"], 1), "mae_day_cf": tot["ae"] / max(tot["n_day"], 1),
                "mae_day_kw": tot["ae_kw"] / max(tot["n_day"], 1)}

    # ------------------------------------------------------------------ checkpoints
    def _payload(self, epoch: int, val: float) -> dict:
        return {"model": self.model.state_dict(), "model_type": self.name, "model_kwargs": self.model_kwargs,
                "epoch": epoch, "val_loss": val, "config": C.snapshot(), "stats": self.data.stats,
                "grid": self.data.grid}

    def save_last(self, epoch: int, val: float) -> None:
        p = self._payload(epoch, val)
        p.update({"optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
                  "scaler": self.scaler.state_dict(), "best": self.best, "wait": self.wait,
                  "history": self.history, "step": self.step,
                  "rng": self.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None})
        tmp = self.mdir / "last.pt.tmp"
        torch.save(p, tmp)
        tmp.replace(self.mdir / "last.pt")

    def resume(self) -> None:
        path = self.mdir / "last.pt"
        if not path.exists():
            log.warning("Tidak ada %s; training dimulai dari awal", path)
            return
        ck = torch.load(path, map_location=self.dev, weights_only=False)
        if ck.get("model_type") != self.name:
            raise SystemExit(f"{path} milik model '{ck.get('model_type')}', bukan '{self.name}'")
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        self.best, self.wait, self.history, self.step = ck["best"], ck["wait"], ck["history"], ck["step"]
        self.rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        self.start_epoch = ck["epoch"] + 1
        log.info("Melanjutkan dari epoch %d (val terbaik %.5f)", ck["epoch"], self.best)

    # ------------------------------------------------------------------ fit
    def fit(self) -> dict:
        tc = C.TRAIN
        bs = tc["batch_size"]
        clip = self.optim_cfg.get("grad_clip")
        log.info("Window train: %d | val (early stopping): %d | %d langkah/epoch x maks %d epoch | "
                 "loss %s | %s lr %.1e (lradj %s)%s%s", len(self.w_train), len(self.w_val), self.steps_per_epoch,
                 tc["epochs"], self.loss_name, self.optim_cfg.get("name", "adam"), self.optim_cfg["lr"],
                 self.optim_cfg.get("lradj"), f" | clip {clip}" if clip else "",
                 f" | micro-batch {self.micro} (akumulasi gradien)" if self.micro < bs else "")
        self.model.train()
        for epoch in range(self.start_epoch, tc["epochs"] + 1):
            t_ep = time.time()
            n = self.steps_per_epoch * bs
            pick = self.rng.choice(len(self.w_train), size=n, replace=n > len(self.w_train))
            agg = torch.zeros(3, device=self.dev)
            n_b = 0
            for it in range(self.steps_per_epoch):
                total, lf, aux = self._step(self.w_train[pick[it * bs:(it + 1) * bs]], tc["id_dropout"])
                if clip:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.sched.step()
                self.step += 1
                agg += torch.stack([total, lf, aux]).float()
                n_b += 1
                if tc["log_every"] and (it + 1) % tc["log_every"] == 0:
                    a = (agg / n_b).tolist()
                    log.info("  epoch %d langkah %d/%d loss %.5f lr %.2e | %.0f window/s", epoch, it + 1,
                             self.steps_per_epoch, a[0], self.sched.get_last_lr()[0],
                             (it + 1) * bs / (time.time() - t_ep))
            tr = (agg / max(n_b, 1)).tolist()
            val = self.evaluate(self.w_val)
            improved = val["loss"] < self.best
            if improved:
                self.best, self.wait = val["loss"], 0
                torch.save(self._payload(epoch, val["loss"]), self.mdir / "best.pt")
            else:
                self.wait += 1
            row = {"epoch": epoch, "train_loss": tr[0], "train_forecast_loss": tr[1], "train_aux": tr[2],
                   "val_loss": val["loss"], "val_mae_day_cf": val["mae_day_cf"], "val_mae_day_kw": val["mae_day_kw"],
                   "lr": self.sched.get_last_lr()[0], "seconds": time.time() - t_ep, "best": improved}
            self.history.append(row)
            pd.DataFrame(self.history).to_csv(self.tdir / "history.csv", index=False)
            self.save_last(epoch, val["loss"])
            log.info("Epoch %d/%d | train %.5f | val %s %.5f | val MAE siang %.4f cf (%.3f kW) | %.0f s%s",
                     epoch, tc["epochs"], tr[0], self.loss_name, val["loss"], val["mae_day_cf"],
                     val["mae_day_kw"], row["seconds"], " *terbaik*" if improved else "")
            if self.wait >= tc["patience"]:
                log.info("Early stopping: val tidak membaik selama %d epoch", tc["patience"])
                break
        return {"best_val_loss": self.best, "epochs_run": len(self.history)}
