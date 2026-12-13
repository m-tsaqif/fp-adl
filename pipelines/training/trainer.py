"""Loop training (Algorithm 1 pada kajian_teoritis.tex) dengan AdamW, warmup + cosine, AMP,
gradient clipping, early stopping, checkpoint terbaik/terakhir, dan history per epoch.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log
from pipelines.model.losses import kl_uniform, pinball_loss, tv_loss


def amp_dtype():
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(C.TRAIN["amp_dtype"])


def horizon_weight(m: torch.Tensor) -> torch.Tensor:
    eps = C.TRAIN["night_weight"]
    return m + eps * (1 - m)


class Trainer:
    def __init__(self, model, data, run: str, model_kwargs: dict):
        self.model, self.data, self.run = model, data, run
        self.model_kwargs = model_kwargs
        self.dev = data.device
        tc = C.TRAIN
        self.q = torch.tensor(C.MODEL["quantiles"], device=self.dev)
        self.rng = np.random.default_rng(tc["seed"])
        self.w_train = data.windows("train")
        w_val = data.windows("val")
        if len(w_val) > tc["val_samples"]:
            w_val = w_val[np.sort(self.rng.choice(len(w_val), tc["val_samples"], replace=False))]
        self.w_val = w_val
        self.steps_per_epoch = max(1, min(tc["samples_per_epoch"], len(self.w_train)) // tc["batch_size"])
        self.total_steps = self.steps_per_epoch * tc["epochs"]
        groups = {(False, True): [], (False, False): [], (True, True): [], (True, False): []}
        for n, p in model.named_parameters():
            # boundary head diregularisasi oleh L_TV dan L_prior (KL), bukan weight decay
            skip = p.ndim < 2 or "emb" in n or "query_pos" in n or n.startswith("boundary.head")
            groups[(n.startswith("boundary."), not skip)].append(p)
        mult = float(tc.get("boundary_lr_mult", 1.0))
        self.opt = torch.optim.AdamW(
            [{"params": ps, "weight_decay": tc["weight_decay"] if dec else 0.0, "lr": tc["lr"] * (mult if bnd else 1.0)}
             for (bnd, dec), ps in groups.items() if ps], lr=tc["lr"])
        warm = max(1, int(tc["warmup_frac"] * self.total_steps))

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / warm
            prog = min(1.0, (step - warm) / max(1, self.total_steps - warm))
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog))

        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)
        self.amp = amp_dtype() if self.dev.type == "cuda" else None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp == torch.float16)
        self.mdir = P.model_dir(run)
        self.tdir = P.train_dir(run)
        self.mdir.mkdir(parents=True, exist_ok=True)
        self.tdir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []
        self.best, self.wait, self.start_epoch, self.step = float("inf"), 0, 1, 0

    # ------------------------------------------------------------------ core
    def _loss(self, b, out):
        w = horizon_weight(b["m"])
        lf = pinball_loss(out["q"], b["y"], b["y_valid"], w, self.q)
        ltv = tv_loss(out["u"].float())
        lkl = kl_uniform(out["pbar"])
        total = lf + C.TRAIN["lambda_tv"] * ltv + C.TRAIN["lambda_prior"] * lkl
        return total, lf, ltv, lkl

    def _forward(self, b):
        if self.amp is not None:
            with torch.autocast(device_type="cuda", dtype=self.amp):
                return self.model(b)
        return self.model(b)

    @torch.no_grad()
    def evaluate(self, windows: np.ndarray, bs: int | None = None) -> dict:
        self.model.eval()
        bs = bs or C.FORECAST["batch_size"]
        tot = {"loss": 0.0, "w": 0.0, "ae": 0.0, "n_day": 0.0, "ae_kw": 0.0}
        for i in range(0, len(windows), bs):
            b = self.data.batch(windows[i:i + bs])
            out = self._forward(b)
            w = horizon_weight(b["m"]) * b["y_valid"].float()
            diff = b["y"].unsqueeze(-1) - out["q"]
            pl = torch.maximum(self.q * diff, (self.q - 1) * diff).mean(-1)
            tot["loss"] += float((pl * w).sum())
            tot["w"] += float(w.sum())
            med = out["q"][..., len(self.q) // 2]
            md = b["m"] * b["y_valid"].float()
            ae = (med - b["y"]).abs() * md
            tot["ae"] += float(ae.sum())
            tot["ae_kw"] += float((ae * b["kwp"][:, None]).sum())
            tot["n_day"] += float(md.sum())
        self.model.train()
        return {"loss": tot["loss"] / max(tot["w"], 1), "mae_day_cf": tot["ae"] / max(tot["n_day"], 1),
                "mae_day_kw": tot["ae_kw"] / max(tot["n_day"], 1)}

    # ------------------------------------------------------------------ checkpoints
    def _payload(self, epoch: int, val: float) -> dict:
        return {"model": self.model.state_dict(), "model_kwargs": self.model_kwargs, "epoch": epoch,
                "val_loss": val, "config": C.snapshot(), "stats": self.data.stats,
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
        log.info("Window train: %d | val (early stopping): %d | %d langkah/epoch x maks %d epoch",
                 len(self.w_train), len(self.w_val), self.steps_per_epoch, tc["epochs"])
        self.model.train()
        for epoch in range(self.start_epoch, tc["epochs"] + 1):
            t_ep = time.time()
            n = self.steps_per_epoch * bs
            pick = self.rng.choice(len(self.w_train), size=n, replace=n > len(self.w_train))
            agg = torch.zeros(5, device=self.dev)
            n_b = 0
            for it in range(self.steps_per_epoch):
                b = self.data.batch(self.w_train[pick[it * bs:(it + 1) * bs]], train=True,
                                    id_dropout=tc["id_dropout"])
                out = self._forward(b)
                total, lf, ltv, lkl = self._loss(b, out)
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(total).backward()
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc["grad_clip"])
                self.scaler.step(self.opt)
                self.scaler.update()
                self.sched.step()
                self.step += 1
                agg += torch.stack([total.detach(), lf.detach(), ltv.detach(), lkl.detach(),
                                    out["lengths"].detach().std(dim=1).mean()]).float()
                n_b += 1
                if tc["log_every"] and (it + 1) % tc["log_every"] == 0:
                    a = (agg / n_b).tolist()
                    log.info("  epoch %d langkah %d/%d loss %.5f (forecast %.5f) lr %.2e | %.0f window/s",
                             epoch, it + 1, self.steps_per_epoch, a[0], a[1], self.sched.get_last_lr()[0],
                             (it + 1) * bs / (time.time() - t_ep))
            tr = (agg / max(n_b, 1)).tolist()
            val = self.evaluate(self.w_val)
            improved = val["loss"] < self.best
            if improved:
                self.best, self.wait = val["loss"], 0
                torch.save(self._payload(epoch, val["loss"]), self.mdir / "best.pt")
            else:
                self.wait += 1
            row = {"epoch": epoch, "train_loss": tr[0], "train_forecast_loss": tr[1], "train_tv": tr[2],
                   "train_kl": tr[3], "val_loss": val["loss"], "val_mae_day_cf": val["mae_day_cf"],
                   "val_mae_day_kw": val["mae_day_kw"], "lr": self.sched.get_last_lr()[0],
                   "patch_length_std": tr[4], "seconds": time.time() - t_ep,
                   "best": improved}
            self.history.append(row)
            pd.DataFrame(self.history).to_csv(self.tdir / "history.csv", index=False)
            self.save_last(epoch, val["loss"])
            log.info("Epoch %d/%d | train %.5f | val pinball %.5f | val MAE siang %.4f cf (%.3f kW) | "
                     "std panjang patch %.2f | %.0f s%s", epoch, tc["epochs"], tr[0], val["loss"],
                     val["mae_day_cf"], val["mae_day_kw"], row["patch_length_std"], row["seconds"],
                     " *terbaik*" if improved else "")
            if self.wait >= tc["patience"]:
                log.info("Early stopping: val tidak membaik selama %d epoch", tc["patience"])
                break
        return {"best_val_loss": self.best, "epochs_run": len(self.history)}
