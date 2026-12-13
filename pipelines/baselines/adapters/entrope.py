"""EntroPE (Abeywickrama et al., 2025), kode resmi tanpa perubahan, dua tahap seperti di repo:

Tahap 1  model entropi GPT kecil (`train_entropy_model.py`): dilatih memprediksi token berikutnya
         dari deret target terstandar (window L, label digeser +1). Fungsi resmi `train_epoch`,
         `evaluate`, `EarlyStopping`, dan format `params.json` dipakai apa adanya; yang diganti hanya
         pemuat datanya (window UK PV menggantikan `data_provider` resmi).
Tahap 2  forecaster `models/EntroPE.py` yang memakai model entropi beku untuk menentukan batas patch.

Rentang kuantisasi tokenizer dihitung sekali dengan `find_quant_range` resmi pada sampel window train,
lalu disimpan di checkpoint agar model yang dimuat ulang memakai bin yang sama persis.
Input forecaster: target saja (satu kanal per sistem).
"""
from __future__ import annotations

import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

import config as C
from pipelines.baselines import third_party
from pipelines.baselines.common import BaselineModel, ns
from pipelines.common.logging_utils import log
from pipelines.common.utils import load_json, save_json

ENTROPY_NAME = "ukpv"           # nama file checkpoint model entropi: <ENTROPY_NAME>.pt
QUANT_SCAN_VALUES = 10_000_000  # = max_samples default find_quant_range resmi


def entropy_dir(run: str) -> Path:
    return C.MODELS_DIR / run / "entropy_model"


def _install_quant_range(tok_mod, q_low: float, q_high: float) -> None:
    """build_tokenizer resmi memanggil data_provider + find_quant_range; arahkan ke nilai tersimpan."""
    def find_quant_range(_loader, *a, **k):
        return max(abs(q_low), abs(q_high)), {"q_low": q_low, "q_high": q_high}

    tok_mod.data_provider = lambda *a, **k: (None, None)
    tok_mod.find_quant_range = find_quant_range


class TargetSeqLoader:
    """Iterable bergaya DataLoader resmi: (batch_x [n, L, 2], batch_y [n, L, 2], None, None).

    batch_y = batch_x digeser satu jam (label_len = L - 1, pred_len = 1 di skrip resmi). Dua window
    ditumpuk pada dimensi kanal karena kode resmi memanggil `.squeeze(-1)` yang merusak bentuk bila
    hanya ada satu kanal; setelah reshape resmi hasilnya tetap 2n deret univariat.
    """

    def __init__(self, data, windows: np.ndarray, n_seq: int, mu: float, sd: float):
        self.data, self.windows, self.n_seq = data, windows, max(2, n_seq - n_seq % 2)
        self.mu, self.sd = mu, sd
        self.offs = torch.arange(-data.L + 1, 2, device=data.store)

    def __len__(self) -> int:
        return math.ceil(len(self.windows) / self.n_seq)

    def __iter__(self):
        d, L = self.data, self.data.L
        for i in range(0, len(self.windows), self.n_seq):
            w = self.windows[i:i + self.n_seq]
            w = w[:len(w) - len(w) % 2]
            if len(w) == 0:
                continue
            wt = torch.as_tensor(np.ascontiguousarray(w), dtype=torch.long, device=d.store)
            idx = d.t0_index(wt[:, 1])[:, None] + self.offs                       # [n, L+1]
            seq = d.target[wt[:, 0][:, None], idx].to(d.device).float()
            seq = (seq - self.mu) / self.sd
            x = seq[:, :L].reshape(-1, 2, L).permute(0, 2, 1).contiguous()
            y = seq[:, 1:].reshape(-1, 2, L).permute(0, 2, 1).contiguous()
            yield x, y, None, None


def _sample(rng, w: np.ndarray, n: int) -> np.ndarray:
    return w if len(w) <= n else w[rng.choice(len(w), n, replace=False)]


def prepare(data, run: str, cfg: dict, y_mu: float, y_sd: float, seed: int) -> dict:
    """Tahap 1: rentang kuantisasi + model entropi (dilewati bila sudah selesai). Kembalikan kwargs tambahan."""
    edir = entropy_dir(run)
    edir.mkdir(parents=True, exist_ok=True)
    done = edir / "done.json"
    if done.exists():
        info = load_json(done)
        log.info("Model entropi sudah ada (%s, val loss %.4f); tahap 1 dilewati", edir, info["best_val_loss"])
        return {"entropy_subdir": f"{run}/entropy_model", "quant_low": info["q_low"], "quant_high": info["q_high"]}

    arch, em = cfg["arch"], cfg["entropy_model"]
    rng = np.random.default_rng(seed + 11)
    L = data.L
    w_train, w_val = data.windows("train"), data.windows("val")
    tok_mod = third_party.load("EntroPE", "layers.Tokenizer")
    tem = third_party.load("EntroPE", "train_entropy_model")
    gpt = third_party.load("EntroPE", "models.GPT2EntropyModel")
    tem.tqdm = partial(tem.tqdm, disable=True)        # tampilan saja: progres dicatat logger per epoch

    # rentang kuantisasi: find_quant_range resmi pada ~10 juta nilai window train
    scan = TargetSeqLoader(data, _sample(rng, w_train, QUANT_SCAN_VALUES // L), 4096, y_mu, y_sd)
    R, qinfo = tok_mod.find_quant_range(scan)
    q_low, q_high = float(qinfo["q_low"]), float(qinfo["q_high"])
    log.info("Rentang kuantisasi tokenizer (find_quant_range resmi): [%.4f, %.4f], R = %.4f", q_low, q_high, R)
    _install_quant_range(tok_mod, q_low, q_high)

    args = ns(seq_len=L, vocab_size=arch["vocab_size"], batch_size=em["batch_sequences"],
              learning_rate=em["lr"], min_lr_factor=em["min_lr_factor"], warmup_steps=0, decay_lr=True,
              grad_accumulation_steps=1, device=str(data.device), clip_grad=em["clip_grad"],
              epochs=em["epochs"], patience=em["patience"])
    tokenizer = tok_mod.build_tokenizer(args)
    params = {"entropy_model": {"n_layer": em["n_layer"], "n_head": em["n_head"], "n_embd": em["n_embd"],
                                "dropout": em["dropout"], "bias": False, "vocab_size": arch["vocab_size"],
                                "block_size": L}}
    save_json(params, edir / "params.json")
    torch.manual_seed(seed)
    model = gpt.GPT(gpt.GPTConfig(**params["entropy_model"])).to(data.device)
    log.info("Model entropi: %s parameter", f"{sum(p.numel() for p in model.parameters()):,}")
    optimizer = model.configure_optimizers(em["weight_decay"], em["lr"], (0.9, 0.95), data.device.type)
    scaler = torch.amp.GradScaler("cuda", enabled=False)       # skrip resmi: hanya aktif untuk float16
    stopper = tem.EarlyStopping(patience=em["patience"], verbose=False,
                                save_path=str(edir / f"{ENTROPY_NAME}.pt"))
    val_loader = TargetSeqLoader(data, _sample(rng, w_val, em["val_windows"]), em["batch_sequences"], y_mu, y_sd)
    n_train = min(em["windows_per_epoch"], len(w_train))
    steps = math.ceil(n_train / max(2, em["batch_sequences"] - em["batch_sequences"] % 2))
    hist = []
    for epoch in range(em["epochs"]):
        t = time.time()
        train_loader = TargetSeqLoader(data, _sample(rng, w_train, n_train), em["batch_sequences"], y_mu, y_sd)
        tl, _, lr = tem.train_epoch(model, train_loader, optimizer, tokenizer, scaler, args,
                                    epoch, em["epochs"] * steps, stopper)
        vl = tem.evaluate(model, val_loader, tokenizer, args.device)
        stopper(vl, model, epoch + 1)
        hist.append({"epoch": epoch + 1, "train_ce": tl, "val_ce": vl, "lr": lr, "seconds": time.time() - t})
        log.info("Model entropi epoch %d/%d | train CE %.4f | val CE %.4f | %.0f s%s", epoch + 1, em["epochs"],
                 tl, vl, time.time() - t, " *terbaik*" if stopper.counter == 0 else "")
        if stopper.early_stop:
            log.info("Early stopping model entropi (patience %d)", em["patience"])
            break
    save_json({"q_low": q_low, "q_high": q_high, "best_val_loss": float(stopper.val_loss_min),
               "history": hist}, done)
    return {"entropy_subdir": f"{run}/entropy_model", "quant_low": q_low, "quant_high": q_high}


class EntroPEAdapter(BaselineModel):
    point = True

    def __init__(self, L: int, T: int, arch: dict, y_mu: float, y_sd: float, entropy_subdir: str,
                 quant_low: float, quant_high: float, batch_size: int, seed: int, **_):
        super().__init__(y_mu, y_sd)
        edir = C.MODELS_DIR / entropy_subdir
        if not (edir / f"{ENTROPY_NAME}.pt").exists():
            raise SystemExit(f"Checkpoint model entropi tidak ditemukan: {edir / (ENTROPY_NAME + '.pt')}")
        tok_mod = third_party.load("EntroPE", "layers.Tokenizer")
        _install_quant_range(tok_mod, quant_low, quant_high)
        mod = third_party.load("EntroPE", "models.EntroPE")
        cfg = ns(enc_in=1, seq_len=L, pred_len=T, batch_size=batch_size, random_seed=seed,
                 model_id_name=ENTROPY_NAME, entropy_model_checkpoint_dir=str(edir),
                 local_attention_window_len=L, cross_attn_window_encoder=1, cross_attn_window_decoder=1,
                 encoder_self_attn_within_patch=1, decoder_mode="flatten", individual=0, decomposition=0,
                 **arch)
        self.net = mod.Model(cfg)

    def raw(self, b):
        x = self.scale(b["x_y"]).unsqueeze(-1)                 # [B, L, 1]
        return self.unscale(self.net(x)[..., 0]), None
