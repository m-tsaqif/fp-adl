"""Bagian bersama model pembanding: wrapper output, loss, dan jadwal learning rate resmi.

Wrapper `BaselineModel` membungkus inti model (kode resmi atau implementasi) dengan perlakuan output
yang SAMA untuk semua model, termasuk model usulan:
    * output dikali mask siang m (malam = 0), karena output model usulan juga dikali mask ini;
    * saat inferensi output dipotong ke >= 0 (batasan domain non-negatif) dan kuantil diurutkan.
Model titik (point) mengembalikan prediksi yang diulang Q kali, sehingga kalibrasi CQR yang sama
menjadi split conformal: skor E = |y - y_hat| dan interval [y_hat - Q_h, y_hat + Q_h].
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

import config as C


def ns(**kw) -> SimpleNamespace:
    """Objek konfigurasi gaya argparse untuk konstruktor model resmi."""
    return SimpleNamespace(**kw)


class BaselineModel(nn.Module):
    """Antarmuka seragam: forward(batch dict) -> {"q": [B, T, Q], "point": [B, T] | None, "aux": skalar | None}.

    Target distandarkan global (mean/std cf dari periode train), setara StandardScaler di pipeline
    kode resmi (PatchTST, Time-Series-Library, EntroPE): model menerima dan memprediksi deret
    terstandar, loss dihitung pada skala terstandar, lalu output dikembalikan ke cf.
    """

    point: bool = True
    eval_batch_size: int | None = None

    def __init__(self, y_mu: float, y_sd: float):
        super().__init__()
        self.register_buffer("y_mu", torch.tensor(float(y_mu)))
        self.register_buffer("y_sd", torch.tensor(float(y_sd)))

    def scale(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.y_mu) / self.y_sd

    def unscale(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.y_sd + self.y_mu

    def raw(self, b: dict):
        """Kembalikan (prediksi mentah [B, T] atau [B, T, Q] dalam cf, loss tambahan atau None)."""
        raise NotImplementedError

    def forward(self, b: dict) -> dict:
        raw, aux = self.raw(b)
        raw = raw.float()
        m = b["m"].float()
        nq = len(C.MODEL["quantiles"])
        if self.point:
            pred = raw * m
            if not self.training:
                pred = pred.clamp_min(0.0) * m
            return {"q": pred.unsqueeze(-1).repeat(1, 1, nq), "point": pred, "aux": aux}
        q = raw * m.unsqueeze(-1)
        if not self.training:
            q = torch.sort(q.clamp_min(0.0), dim=-1).values * m.unsqueeze(-1)
        return {"q": q, "point": None, "aux": aux}


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


# ---------------------------------------------------------------------------- loss
def forecast_loss(name: str, out: dict, b: dict, quantiles: torch.Tensor, y_sd: torch.Tensor) -> torch.Tensor:
    """Loss forecast paper (MSE / MAE / pinball) pada skala terstandar, hanya titik horizon yang teramati."""
    valid = b["y_valid"].float()
    y = b["y"]
    denom = valid.sum().clamp_min(1.0)
    if name == "pinball":
        diff = (y.unsqueeze(-1) - out["q"]) / y_sd
        pl = torch.maximum(quantiles * diff, (quantiles - 1) * diff).mean(-1)
        return (pl * valid).sum() / denom
    err = (out["point"] - y) / y_sd
    if name == "mse":
        return (err.square() * valid).sum() / denom
    if name == "mae":
        return (err.abs() * valid).sum() / denom
    raise ValueError(f"loss tidak dikenal: {name}")


# ---------------------------------------------------------------------------- jadwal lr
def make_scheduler(opt, optim_cfg: dict, steps_per_epoch: int, epochs: int):
    """Jadwal lr seperti kode resmi:
    TST      OneCycleLR per langkah (PatchTST/EntroPE: lradj='TST', pct_start)
    type1    lr dibagi dua setiap epoch (Time-Series-Library: lr_e = lr * 0.5^(e-2) untuk e >= 2)
    constant lr tetap (TFT)
    """
    kind = optim_cfg.get("lradj", "constant")
    if kind == "TST":
        return torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=optim_cfg["lr"], steps_per_epoch=steps_per_epoch, epochs=epochs,
            pct_start=optim_cfg.get("pct_start", 0.3))
    if kind == "type1":
        return torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: 0.5 ** max(0, step // steps_per_epoch - 1))
    if kind == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    raise ValueError(f"lradj tidak dikenal: {kind}")


def make_optimizer(model: nn.Module, optim_cfg: dict):
    name = optim_cfg.get("name", "adam")
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adam":
        return torch.optim.Adam(params, lr=optim_cfg["lr"])
    if name == "adamw":
        return torch.optim.AdamW(params, lr=optim_cfg["lr"], weight_decay=optim_cfg.get("weight_decay", 0.01))
    raise ValueError(f"optimizer tidak dikenal: {name}")


def amp_dtype():
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(C.BASELINE_TRAIN["amp_dtype"])
