"""Inferensi batch: window -> kuantil, interval 95% (CQR), baseline persistence, interpretabilitas."""
from __future__ import annotations

import numpy as np
import torch

import config as C
from pipelines.training.calibration import apply_cqr
from pipelines.training.trainer import amp_dtype


def _np(t):
    return None if t is None else t.float().cpu().numpy()


@torch.no_grad()
def predict_batches(model, data, windows: np.ndarray, qhat: np.ndarray, bs: int | None = None):
    """Generator per batch: dict numpy (semua dalam cf; kalikan kwp untuk kW).

    Keluaran interpretabilitas (batas patch e, densitas pbar, bobot variabel alpha) hanya ada pada model
    usulan; untuk model pembanding nilainya None.
    """
    bs = bs or getattr(model, "eval_batch_size", None) or C.FORECAST["batch_size"]
    amp = amp_dtype() if data.device.type == "cuda" else None
    model.eval()
    L, T = data.L, data.T
    for i in range(0, len(windows), bs):
        w = windows[i:i + bs]
        b = data.batch(w)
        if amp is not None:
            with torch.autocast(device_type="cuda", dtype=amp):
                out = model(b)
        else:
            out = model(b)
        q = out["q"].float().cpu().numpy()
        m = b["m"].cpu().numpy() > 0
        lo, med, hi = apply_cqr(q, qhat, m)
        x = b["x_y"].cpu().numpy()
        res = {
            "w": w, "q": q, "lo": lo, "med": med, "hi": hi,
            "y": b["y"].cpu().numpy(), "valid": b["y_valid"].cpu().numpy(), "m": m,
            "kwp": b["kwp"].cpu().numpy(), "x": x,
            "persistence": x[:, L - 24:L - 24 + T] if T <= 24 else np.tile(x[:, L - 24:], (1, T // 24 + 1))[:, :T],
            "e": _np(out.get("e")), "pbar": _np(out.get("pbar")), "alpha": _np(out.get("alpha")),
            "clearsky": b["c_fut"][..., 5].cpu().numpy(),
        }
        yield res
