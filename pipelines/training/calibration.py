"""Interval prediksi 95%: Conformalized Quantile Regression (CQR, Romano et al., 2019).

Pada himpunan kalibrasi (periode validasi, hari genap, tidak dipakai untuk early stopping):
    skor E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))
    Q_h = kuantil ke-ceil((n_h + 1)(1 - alpha)) / n_h dari skor pada langkah horizon h (jam siang)
Interval akhir: [max(0, q_lo - Q_h), q_hi + Q_h] pada jam siang, [0, 0] pada jam malam.
Dengan origin harian tetap, langkah horizon h = jam dalam hari, sehingga Q_h adaptif per jam.
"""
from __future__ import annotations

import math

import numpy as np
import torch

import config as C
from pipelines.common.logging_utils import log


def apply_cqr(q: np.ndarray, qhat: np.ndarray, daylight: np.ndarray):
    """q [n, T, Q] (cf), qhat [T], daylight [n, T] -> (lo, med, hi) [n, T]."""
    c = q.shape[-1] // 2
    med = q[..., c]
    lo = np.maximum(q[..., 0] - qhat[None, :], 0.0)
    hi = q[..., -1] + qhat[None, :]
    lo = np.minimum(lo, med)
    hi = np.maximum(hi, med)
    m = daylight.astype(bool)
    return np.where(m, lo, 0.0), med, np.where(m, hi, 0.0)


@torch.no_grad()
def calibrate(trainer, windows: np.ndarray) -> dict:
    alpha = C.CALIBRATION["alpha"]
    rng = np.random.default_rng(C.TRAIN["seed"] + 1)
    if len(windows) > C.CALIBRATION["max_windows"]:
        windows = windows[np.sort(rng.choice(len(windows), C.CALIBRATION["max_windows"], replace=False))]
    model, data = trainer.model, trainer.data
    model.eval()
    T = data.T
    scores = [[] for _ in range(T)]
    cover_raw = np.zeros(T)
    n_h = np.zeros(T)
    keep_q, keep_y, keep_m = [], [], []
    bs = getattr(model, "eval_batch_size", None) or C.FORECAST["batch_size"]
    for i in range(0, len(windows), bs):
        b = data.batch(windows[i:i + bs])
        out = trainer._forward(b)
        q = out["q"].float().cpu().numpy()
        y = b["y"].cpu().numpy()
        ok = (b["y_valid"].bool() & (b["m"] > 0)).cpu().numpy()
        e = np.maximum(q[..., 0] - y, y - q[..., -1])
        for h in range(T):
            sel = ok[:, h]
            scores[h].append(e[sel, h])
            cover_raw[h] += ((y[sel, h] >= q[sel, h, 0]) & (y[sel, h] <= q[sel, h, -1])).sum()
            n_h[h] += sel.sum()
        keep_q.append(q); keep_y.append(y); keep_m.append(ok)
    qhat = np.zeros(T)
    for h in range(T):
        s = np.concatenate(scores[h]) if scores[h] else np.zeros(0)
        n = len(s)
        if n == 0:
            continue
        level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
        qhat[h] = float(np.quantile(s, level, method="higher"))
    q_all, y_all, m_all = np.concatenate(keep_q), np.concatenate(keep_y), np.concatenate(keep_m)
    lo, _, hi = apply_cqr(q_all, qhat, m_all)
    cov_after = ((y_all >= lo) & (y_all <= hi))[m_all].mean() if m_all.any() else float("nan")
    width_after = (hi - lo)[m_all].mean() if m_all.any() else float("nan")
    res = {
        "method": "CQR (conformalized quantile regression), per langkah horizon",
        "alpha": alpha, "nominal_coverage": 1 - alpha,
        "quantiles": list(C.MODEL["quantiles"]),
        "qhat_per_horizon_cf": qhat.tolist(),
        "n_per_horizon": n_h.astype(int).tolist(),
        "coverage_raw_quantiles_calib": float(cover_raw.sum() / max(n_h.sum(), 1)),
        "coverage_after_cqr_calib": float(cov_after),
        "mean_width_after_cqr_calib_cf": float(width_after),
        "n_windows": int(len(windows)),
    }
    log.info("CQR: cakupan kuantil mentah %.3f -> setelah kalibrasi %.3f (nominal %.2f), lebar rata-rata %.4f cf",
             res["coverage_raw_quantiles_calib"], res["coverage_after_cqr_calib"], 1 - alpha, width_after)
    model.train()
    return res
