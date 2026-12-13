"""Akumulator metrik streaming (titik dan interval) per kelompok.

Metrik titik (median q50 vs aktual): MAE, RMSE, MBE (cf dan kW), skill MAE terhadap persistence.
Metrik interval 95%: PICP (cakupan), MPIW (lebar rata-rata), Winkler/interval score.
Semua dihitung pada jam siang yang teramati (jam malam bernilai nol untuk model dan aktual).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIELDS = ["n", "ae", "se", "e", "ae_kw", "se_kw", "ae_p", "se_p", "cover", "width", "winkler"]


class MetricAccumulator:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.groups: dict = {}

    def add(self, key, y, med, lo, hi, pers, kwp, mask) -> None:
        """Semua array [n] yang sudah difilter pada titik valid (mask boolean)."""
        if not mask.any():
            return
        y, med, lo, hi, pers, kwp = (a[mask] for a in (y, med, lo, hi, pers, kwp))
        err = med - y
        g = self.groups.setdefault(key, dict.fromkeys(FIELDS, 0.0))
        g["n"] += len(y)
        g["ae"] += np.abs(err).sum()
        g["se"] += (err ** 2).sum()
        g["e"] += err.sum()
        g["ae_kw"] += (np.abs(err) * kwp).sum()
        g["se_kw"] += ((err * kwp) ** 2).sum()
        ep = pers - y
        g["ae_p"] += np.abs(ep).sum()
        g["se_p"] += (ep ** 2).sum()
        g["cover"] += ((y >= lo) & (y <= hi)).sum()
        w = hi - lo
        g["width"] += w.sum()
        a = self.alpha
        g["winkler"] += (w + (2 / a) * np.clip(lo - y, 0, None) + (2 / a) * np.clip(y - hi, 0, None)).sum()

    @staticmethod
    def finalize(g: dict) -> dict:
        n = max(g["n"], 1)
        mae, mae_p = g["ae"] / n, g["ae_p"] / n
        return {
            "n_points": int(g["n"]),
            "MAE_cf": mae, "RMSE_cf": float(np.sqrt(g["se"] / n)), "MBE_cf": g["e"] / n,
            "MAE_kW": g["ae_kw"] / n, "RMSE_kW": float(np.sqrt(g["se_kw"] / n)),
            "MAE_persistence_cf": mae_p, "RMSE_persistence_cf": float(np.sqrt(g["se_p"] / n)),
            "skill_MAE_vs_persistence": 1 - mae / mae_p if mae_p > 0 else float("nan"),
            "skill_RMSE_vs_persistence": 1 - np.sqrt(g["se"] / n) / np.sqrt(g["se_p"] / n) if g["se_p"] > 0 else float("nan"),
            "PICP": g["cover"] / n, "MPIW_cf": g["width"] / n, "Winkler_cf": g["winkler"] / n,
        }

    def table(self, key_names: list[str]) -> pd.DataFrame:
        rows = []
        for k, g in sorted(self.groups.items(), key=lambda kv: str(kv[0])):
            k = k if isinstance(k, tuple) else (k,)
            rows.append({**dict(zip(key_names, k)), **self.finalize(g)})
        return pd.DataFrame(rows)
