"""Uji signifikansi Diebold-Mariano (DM) pada subset window test yang sama (hasil `benchmark`).

Window dari ribuan sistem pada hari yang sama berbagi cuaca, sehingga galatnya berkorelasi silang. Karena itu
loss dirata-ratakan per hari origin (semua sistem), lalu DM diterapkan pada deret harian selisih loss
d_t = L_A,t - L_B,t (Diebold & Mariano, 1995) dengan varians jangka panjang Newey-West (kernel Bartlett)
dan koreksi sampel kecil Harvey-Leybourne-Newbold (1997), distribusi t dengan n-1 derajat bebas.
p-value dua sisi; koreksi Holm untuk perbandingan model usulan vs semua model lain.

Loss: MAE (galat absolut median), MSE, Winkler 95% (interval), pinball rata-rata 3 kuantil mentah.

Output (outputs/comparison/significance/):
    dm_<split>_<loss>.csv     matriks statistik DM dan p-value semua pasangan
    dm_vs_proposed.csv        model usulan vs setiap model (semua loss, split), dengan koreksi Holm
    dm_vs_proposed.md         tabel ringkas
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

import config as C
from pipelines.common.logging_utils import log, setup_logging
from pipelines.forecasting.benchmark import SPLITS, bench_dir

LOSSES = {"MAE": "ae", "MSE": "se", "Winkler": "wink", "Pinball": "pb"}


def load_daily(run: str) -> dict:
    z = np.load(bench_dir() / f"{run}.npz")
    out = {}
    for name, key in LOSSES.items():
        n = z["day_n"]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(n > 0, z[f"day_{key}"] / n, np.nan)            # [split, day]
    out["n"] = z["day_n"]
    return out


def newey_west_lrv(d: np.ndarray, lag: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = float(d @ d) / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1)
        v += 2 * w * float(d[k:] @ d[:-k]) / n
    return v


def dm_test(la: np.ndarray, lb: np.ndarray, lag: int | None = None) -> dict:
    ok = np.isfinite(la) & np.isfinite(lb)
    d = la[ok] - lb[ok]
    n = len(d)
    if lag is None:
        lag = int(math.floor(4 * (n / 100) ** (2 / 9)))
    lrv = newey_west_lrv(d, lag)
    dm = d.mean() / math.sqrt(max(lrv, 1e-300) / n)
    h = 1                                                    # deret harian: satu langkah per origin
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"n_days": n, "lag": lag, "mean_diff": float(d.mean()), "rel_diff": float(d.mean() / lb[ok].mean()),
            "DM": float(stat), "p": float(p)}


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def run(proposed: str = "adaptive_patchtst") -> None:
    out = C.OUTPUT_DIR / "comparison" / "significance"
    setup_logging(out / "logs", "significance")
    runs = sorted(p.stem for p in bench_dir().glob("*.npz"))
    if proposed not in runs:
        raise SystemExit(f"Benchmark run '{proposed}' belum ada; jalankan `python main.py benchmark` dulu.")
    lag = C.BENCHMARK["dm_hac_lag"]
    daily = {r: load_daily(r) for r in runs}
    rows = []
    for si, split in enumerate(SPLITS):
        for loss in LOSSES:
            mat_dm = pd.DataFrame(index=runs, columns=runs, dtype=float)
            mat_p = mat_dm.copy()
            for a in runs:
                for b in runs:
                    if a == b:
                        continue
                    r = dm_test(daily[a][loss][si], daily[b][loss][si], lag)
                    mat_dm.loc[a, b], mat_p.loc[a, b] = r["DM"], r["p"]
                    if a == proposed:
                        rows.append({"split": split, "loss": loss, "versus": b, **r})
            mat = pd.concat({"DM": mat_dm, "p": mat_p}, axis=1)
            mat.to_csv(out / f"dm_{split}_{loss}.csv")
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for (split, loss), g in df.groupby(["split", "loss"]):
        df.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    df.to_csv(out / "dm_vs_proposed.csv", index=False)
    lines = [f"# Diebold-Mariano: {proposed} vs model lain", "",
             "d_t = loss usulan - loss pembanding per hari origin (rata-rata semua sistem). DM < 0: usulan lebih baik.",
             "HAC Newey-West (Bartlett), koreksi HLN, t(n-1), p dua sisi; p_holm = koreksi Holm per (split, loss).", ""]
    for split in SPLITS:
        for loss in LOSSES:
            g = df[(df.split == split) & (df.loss == loss)].sort_values("DM")
            lines += [f"## {split} | {loss}", "", "| vs | rel. selisih | DM | p | p (Holm) | hari | lag |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for _, r in g.iterrows():
                lines.append(f"| {r.versus} | {100 * r.rel_diff:+.2f}% | {r.DM:.2f} | {r.p:.2e} | {r.p_holm:.2e} | "
                             f"{r.n_days} | {r.lag} |")
            lines.append("")
    (out / "dm_vs_proposed.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Disimpan: %s", out)
    for _, r in df[df.loss == "MAE"].iterrows():
        log.info("  %-12s %-20s rel %+.2f%%  DM %6.2f  p %.2e  p_holm %.2e", r.split, r.versus,
                 100 * r.rel_diff, r.DM, r.p, r.p_holm)
