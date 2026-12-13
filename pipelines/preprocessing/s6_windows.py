"""Langkah 6: validitas window, pembagian split, dan statistik normalisasi (hanya dari train).

Window (sistem s, hari d) valid jika:
  * look-back hilang <= max_missing_lookback * L dan horizon hilang <= max_missing_horizon * T
  * ramalan GFS tersedia untuk sel sistem pada hari d (run terbaru atau fallback)
Split:
  train        sistem kelompok train, window seluruhnya di periode train
  val          sistem train, periode val, hari ganjil   -> early stopping
  calib        sistem train, periode val, hari genap    -> kalibrasi conformal (CQR)
  test_seen    sistem train, periode test               -> uji sistem yang dikenal
  test_holdout sistem holdout (blok spasial), periode test -> uji cold-start
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log
from pipelines.common.timegrid import make_grid
from pipelines.common.utils import save_json, save_npy

OUTPUTS = [P.STATS] + [P.WINDOWS.format(split=s) for s in P.SPLITS]


def _valid_matrix(grid, miss, rank, cell_idx, pp, days):
    """Matriks bool [S, len(days)] validitas window."""
    S = miss.shape[0]
    L, T = grid.lookback, grid.horizon
    t0 = grid.t0_idx(days)
    lb_max = int(np.floor(pp["max_missing_lookback"] * L))
    hz_max = int(np.floor(pp["max_missing_horizon"] * T))
    valid = np.zeros((S, len(days)), dtype=bool)
    step = pp["chunk_systems"]
    for i in range(0, S, step):
        j = min(S, i + step)
        cs = np.zeros((j - i, miss.shape[1] + 1), dtype=np.int32)
        np.cumsum(np.asarray(miss[i:j]), axis=1, out=cs[:, 1:])
        lb = cs[:, t0 + 1] - cs[:, t0 - L + 1]
        hz = cs[:, t0 + T + 1] - cs[:, t0 + 1]
        has_fut = rank[cell_idx[i:j]][:, days] >= 0
        valid[i:j] = (lb <= lb_max) & (hz <= hz_max) & has_fut
    return valid


def run() -> None:
    pp = C.PREPROCESS
    dd = C.DATA
    grid = make_grid()
    out = P.pre_data()
    sysdf = pd.read_parquet(out / P.SYSTEMS)
    miss = np.load(out / P.TARGET_MISSING, mmap_mode="r")
    rank = np.load(out / P.FUTURE_RANK)
    days = grid.day_range()
    valid = _valid_matrix(grid, miss, rank, sysdf["cell_idx"].to_numpy(), pp, days)
    log.info("Window valid: %d dari %d (%.1f%%)", int(valid.sum()), valid.size, 100 * valid.mean())

    is_train = (sysdf["group"] == "train").to_numpy()
    d_train = set(grid.days_in_split(dd["train_start"], dd["train_end"]).tolist())
    d_val = set(grid.days_in_split(dd["val_start"], dd["val_end"]).tolist())
    d_test = set(grid.days_in_split(dd["test_start"], dd["test_end"]).tolist())
    in_tr = np.array([d in d_train for d in days])
    in_va = np.array([d in d_val for d in days])
    in_te = np.array([d in d_test for d in days])
    odd = (days % 2) == 1
    masks = {
        "train": (is_train[:, None], in_tr),
        "val": (is_train[:, None], in_va & odd),
        "calib": (is_train[:, None], in_va & ~odd),
        "test_seen": (is_train[:, None], in_te),
        "test_holdout": (~is_train[:, None], in_te),
    }
    counts = {}
    for split, (sm, dm) in masks.items():
        m = valid & sm & dm[None, :]
        s_idx, d_pos = np.nonzero(m)
        w = np.stack([s_idx, days[d_pos]], axis=1).astype(np.int32)
        save_npy(w, out / P.WINDOWS.format(split=split))
        counts[split] = {"windows": int(len(w)), "systems": int(len(np.unique(s_idx))),
                         "days": int(dm.sum())}
        log.info("Split %-12s: %9d window, %6d sistem, %4d hari", split, len(w),
                 counts[split]["systems"], counts[split]["days"])

    stats = _stats(grid, sysdf, is_train, out, d_train)
    stats["window_counts"] = counts
    stats["valid_rule"] = {"max_missing_lookback": pp["max_missing_lookback"],
                           "max_missing_horizon": pp["max_missing_horizon"]}
    save_json(stats, out / P.STATS)
    save_json(counts, P.pre_reports() / "window_counts.json")


def _stats(grid, sysdf, is_train, out, d_train) -> dict:
    """Mean/std kovariat dari periode train (sistem train saja), sesuai kajian_teoritis Stage 1."""
    pp, dd = C.PREPROCESS, C.DATA
    s = pd.Timestamp(dd["train_start"], tz="UTC")
    e = pd.Timestamp(dd["train_end"], tz="UTC") + pd.Timedelta(days=1)
    k0 = int((s - grid.base) / pd.Timedelta(hours=1))
    k1 = int((e - grid.base) / pd.Timedelta(hours=1))
    past = np.load(out / P.PAST, mmap_mode="r")
    pts_tr = np.unique(sysdf.loc[is_train, "point_idx"].to_numpy())
    st = {"past": {}, "future": {}, "static": {}}
    for j, n in enumerate(pp["past_vars"]):
        x = np.asarray(past[pts_tr, k0:k1, j], dtype=np.float64)
        if n in pp["log1p_vars"]:
            x = np.log1p(np.clip(x, 0, None))
        st["past"][n] = {"mean": float(np.nanmean(x)), "std": float(np.nanstd(x) + 1e-6),
                         "log1p": n in pp["log1p_vars"]}
    fut = np.load(out / P.FUTURE, mmap_mode="r")
    cells_tr = np.unique(sysdf.loc[is_train, "cell_idx"].to_numpy())
    days_tr = np.array(sorted(d_train))
    for j, n in enumerate(pp["future_vars"]):
        src = pp["future_stats_from_past"].get(n)
        if src:
            st["future"][n] = dict(st["past"][src], shared_with=src)
            continue
        x = np.asarray(fut[cells_tr][:, days_tr, :, j], dtype=np.float64)
        if n in pp["log1p_vars"]:
            x = np.log1p(np.clip(x, 0, None))
        st["future"][n] = {"mean": float(np.nanmean(x)), "std": float(np.nanstd(x) + 1e-6),
                           "log1p": n in pp["log1p_vars"]}
    static = np.load(out / P.STATIC)
    from pipelines.preprocessing.s1_systems import STATIC_NAMES
    for j, n in enumerate(STATIC_NAMES):
        x = static[is_train, j]
        st["static"][n] = {"mean": float(x.mean()), "std": float(x.std() + 1e-6)}
    tgt = np.load(out / P.TARGET_RAW, mmap_mode="r")
    sample = np.asarray(tgt[np.flatnonzero(is_train)[:2000], k0:k1])
    st["target_cf"] = {"mean": float(np.nanmean(sample)), "p99": float(np.nanpercentile(sample, 99)),
                       "max": float(np.nanmax(sample))}
    return st
