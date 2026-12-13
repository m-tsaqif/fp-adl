"""Langkah 7: diagnostik kualitas hasil preprocessing (dicatat di reports/).

1. Keselarasan waktu target vs radiasi ECMWF (korelasi pada lag -2..+2 jam; harus maksimum di 0).
2. Cek de-averaging GFS: korelasi radiasi GFS (per jam, hasil de-averaging) vs ECMWF pada jam yang
   sama, dibanding versi mentah rata-rata 6-jaman.
3. Ketersediaan data per bulan (fraksi jam target terisi) dan ringkasan ukuran array.
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log
from pipelines.common.timegrid import make_grid
from pipelines.common.utils import human_bytes, load_json, save_json
from pipelines.preprocessing.s5_future import RAW, month_cube, deaverage

OUTPUTS = ["summary.json"]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 50:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _alignment(grid, sysdf, out, rng) -> dict:
    tgt = np.load(out / P.TARGET_RAW, mmap_mode="r")
    past = np.load(out / P.PAST, mmap_mode="r")
    day = np.load(out / P.DAYLIGHT, mmap_mode="r")
    j_ghi = C.PREPROCESS["past_vars"].index("shortwave_radiation")
    n = min(C.PREPROCESS["diag_sample_systems"], len(sysdf))
    pick = np.sort(rng.choice(len(sysdf), size=n, replace=False))
    res = {lag: [] for lag in range(-2, 3)}
    for s in pick:
        y = np.asarray(tgt[s], dtype=np.float64)
        p = int(sysdf.at[s, "point_idx"])
        g = np.asarray(past[p, :, j_ghi], dtype=np.float64)
        dl = np.asarray(day[p]).astype(bool)
        for lag in res:
            gs = np.roll(g, -lag)            # g[k + lag]
            m = dl.copy()
            if lag > 0:
                m[-lag:] = False
            elif lag < 0:
                m[:-lag] = False
            res[lag].append(_corr(y[m], gs[m]))
    med = {str(k): float(np.nanmedian(v)) for k, v in res.items()}
    best = max(med, key=lambda k: med[k])
    log.info("Keselarasan target vs GHI ECMWF (median korelasi per lag jam): %s -> terbaik lag %s",
             {k: round(v, 4) for k, v in med.items()}, best)
    if best != "0":
        log.warning("Korelasi tertinggi BUKAN pada lag 0: periksa konvensi waktu target!")
    return {"median_corr_by_lag_hours": med, "best_lag": int(best), "n_systems": int(n)}


def _gfs_check(grid, sysdf, out) -> dict:
    """Bandingkan radiasi GFS mentah (rata-rata 6 jam) dan hasil de-averaging dengan ECMWF."""
    files = sorted(glob.glob(str(C.RAW_DIR / "exogenous" / "future_gfs" / "init_year=*" / "init_month=*" / "data.parquet")))
    if not files:
        return {}
    cells = pd.read_parquet(out / P.CELLS)
    lut = pd.Series(cells["cell_idx"].to_numpy(), index=cells["future_cell_id"].to_numpy())
    path = files[len(files) // 2]
    inits, raw = month_cube(path, lut, len(cells))
    avg = raw[RAW[0]]                                   # [Cc, n_init, 49]
    hourly = np.clip(deaverage(avg), 0, None)
    past = np.load(out / P.PAST, mmap_mode="r")
    j_ghi = C.PREPROCESS["past_vars"].index("shortwave_radiation")
    # titik ECMWF yang mewakili setiap sel: titik dari sistem pertama di sel tersebut
    cell_point = sysdf.groupby("cell_idx")["point_idx"].first()
    a_raw, a_hour, a_ref = [], [], []
    for ci, p in cell_point.items():
        g = np.asarray(past[p, :, j_ghi], dtype=np.float64)
        for ii, init in enumerate(inits):
            k_init = int((init - grid.base) / pd.Timedelta(hours=1)) - 1   # indeks jam berakhir di init
            ks = k_init + np.arange(1, 49)
            ok = (ks >= 0) & (ks < grid.n_hours)
            if not ok.all():
                continue
            a_raw.append(avg[ci, ii, 1:49]); a_hour.append(hourly[ci, ii, 1:49]); a_ref.append(g[ks])
    if not a_ref:
        return {}
    r_raw = _corr(np.concatenate(a_raw), np.concatenate(a_ref))
    r_hour = _corr(np.concatenate(a_hour), np.concatenate(a_ref))
    log.info("Radiasi GFS vs ECMWF (%s): mentah 6-jaman r=%.3f | de-averaged r=%.3f",
             path.split("init_year=")[1].replace("\\", "/"), r_raw, r_hour)
    if r_hour <= r_raw:
        log.warning("De-averaging tidak meningkatkan korelasi; periksa semantik variabel GFS!")
    return {"file": path, "corr_raw_6h_average": r_raw, "corr_deaveraged_hourly": r_hour}


def run() -> None:
    grid = make_grid()
    out = P.pre_data()
    rep = P.pre_reports()
    sysdf = pd.read_parquet(out / P.SYSTEMS)
    rng = np.random.default_rng(C.PREPROCESS["seed"])
    summary = {"alignment": _alignment(grid, sysdf, out, rng), "gfs_deaveraging": _gfs_check(grid, sysdf, out)}

    miss = np.load(out / P.TARGET_MISSING, mmap_mode="r")
    times = grid.hour_end_times()
    month = (times - pd.Timedelta(minutes=30)).strftime("%Y-%m")
    avail = []
    step = C.PREPROCESS["chunk_systems"]
    acc = np.zeros(grid.n_hours)
    for i in range(0, miss.shape[0], step):
        acc += (1 - np.asarray(miss[i:i + step], dtype=np.float32)).sum(axis=0)
    frac = acc / miss.shape[0]
    for m, v in pd.Series(frac, index=month).groupby(level=0).mean().items():
        avail.append({"month": m, "target_available_fraction": float(v)})
    pd.DataFrame(avail).to_csv(rep / "target_availability_by_month.csv", index=False)

    sizes = {}
    for f in sorted(out.glob("*")):
        if f.is_file():
            sizes[f.name] = human_bytes(f.stat().st_size)
    stats = load_json(out / P.STATS)
    summary.update({
        "grid": grid.to_dict(),
        "n_systems": int(len(sysdf)),
        "n_systems_by_group": sysdf["group"].value_counts().to_dict(),
        "window_counts": stats.get("window_counts"),
        "files": sizes,
        "qc_target": load_json(out / "qc_target.json"),
    })
    save_json(summary, rep / "summary.json")
    save_json(summary, out / "summary.json")
    log.info("Ringkasan preprocessing ditulis ke %s", rep / "summary.json")
