"""Langkah 1: seleksi sistem, holdout spasial, indeks titik grid, atribut statis.

Output: systems.parquet, points.parquet, cells.parquet, static.npy
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log
from pipelines.common.timegrid import make_grid
from pipelines.common.utils import save_npy

OUTPUTS = [P.SYSTEMS, P.POINTS, P.CELLS, P.STATIC]
STATIC_NAMES = ["log_kwp", "tilt_deg", "sin_azimuth", "cos_azimuth", "lat", "lon", "elevation_m"]


def _blocks(lat: pd.Series, lon: pd.Series, deg: float) -> pd.Series:
    return (np.floor(lat / deg).astype(int).astype(str) + "_" + np.floor(lon / deg).astype(int).astype(str))


def _stratified_sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Ambil n sistem secara proporsional per blok spasial."""
    frac = n / len(df)
    parts = []
    for _, g in df.groupby("block", sort=True):
        k = int(round(len(g) * frac))
        if k > 0:
            parts.append(g.iloc[rng.choice(len(g), size=min(k, len(g)), replace=False)])
    out = pd.concat(parts)
    if len(out) > n:
        out = out.iloc[rng.choice(len(out), size=n, replace=False)]
    return out


def _holdout(df: pd.DataFrame, frac: float, rng: np.random.Generator) -> pd.Series:
    """Pilih blok spasial utuh sampai ±frac sistem masuk holdout."""
    counts = df.groupby("block").size()
    order = rng.permutation(counts.index.to_numpy())
    target = frac * len(df)
    chosen, total = [], 0
    for b in order:
        if total >= target:
            break
        chosen.append(b)
        total += counts[b]
    return df["block"].isin(set(chosen))


def run() -> None:
    pp = C.PREPROCESS
    grid = make_grid()
    src = C.RAW_DIR / "metadata" / "systems.parquet"
    if not src.exists():
        raise SystemExit(f"Tidak menemukan {src}. Jalankan get-datasets terlebih dulu.")
    df = pd.read_parquet(src)
    n0 = len(df)
    df["coverage"] = df["target_n_obs"].fillna(0) / (grid.n_hours * 2)
    keep = (
        (df["coverage"] >= pp["min_coverage"])
        & (df["kWp"] > pp["kwp_min"]) & (df["kWp"] <= pp["kwp_max"])
        & df["past_point_id"].notna() & df["future_cell_id"].notna()
        & df["latitude_rounded"].notna() & df["longitude_rounded"].notna()
    )
    df = df[keep].copy()
    log.info("Sistem: %d di metadata -> %d lolos (coverage >= %.2f, %.1f < kWp <= %.1f)",
             n0, len(df), pp["min_coverage"], pp["kwp_min"], pp["kwp_max"])

    rng = np.random.default_rng(pp["seed"])
    df["block"] = _blocks(df["latitude_rounded"], df["longitude_rounded"], pp["holdout_block_deg"])
    if pp["max_systems"] and len(df) > int(pp["max_systems"]):
        df = _stratified_sample(df, int(pp["max_systems"]), rng)
        log.info("Sampel terstratifikasi spasial: %d sistem", len(df))

    is_ho = _holdout(df, pp["holdout_fraction"], rng)
    df["group"] = np.where(is_ho, "holdout", "train")
    df = df.sort_values("ss_id").reset_index(drop=True)
    df["sys_idx"] = np.arange(len(df), dtype=np.int32)
    # identitas untuk embedding: 0 = "unknown" (dipakai sistem holdout), 1..n_train untuk sistem train
    sid = np.zeros(len(df), dtype=np.int32)
    tr = df["group"].to_numpy() == "train"
    sid[tr] = np.arange(1, tr.sum() + 1)
    df["series_id"] = sid

    # titik ECMWF dan sel GFS yang dipakai
    pts = (df.groupby("past_point_id", sort=True)
             .agg(lat=("past_grid_lat", "first"), lon=("past_grid_lon", "first"),
                  elevation_m=("past_grid_elevation_m", "first"), n_systems=("ss_id", "size"))
             .reset_index())
    pts["point_idx"] = np.arange(len(pts), dtype=np.int32)
    cells = (df.groupby("future_cell_id", sort=True)
               .agg(lat=("future_grid_lat", "first"), lon=("future_grid_lon", "first"),
                    n_systems=("ss_id", "size"))
               .reset_index())
    cells["cell_idx"] = np.arange(len(cells), dtype=np.int32)
    df = df.merge(pts[["past_point_id", "point_idx"]], on="past_point_id", how="left")
    df = df.merge(cells[["future_cell_id", "cell_idx"]], on="future_cell_id", how="left")
    df = df.sort_values("sys_idx").reset_index(drop=True)

    elev = df["past_grid_elevation_m"].astype(float)
    elev = elev.fillna(elev.median())
    az = np.radians(df["orientation"].astype(float).fillna(180.0))
    static = np.stack([
        np.log(df["kWp"].astype(float)),
        df["tilt"].astype(float).fillna(df["tilt"].median()),
        np.sin(az), np.cos(az),
        df["latitude_rounded"].astype(float), df["longitude_rounded"].astype(float),
        elev,
    ], axis=1).astype(np.float32)

    cols = ["sys_idx", "ss_id", "group", "series_id", "kWp", "tilt", "orientation",
            "latitude_rounded", "longitude_rounded", "block", "coverage",
            "past_point_id", "point_idx", "past_dist_km", "future_cell_id", "cell_idx", "future_dist_km"]
    out = P.pre_data()
    out.mkdir(parents=True, exist_ok=True)
    df[cols].rename(columns={"latitude_rounded": "lat", "longitude_rounded": "lon"}).to_parquet(out / P.SYSTEMS)
    pts.to_parquet(out / P.POINTS)
    cells.to_parquet(out / P.CELLS)
    save_npy(static, out / P.STATIC)
    log.info("Train: %d sistem | holdout: %d sistem (%d blok %.1f°) | titik ECMWF: %d | sel GFS: %d",
             int(tr.sum()), int((~tr).sum()), df.loc[~tr, "block"].nunique(), pp["holdout_block_deg"],
             len(pts), len(cells))
