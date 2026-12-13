"""Langkah 2 (metadata): tabel sistem + pemetaan ke titik grid cuaca.

Masukan : datasets/uk_pv/metadata/source/metadata.csv (dari langkah pv)
Keluaran: metadata/systems.parquet           kolom asli metadata.csv + kolom pemetaan grid
          metadata/past_grid_points.parquet  titik ECMWF IFS O1280 yang dipakai
          metadata/future_grid_cells.parquet sel GFS 0.25 deg yang dipakai
Sistem dipilih jika rentang datanya beririsan dengan periode dan koordinatnya di dalam UK_BBOX.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from ..common import grids
from ..common import layout as L
from ..common.log import log
from ..sources.openmeteo_ifs import map_points


def run() -> None:
    src = L.SOURCE / "metadata.csv"
    if not src.exists():
        raise SystemExit(f"{src} belum ada. Jalankan dulu: python main.py pv")
    meta = pd.read_csv(src)
    k = C.UKPV
    need = [k["meta_id"], k["meta_lat"], k["meta_lon"], k["meta_start"], k["meta_end"]]
    missing = [c for c in need if c not in meta.columns]
    if missing:
        raise RuntimeError(f"Kolom {missing} tidak ada di metadata.csv. Kolom tersedia: {list(meta.columns)}")
    n0 = len(meta)
    t0, t1 = L.period()
    start = pd.to_datetime(meta[k["meta_start"]], utc=True, errors="coerce")
    end = pd.to_datetime(meta[k["meta_end"]], utc=True, errors="coerce")
    lat, lon = meta[k["meta_lat"]], meta[k["meta_lon"]]
    b = C.UK_BBOX
    in_bbox = lat.between(b["lat_min"], b["lat_max"]) & lon.between(b["lon_min"], b["lon_max"])
    overlap = (start < t1) & (end >= t0)
    keep = in_bbox & overlap & meta[k["meta_id"]].notna()
    log.info("metadata.csv: %d sistem; di luar bbox/koordinat kosong: %d; tidak beririsan periode: %d; dipakai: %d",
             n0, int((~in_bbox).sum()), int((in_bbox & ~overlap).sum()), int(keep.sum()))
    sy = meta[keep].drop_duplicates(k["meta_id"]).reset_index(drop=True)

    past = map_points(sy[k["meta_lat"]].values, sy[k["meta_lon"]].values)
    fut = grids.gfs_nearest(sy[k["meta_lat"]].values, sy[k["meta_lon"]].values)
    fut = pd.DataFrame({"future_cell_id": fut["cell_id"], "future_grid_lat": fut["grid_lat"],
                        "future_grid_lon": fut["grid_lon"], "future_dist_km": fut["dist_km"],
                        "_lat_idx": fut["lat_idx"], "_lon_idx": fut["lon_idx"]})
    systems = pd.concat([sy, past, fut.drop(columns=["_lat_idx", "_lon_idx"])], axis=1)
    L.write_parquet(systems, L.SYSTEMS)
    systems.to_csv(L.SYSTEMS.with_suffix(".csv"), index=False)

    pts = (pd.concat([past, sy[[k["meta_id"]]]], axis=1)
           .groupby(["past_point_id", "past_grid_lat", "past_grid_lon", "past_is_land", "past_grid_elevation_m"],
                    as_index=False, dropna=False)
           .agg(n_systems=(k["meta_id"], "size")).sort_values("past_point_id"))
    L.write_parquet(pts, L.PAST_POINTS)
    cells = (pd.concat([fut, sy[[k["meta_id"]]]], axis=1)
             .groupby(["future_cell_id", "future_grid_lat", "future_grid_lon", "_lat_idx", "_lon_idx"],
                      as_index=False)
             .agg(n_systems=(k["meta_id"], "size"))
             .rename(columns={"_lat_idx": "lat_idx", "_lon_idx": "lon_idx"})
             .sort_values("future_cell_id"))
    L.write_parquet(cells, L.FUTURE_CELLS)
    log.info("Tulis %s (%d sistem), %d titik ECMWF IFS (jarak rata-rata %.1f km), %d sel GFS (%.1f km)",
             L.SYSTEMS, len(systems), len(pts), past.past_dist_km.mean(), len(cells), fut.future_dist_km.mean())
    log.info("Rentang bujur/lintang sistem: lat %.2f..%.2f, lon %.2f..%.2f",
             np.nanmin(sy[k["meta_lat"]]), np.nanmax(sy[k["meta_lat"]]),
             np.nanmin(sy[k["meta_lon"]]), np.nanmax(sy[k["meta_lon"]]))
