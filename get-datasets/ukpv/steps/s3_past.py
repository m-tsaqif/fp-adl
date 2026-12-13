"""Langkah 3 (past): variabel cuaca teramati/analisis ECMWF IFS 9 km per titik grid, per jam.

Keluaran per bulan: exogenous/past_ecmwf_ifs/year=YYYY/month=MM/data.parquet
  kolom: past_point_id, time (UTC), <variabel ...> (satuan asli Open-Meteo, float32)
Setiap bulan adalah satu unit pekerjaan: file yang sudah ada dilewati (bisa dilanjutkan).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import config as C
from ..common import grids
from ..common import layout as L
from ..common.log import log
from ..sources.openmeteo_ifs import IfsArchive, describe


def run(overwrite: bool = False) -> None:
    if not L.PAST_POINTS.exists():
        raise SystemExit(f"{L.PAST_POINTS} belum ada. Jalankan dulu: python main.py metadata")
    pts = pd.read_parquet(L.PAST_POINTS)
    pid = pts.past_point_id.to_numpy(np.int64)
    segs = grids.o1280_segments(pid, C.PAST["segment_gap"])
    describe()
    log.info("%d titik grid dalam %d segmen baca", len(pid), len(segs))
    arch = IfsArchive()
    months = [m for m in L.months() if overwrite or not L.past_file(m).exists()]
    log.info("%d bulan perlu diproses", len(months))
    for k, m in enumerate(months, 1):
        t = time.time()
        b0, r0 = arch.fs.bytes, arch.fs.requests
        hours = pd.date_range(m.start, m.end, freq="1h", inclusive="left")
        cols = {"past_point_id": np.repeat(pid, len(hours)),
                "time": np.tile(hours.values, len(pid))}
        for v in C.PAST["variables"]:
            cols[v] = arch.read(v, m.start, m.end, pid, segs).reshape(-1)
        df = pd.DataFrame(cols)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        L.write_parquet(df, L.past_file(m), row_group_size=len(hours) * 512)
        nan = float(np.mean([df[v].isna().mean() for v in C.PAST["variables"]]))
        log.info("  [%d/%d] %s: %d baris, NaN %.2f%%, %.0f MB diunduh, %d request, %.0f s",
                 k, len(months), m.tag, len(df), 100 * nan, (arch.fs.bytes - b0) / 1e6,
                 arch.fs.requests - r0, time.time() - t)
    log.info("Selesai: %s", L.ROOT / "exogenous" / f"past_{C.PAST['name']}")
