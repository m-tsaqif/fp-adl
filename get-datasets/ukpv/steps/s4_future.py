"""Langkah 4 (future): ramalan GFS 0.25 deg per sel grid, untuk setiap run dan lead time.

Keluaran per bulan run (init): exogenous/future_gfs/init_year=YYYY/init_month=MM/data.parquet
  kolom: future_cell_id, init_time (UTC), lead_hours, valid_time (= init_time + lead), <variabel ...>
Nilai disimpan apa adanya dari GFS (tanpa de-averaging); lihat README dataset untuk definisinya.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import config as C
from ..common import layout as L
from ..common.log import log
from ..sources.dynamical_gfs import GfsForecast


def run(overwrite: bool = False) -> None:
    if not L.FUTURE_CELLS.exists():
        raise SystemExit(f"{L.FUTURE_CELLS} belum ada. Jalankan dulu: python main.py metadata")
    cells = pd.read_parquet(L.FUTURE_CELLS)
    i0, i1 = int(cells.lat_idx.min()), int(cells.lat_idx.max()) + 1
    j0, j1 = int(cells.lon_idx.min()), int(cells.lon_idx.max()) + 1
    li = cells.lat_idx.to_numpy() - i0
    lj = cells.lon_idx.to_numpy() - j0
    cid = cells.future_cell_id.to_numpy(np.int64)
    gfs = GfsForecast()
    log.info("%d sel GFS, kotak baca %dx%d sel, run %s UTC, lead 0..%d jam, %d variabel",
             len(cells), i1 - i0, j1 - j0, C.FUTURE["init_hours"], C.FUTURE["max_lead_hours"],
             len(C.FUTURE["variables"]))
    months = [m for m in L.months() if overwrite or not L.future_file(m).exists()]
    log.info("%d bulan perlu diproses", len(months))
    nlead = len(gfs.lead_hours)
    for k, m in enumerate(months, 1):
        t = time.time()
        idx = gfs.inits_in(m)
        if len(idx) == 0:
            log.warning("  %s: tidak ada run GFS di bulan ini (dilewati)", m.tag)
            continue
        data = gfs.read(idx, slice(i0, i1), slice(j0, j1))
        inits = gfs.init_times[idx]
        n_i, n_c = len(idx), len(cid)
        # urutan baris: sel -> init -> lead
        cols = {"future_cell_id": np.repeat(cid, n_i * nlead),
                "init_time": np.tile(np.repeat(inits.values, nlead), n_c),
                "lead_hours": np.tile(gfs.lead_hours, n_i * n_c)}
        for v, arr in data.items():
            cols[v] = arr[:, :, li, lj].transpose(2, 0, 1).reshape(-1)
        df = pd.DataFrame(cols)
        df["init_time"] = pd.to_datetime(df["init_time"], utc=True)
        df.insert(3, "valid_time", df.init_time + pd.to_timedelta(df.lead_hours.astype(int), unit="h"))
        L.write_parquet(df, L.future_file(m), row_group_size=n_i * nlead * 256)
        slots = pd.date_range(m.start, m.end, freq="6h", inclusive="left")
        expected = int(np.isin(slots.hour, C.FUTURE["init_hours"]).sum())
        nan = float(np.mean([df[v].isna().mean() for v in data]))
        log.info("  [%d/%d] %s: %d/%d run, %d baris, NaN %.2f%%, %.0f s",
                 k, len(months), m.tag, n_i, expected, len(df), 100 * nan, time.time() - t)
    log.info("Selesai: %s", L.ROOT / "exogenous" / f"future_{C.FUTURE['name']}")
