"""Klien NOAA GFS forecast 0.25 deg dari dynamical.org (Zarr v3 publik, CC BY 4.0, tanpa akun).

Dimensi: init_time (setiap 6 jam sejak 2021-05-01 00Z) x lead_time (0-120 jam per jam, lalu 3-jaman)
x latitude (90 -> -90) x longitude (-180 -> 179.75). Chunk internal [1, 105, 121, 121], sehingga
memotong wilayah UK hanya membaca 1-4 chunk per variabel per run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
import zarr

import config as C
from ..common.layout import Month
from ..common.log import log


class GfsForecast:
    def __init__(self):
        zarr.config.set({"async.concurrency": C.FUTURE["zarr_concurrency"]})
        self.ds = xr.open_zarr(C.FUTURE["zarr_url"], chunks=None, decode_timedelta=True)
        a = self.ds.attrs
        log.info("GFS: %s v%s, %s", a.get("name"), a.get("dataset_version"), a.get("time_domain"))
        missing = [v for v in C.FUTURE["variables"] if v not in self.ds]
        if missing:
            raise RuntimeError(f"Variabel GFS tidak ada di Zarr: {missing}")
        lead_h = self.ds.lead_time.values / np.timedelta64(1, "h")
        self.lead_idx = np.nonzero(lead_h <= C.FUTURE["max_lead_hours"])[0]
        self.lead_hours = lead_h[self.lead_idx].astype(np.int16)
        self.init_times = pd.DatetimeIndex(self.ds.init_time.values).tz_localize("UTC")

    @property
    def version(self) -> str:
        return str(self.ds.attrs.get("dataset_version"))

    def inits_in(self, m: Month) -> np.ndarray:
        t = self.init_times
        sel = (t >= m.start) & (t < m.end) & np.isin(t.hour, C.FUTURE["init_hours"])
        return np.nonzero(sel)[0]

    def read(self, init_idx: np.ndarray, lat_idx: slice, lon_idx: slice) -> dict[str, np.ndarray]:
        """dict var -> array float32 [init, lead, lat, lon] untuk kotak indeks yang diminta."""
        sub = self.ds.isel(init_time=init_idx, lead_time=self.lead_idx, latitude=lat_idx, longitude=lon_idx)
        out = {}
        for v in C.FUTURE["variables"]:
            out[v] = np.asarray(sub[v].values, np.float32)
        return out

    def attrs(self, var: str) -> dict:
        return dict(self.ds[var].attrs)
