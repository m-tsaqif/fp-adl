"""Langkah 2: fitur waktu yang diketahui (known time features) dan mask siang.

calendar.npy [K, 4]  : sin/cos jam (tengah interval), sin/cos hari-dalam-tahun
solar.npy    [P, K, 2]: sin(elevasi matahari) tengah interval, GHI clear-sky rata-rata / 1000
daylight.npy [P, K]  : 1 jika matahari di atas ambang selama interval (mask m pada kajian_teoritis)

Fitur matahari dihitung per titik grid ECMWF (jarak ke sistem rata-rata ±4 km; beda geometri
matahari dapat diabaikan) agar ukurannya kecil.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log
from pipelines.common.solar import hourly_solar_features
from pipelines.common.timegrid import make_grid
from pipelines.common.utils import save_json, save_npy

OUTPUTS = [P.CALENDAR, P.SOLAR, P.DAYLIGHT, P.GRID]


def run() -> None:
    grid = make_grid()
    K = grid.n_hours
    times = grid.hour_end_times()
    mid = times - pd.Timedelta(minutes=30)
    hour = mid.hour.to_numpy() + mid.minute.to_numpy() / 60.0
    doy = mid.dayofyear.to_numpy() - 1 + hour / 24.0
    cal = np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                    np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], axis=1)
    out = P.pre_data()
    save_npy(cal.astype(np.float32), out / P.CALENDAR)

    pts = pd.read_parquet(out / P.POINTS)
    n = len(pts)
    solar = np.lib.format.open_memmap(out / P.SOLAR, mode="w+", dtype=np.float32, shape=(n, K, 2))
    day = np.lib.format.open_memmap(out / P.DAYLIGHT, mode="w+", dtype=np.uint8, shape=(n, K))
    step = 64
    for i in range(0, n, step):
        j = min(n, i + step)
        s_mid, ghi, dl = hourly_solar_features(pts["lat"].to_numpy()[i:j], pts["lon"].to_numpy()[i:j],
                                               times, C.PREPROCESS["daylight_elev_deg"])
        solar[i:j, :, 0] = s_mid
        solar[i:j, :, 1] = ghi / 1000.0
        day[i:j] = dl
    solar.flush()
    day.flush()
    frac = float(np.asarray(day[:]).mean())
    del solar, day
    save_json(grid.to_dict(), out / P.GRID)
    log.info("Grid: %d hari x 24 = %d jam (mulai %s). Titik: %d. Fraksi jam siang: %.3f",
             grid.n_days, K, grid.base, n, frac)
