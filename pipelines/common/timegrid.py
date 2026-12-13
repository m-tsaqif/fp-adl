"""Grid waktu per jam dengan konvensi "hour-ending".

Indeks jam k mewakili interval (BASE + k jam, BASE + (k+1) jam] dan diberi label waktu akhirnya.
Konvensi ini sama dengan radiasi ECMWF/Open-Meteo (rata-rata jam sebelumnya), GFS setelah
de-averaging, dan energi PV setengah-jaman UK PV (energi selama 30 menit sebelum timestamp).

Origin hari ke-d: t0 = BASE + d hari + origin_hour. Indeks jam terakhir look-back adalah
t0_idx(d) = 24 d + origin_hour - 1; look-back = [t0_idx-L+1, t0_idx], horizon = [t0_idx+1, t0_idx+T].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as C


@dataclass(frozen=True)
class Grid:
    base: pd.Timestamp          # awal interval pertama (00:00 UTC hari pertama)
    n_days: int
    lookback: int
    horizon: int
    origin_hour: int

    @property
    def n_hours(self) -> int:
        return self.n_days * 24

    def hour_end_times(self) -> pd.DatetimeIndex:
        return pd.date_range(self.base + pd.Timedelta(hours=1), periods=self.n_hours, freq="h")

    def t0_idx(self, day):
        return 24 * np.asarray(day) + self.origin_hour - 1

    def origin_time(self, day) -> pd.DatetimeIndex:
        return self.base + pd.to_timedelta(24 * np.asarray(day) + self.origin_hour, unit="h")

    def day_range(self) -> np.ndarray:
        """Hari yang window lengkapnya (look-back + horizon) berada di dalam grid."""
        d = np.arange(self.n_days)
        t0 = self.t0_idx(d)
        ok = (t0 - self.lookback + 1 >= 0) & (t0 + self.horizon <= self.n_hours - 1)
        return d[ok]

    def days_in_split(self, start: str, end: str) -> np.ndarray:
        """Hari yang SELURUH window-nya berada di [start 00:00, end+1 hari 00:00]."""
        d = self.day_range()
        t0 = self.t0_idx(d)
        w_start = self.base + pd.to_timedelta(t0 - self.lookback + 1, unit="h")   # awal interval pertama
        w_end = self.base + pd.to_timedelta(t0 + self.horizon + 1, unit="h")      # akhir interval terakhir
        s = pd.Timestamp(start, tz="UTC")
        e = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        return d[(w_start >= s) & (w_end <= e)]

    def to_dict(self) -> dict:
        return {"base": str(self.base), "n_days": self.n_days, "n_hours": self.n_hours,
                "lookback": self.lookback, "horizon": self.horizon, "origin_hour": self.origin_hour,
                "convention": "hour-ending: index k = interval (base+k h, base+(k+1) h]"}


def make_grid() -> Grid:
    base = pd.Timestamp(C.DATA["period_start"], tz="UTC")
    end = pd.Timestamp(C.DATA["period_end"], tz="UTC") + pd.Timedelta(days=1)
    n_days = int((end - base) / pd.Timedelta(days=1))
    return Grid(base=base, n_days=n_days, lookback=int(C.WINDOW["lookback"]),
                horizon=int(C.WINDOW["horizon"]), origin_hour=int(C.WINDOW["origin_hour_utc"]))


def hour_index(times, base: pd.Timestamp) -> np.ndarray:
    """Waktu label (akhir interval, UTC) -> indeks jam k. Non-integer -> -1."""
    t = pd.DatetimeIndex(times)
    if t.tz is None:
        t = t.tz_localize("UTC")
    delta = np.asarray((t - base) // pd.Timedelta(seconds=1), dtype=np.int64)   # detik
    k = delta // 3600 - 1
    k[(delta % 3600) != 0] = -1
    return k.astype(np.int64)
