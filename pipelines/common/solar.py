"""Geometri matahari (algoritme NOAA) dan GHI clear-sky (Haurwitz), vektorisasi numpy.

Akurasi elevasi sekitar 0,1-0,5 derajat; cukup untuk fitur waktu, mask siang, dan QC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _time_terms(times: pd.DatetimeIndex):
    """Deklinasi (rad) dan equation of time (menit) untuk setiap waktu (UTC)."""
    t = pd.DatetimeIndex(times)
    if t.tz is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    jd = t.to_julian_date().to_numpy(np.float64)
    jc = (jd - 2451545.0) / 36525.0
    l0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360.0)
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    mr = np.radians(m)
    ctr = (np.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
           + np.sin(2 * mr) * (0.019993 - 0.000101 * jc) + np.sin(3 * mr) * 0.000289)
    true_long = l0 + ctr
    omega = np.radians(125.04 - 1934.136 * jc)
    app_long = true_long - 0.00569 - 0.00478 * np.sin(omega)
    mean_obliq = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    obliq = np.radians(mean_obliq + 0.00256 * np.cos(omega))
    decl = np.arcsin(np.sin(obliq) * np.sin(np.radians(app_long)))
    y = np.tan(obliq / 2) ** 2
    l0r = np.radians(l0)
    eot = 4 * np.degrees(y * np.sin(2 * l0r) - 2 * ecc * np.sin(mr)
                         + 4 * ecc * y * np.sin(mr) * np.cos(2 * l0r)
                         - 0.5 * y * y * np.sin(4 * l0r) - 1.25 * ecc * ecc * np.sin(2 * mr))
    minutes = (t.hour * 60 + t.minute + t.second / 60.0).to_numpy(np.float64)
    return decl, eot, minutes


def sin_elevation(lat_deg: np.ndarray, lon_deg: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """sin(elevasi matahari) berukuran [n_lokasi, n_waktu]."""
    decl, eot, minutes = _time_terms(times)
    lat = np.radians(np.asarray(lat_deg, np.float64))[:, None]
    lon = np.asarray(lon_deg, np.float64)[:, None]
    tst = np.mod(minutes[None, :] + eot[None, :] + 4.0 * lon, 1440.0)
    ha = np.radians(tst / 4.0 - 180.0)
    return np.sin(lat) * np.sin(decl)[None, :] + np.cos(lat) * np.cos(decl)[None, :] * np.cos(ha)


def haurwitz_ghi(sin_elev: np.ndarray) -> np.ndarray:
    """GHI clear-sky (W/m2) model Haurwitz: 1098 cos z exp(-0.057 / cos z)."""
    cz = np.clip(sin_elev, 1e-6, None)
    ghi = 1098.0 * cz * np.exp(-0.057 / cz)
    return np.where(sin_elev > 0, ghi, 0.0)


def hourly_solar_features(lat_deg, lon_deg, hour_end: pd.DatetimeIndex, daylight_elev_deg: float):
    """Fitur matahari untuk interval hour-ending (t-1 jam, t].

    Return:
        sin_elev_mid [n, K]  sin elevasi di tengah interval
        ghi_cs      [n, K]  rata-rata GHI clear-sky dalam interval (aturan Simpson)
        daylight    [n, K]  1 jika elevasi maksimum (awal/tengah/akhir) > daylight_elev_deg
    """
    start = hour_end - pd.Timedelta(hours=1)
    mid = hour_end - pd.Timedelta(minutes=30)
    s0 = sin_elevation(lat_deg, lon_deg, start)
    s1 = sin_elevation(lat_deg, lon_deg, mid)
    s2 = sin_elevation(lat_deg, lon_deg, hour_end)
    ghi = (haurwitz_ghi(s0) + 4 * haurwitz_ghi(s1) + haurwitz_ghi(s2)) / 6.0
    thr = np.sin(np.radians(daylight_elev_deg))
    daylight = (np.maximum(np.maximum(s0, s1), s2) > thr)
    return s1, ghi, daylight
