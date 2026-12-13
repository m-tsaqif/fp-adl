"""Pemetaan koordinat ke titik grid cuaca.

- ECMWF O1280: reduced Gaussian grid oktahedral. Baris i = 1..1280 dari kutub utara memiliki
  20 + 4(i-1) titik, simetris di belahan selatan; total 6.599.680 titik. Lintang baris adalah
  lintang Gaussian (akar polinomial Legendre derajat 2560). Bujur titik j di baris i adalah
  j * 360 / nlon_i, mulai dari 0 deg. Indeks global = urutan baris utara->selatan, lalu j.
  Pemetaan ini sudah divalidasi terhadap Open-Meteo API (nilai identik).
- GFS 0.25 deg: grid reguler, lintang 90 -> -90 (721), bujur -180 -> 179.75 (1440).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

EARTH_R_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


@lru_cache(maxsize=None)
def o1280() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lintang per baris utara->selatan, jumlah titik per baris, indeks awal baris)."""
    n = 1280
    half = np.array([20 + 4 * (i - 1) for i in range(1, n + 1)])
    nlon = np.concatenate([half, half[::-1]])
    x, _ = np.polynomial.legendre.leggauss(2 * n)
    lats = np.degrees(np.arcsin(x))[::-1]
    start = np.concatenate([[0], np.cumsum(nlon)[:-1]])
    assert nlon.sum() == 6_599_680
    return lats, nlon, start


def o1280_candidates(lat: np.ndarray, lon: np.ndarray, n_rows: int = 2, n_cols: int = 2) -> dict[str, np.ndarray]:
    """Titik-titik O1280 di sekitar setiap koordinat: (2*n_rows) baris x (2*n_cols+1) kolom.

    Return dict array berbentuk [n_koordinat, n_kandidat], diurutkan dari yang terdekat.
    """
    lats, nlon, start = o1280()
    lat = np.asarray(lat, float)[:, None]
    lon = np.asarray(lon, float)[:, None]
    k = np.searchsorted(-lats, -lat[:, 0])
    rows = np.clip(k[:, None] + np.arange(-n_rows, n_rows)[None, :], 0, len(lats) - 1)
    rows = np.repeat(rows, 2 * n_cols + 1, axis=1)
    dl = 360.0 / nlon[rows]
    base = np.rint((lon % 360.0) / dl).astype(int)
    offs = np.tile(np.arange(-n_cols, n_cols + 1), 2 * n_rows)[None, :]
    col = (base + offs) % nlon[rows]
    glat, glon = lats[rows], col * dl
    d = haversine_km(lat, lon, glat, glon)
    order = np.argsort(d, axis=1)
    take = lambda x: np.take_along_axis(x, order, axis=1)
    return dict(point_id=take(start[rows] + col).astype(np.int64), grid_lat=take(glat),
                grid_lon=take(((glon + 180.0) % 360.0) - 180.0), dist_km=take(d))


def o1280_segments(point_ids: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Kelompokkan point_id menjadi rentang kontigu [a, b) per baris grid.

    Titik dalam satu baris yang berjarak <= gap digabung agar dibaca dengan satu permintaan.
    """
    lats, nlon, start = o1280()
    ids = np.unique(np.asarray(point_ids, np.int64))
    rows = np.searchsorted(start, ids, side="right") - 1
    segs: list[tuple[int, int]] = []
    for r in np.unique(rows):
        p = ids[rows == r]
        a = prev = int(p[0])
        for x in p[1:]:
            x = int(x)
            if x - prev > gap:
                segs.append((a, prev + 1))
                a = x
            prev = x
        segs.append((a, prev + 1))
    return segs


GFS_RES = 0.25
GFS_NLAT, GFS_NLON = 721, 1440


def gfs_nearest(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """Sel GFS 0.25 deg terdekat. cell_id = lat_idx * 1440 + lon_idx."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    lat_idx = np.clip(np.rint((90.0 - lat) / GFS_RES).astype(int), 0, GFS_NLAT - 1)
    lon_idx = np.rint((((lon + 180.0) % 360.0)) / GFS_RES).astype(int) % GFS_NLON
    glat = 90.0 - lat_idx * GFS_RES
    glon = -180.0 + lon_idx * GFS_RES
    return dict(cell_id=(lat_idx * GFS_NLON + lon_idx).astype(np.int64), lat_idx=lat_idx,
                lon_idx=lon_idx, grid_lat=glat, grid_lon=glon,
                dist_km=haversine_km(lat, lon, glat, glon))
