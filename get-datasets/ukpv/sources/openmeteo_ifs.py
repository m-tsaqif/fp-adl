"""Klien arsip ECMWF IFS 9 km di Open-Meteo Open Data (AWS, CC BY 4.0, tanpa akun).

Struktur bucket per variabel:
  data/ecmwf_ifs/<var>/year_YYYY.om   tahun penuh (2017..2022), sumbu waktu mulai 1 Jan 00:00 UTC
  data/ecmwf_ifs/<var>/chunk_N.om     504 jam: jam ke-(N*504) s.d. (N+1)*504 sejak 1970-01-01 UTC
Bentuk array: [1, 6.599.680 titik O1280, jam], chunk internal [1, 6, 504], float32.
Nilai pada jam t: radiasi = rata-rata (t-1, t]; presipitasi = jumlah (t-1, t]; lainnya sesaat di t.
"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import omfiles
import pandas as pd

import config as C
from ..common import grids
from ..common.http import HttpRangeFS, s3_list
from ..common.log import log

CHUNK_HOURS = 504
BUCKET_URL = C.PAST["base_url"].split("/data/")[0]
PREFIX = "data/" + C.PAST["base_url"].split("/data/")[1]


@dataclass
class FilePart:
    url: str
    file_i0: int     # indeks waktu awal di dalam file
    file_i1: int     # indeks waktu akhir (eksklusif)
    out_i0: int      # posisi di array keluaran
    out_i1: int


class IfsArchive:
    def __init__(self):
        self.fs = HttpRangeFS()
        self._index: dict[str, tuple[set[int], set[int]]] = {}
        self._local = threading.local()

    # ------------------------------------------------------------ katalog file
    def _files(self, var: str) -> tuple[set[int], set[int]]:
        if var not in self._index:
            keys = [k for k, _ in s3_list(BUCKET_URL, f"{PREFIX}/{var}/")]
            years = {int(m.group(1)) for k in keys if (m := re.search(r"year_(\d{4})\.om$", k))}
            chunks = {int(m.group(1)) for k in keys if (m := re.search(r"chunk_(\d+)\.om$", k))}
            if not years and not chunks:
                raise RuntimeError(f"Variabel {var} tidak ditemukan di {C.PAST['base_url']}")
            self._index[var] = (years, chunks)
        return self._index[var]

    def plan(self, var: str, start: pd.Timestamp, end: pd.Timestamp) -> list[FilePart]:
        """Potong rentang [start, end) per jam menjadi bagian-bagian file .om."""
        years, chunks = self._files(var)
        hours = pd.date_range(start, end, freq="1h", inclusive="left")
        epoch_h = ((hours - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy()
        parts: list[FilePart] = []
        i = 0
        while i < len(hours):
            y = hours[i].year
            if y in years:
                y0 = pd.Timestamp(f"{y}-01-01", tz="UTC")
                j = i
                while j < len(hours) and hours[j].year == y:
                    j += 1
                fi0 = int((hours[i] - y0) // pd.Timedelta(hours=1))
                parts.append(FilePart(f"{C.PAST['base_url']}/{var}/year_{y}.om", fi0, fi0 + (j - i), i, j))
            else:
                n = int(epoch_h[i] // CHUNK_HOURS)
                if n not in chunks:
                    raise RuntimeError(f"{var}: file chunk_{n}.om (jam {hours[i]}) tidak ada di bucket")
                j = i
                while j < len(hours) and hours[j].year not in years and epoch_h[j] // CHUNK_HOURS == n:
                    j += 1
                fi0 = int(epoch_h[i] - n * CHUNK_HOURS)
                parts.append(FilePart(f"{C.PAST['base_url']}/{var}/chunk_{n}.om", fi0, fi0 + (j - i), i, j))
            i = j
        return parts

    # ------------------------------------------------------------ pembacaan
    def _reader(self, url: str):
        cache = getattr(self._local, "readers", None)
        if cache is None:
            cache = self._local.readers = {}
        if url not in cache:
            cache[url] = omfiles.OmFileReader.from_fsspec(self.fs, url)
        return cache[url]

    def read(self, var: str, start: pd.Timestamp, end: pd.Timestamp, point_ids: np.ndarray,
             segments: list[tuple[int, int]]) -> np.ndarray:
        """Array float32 [len(point_ids), jam] untuk titik-titik yang diminta (urutan point_ids)."""
        pid = np.asarray(point_ids, np.int64)
        n_hours = int((end - start) // pd.Timedelta(hours=1))
        out = np.full((len(pid), n_hours), np.nan, np.float32)
        parts = self.plan(var, start, end)
        seg_rows = []
        for a, b in segments:
            rows = np.nonzero((pid >= a) & (pid < b))[0]
            if len(rows):
                seg_rows.append((a, b, rows, pid[rows] - a))

        def work(part: FilePart, a: int, b: int, rows: np.ndarray, local: np.ndarray):
            arr = self._reader(part.url).read_array(
                (slice(0, 1), slice(a, b), slice(part.file_i0, part.file_i1)))
            arr = np.asarray(arr, np.float32).reshape(b - a, part.file_i1 - part.file_i0)
            out[rows, part.out_i0:part.out_i1] = arr[local]

        with ThreadPoolExecutor(C.PAST["max_workers"]) as ex:
            futs = [ex.submit(work, p, a, b, rows, local)
                    for p in parts for a, b, rows, local in seg_rows]
            for f in as_completed(futs):
                f.result()
        return out


def read_static(name: str, point_ids: np.ndarray) -> np.ndarray:
    """Nilai field statis (soil_type, HSURF) untuk point_id yang diminta."""
    fs = HttpRangeFS()
    r = omfiles.OmFileReader.from_fsspec(fs, f"{C.PAST['base_url']}/static/{name}.om")
    pid = np.asarray(point_ids, np.int64)
    uniq = np.unique(pid)
    vals = {}
    for a, b in grids.o1280_segments(uniq, gap=400):
        arr = np.asarray(r.read_array((slice(0, 1), slice(a, b))), np.float32).reshape(-1)
        for p in uniq[(uniq >= a) & (uniq < b)]:
            vals[int(p)] = arr[p - a]
    return np.array([vals[int(p)] for p in pid], np.float32)


def map_points(lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    """Titik O1280 untuk setiap koordinat.

    Seperti pilihan bawaan Open-Meteo (cell_selection=land): pilih titik darat terdekat dalam
    radius PAST['land_search_km']; jika tidak ada, pakai titik terdekat apa pun. Darat ditentukan
    dari field statis soil_type (0 = air/laut).
    """
    g = grids.o1280_candidates(lat, lon)
    n, k = g["point_id"].shape
    choice = np.zeros(n, int)
    is_land = np.ones(n, bool)
    if C.PAST.get("prefer_land", True):
        soil = read_static("soil_type", g["point_id"].reshape(-1)).reshape(n, k)
        land = (soil > 0) & (g["dist_km"] <= C.PAST["land_search_km"])
        has = land.any(axis=1)
        choice = np.where(has, land.argmax(axis=1), 0)   # kandidat sudah urut jarak
        is_land = has | (soil[:, 0] > 0)
        log.info("Titik ECMWF IFS: %d sistem dipindah dari titik laut ke titik darat terdekat, "
                 "%d tetap di titik laut (tidak ada titik darat <= %.0f km)",
                 int((choice > 0).sum()), int((~is_land).sum()), C.PAST["land_search_km"])
    pick = lambda x: x[np.arange(n), choice]
    out = pd.DataFrame({"past_point_id": pick(g["point_id"]), "past_grid_lat": pick(g["grid_lat"]),
                        "past_grid_lon": pick(g["grid_lon"]), "past_dist_km": pick(g["dist_km"]),
                        "past_is_land": is_land})
    out["past_grid_elevation_m"] = read_static("HSURF", out.past_point_id.values)
    out.loc[out.past_grid_elevation_m <= -900, "past_grid_elevation_m"] = np.nan
    return out


def describe() -> None:
    log.info("Past exogenous: %s, %d variabel, grid %s", C.PAST["base_url"],
             len(C.PAST["variables"]), C.PAST["grid"])
