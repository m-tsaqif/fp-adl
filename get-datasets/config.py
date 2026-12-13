"""Konfigurasi pipeline UK PV + exogenous. Ubah nilai di sini, bukan di dalam modul.

Semua waktu dalam UTC. Konvensi label waktu mengikuti masing-masing sumber dan
dijelaskan di datasets/uk_pv/README.md (dibuat otomatis oleh langkah `finalize`).

Path output dan cache bisa dialihkan lewat environment variable:
  UKPV_DATASET_DIR  -> folder dataset akhir   (bawaan: <root>/datasets/uk_pv)
  UKPV_CACHE_DIR    -> folder cache unduhan   (bawaan: get-datasets/cache)
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- periode
# Irisan periode ketiga sumber:
#   UK PV 30 menit           : 2010-11 s.d. 2025-04
#   ECMWF IFS (Open-Meteo)   : 2017-01 s.d. sekarang
#   GFS forecast (dynamical) : init 2021-05-01 00Z s.d. sekarang
PERIOD_START = "2021-05-01"
PERIOD_END = "2025-04-30"            # inklusif (sampai 23:59 UTC)

# ---------------------------------------------------------------- folder
GET_DATASETS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GET_DATASETS_DIR.parent
DATASET_DIR = Path(os.environ.get("UKPV_DATASET_DIR", PROJECT_ROOT / "datasets" / "uk_pv"))
CACHE_DIR = Path(os.environ.get("UKPV_CACHE_DIR", GET_DATASETS_DIR / "cache"))
LOG_DIR = GET_DATASETS_DIR / "logs"

# Wilayah Britania Raya (dipakai untuk memilih sistem dan memotong grid cuaca)
UK_BBOX = {"lat_min": 49.0, "lat_max": 61.5, "lon_min": -9.0, "lon_max": 2.5}

# ---------------------------------------------------------------- target: UK PV
UKPV = {
    "repo_id": "openclimatefix/uk_pv",
    "repo_type": "dataset",
    # Commit dataset yang dipakai (dataset di-update berkala). Ganti ke "main" untuk versi terbaru.
    "revision": "02f17566e1b1a56dc8fd25cfabec67f065066e07",
    "resolutions": ["30_minutely"],          # tambahkan "5_minutely" jika perlu (1.309 sistem, s.d. 2024-11)
    "extra_files": ["metadata.csv", "bad_data.csv", "README.md"],
    # nama kolom di metadata.csv
    "meta_id": "ss_id",
    "meta_lat": "latitude_rounded",
    "meta_lon": "longitude_rounded",
    "meta_start": "start_datetime_GMT",
    "meta_end": "end_datetime_GMT",
    # nama kolom di file data parquet
    "data_id": "ss_id",
    "data_time": "datetime_GMT",
    "data_value": "generation_Wh",
}

# ---------------------------------------------------------------- past exogenous: ECMWF IFS 9 km
# Sumber: Open-Meteo Open Data di AWS (bucket publik, CC BY 4.0, tanpa akun/kuota).
# File dibaca sebagian (hanya titik grid yang dibutuhkan) lewat HTTP Range.
PAST = {
    "name": "ecmwf_ifs",
    "base_url": "https://openmeteo.s3.amazonaws.com/data/ecmwf_ifs",
    "grid": "O1280",                         # reduced Gaussian grid ECMWF (6.599.680 titik)
    "variables": [
        "shortwave_radiation",               # GHI, W/m2, rata-rata 1 jam sebelumnya
        "direct_radiation",                  # radiasi langsung horizontal, W/m2, rata-rata 1 jam sebelumnya
        "cloud_cover",                       # %, sesaat
        "cloud_cover_low",                   # %, sesaat
        "temperature_2m",                    # degC, sesaat
        "dew_point_2m",                      # degC, sesaat
        "precipitation",                     # mm, jumlah 1 jam sebelumnya
        "wind_u_component_10m",              # m/s, sesaat
        "wind_v_component_10m",              # m/s, sesaat
    ],
    # Pilih titik darat terdekat (seperti Open-Meteo API, cell_selection=land) dalam radius ini;
    # jika tidak ada titik darat, pakai titik terdekat. Penting untuk sistem di pesisir.
    "prefer_land": True,
    "land_search_km": 15.0,
    "max_workers": 32,                       # thread paralel untuk HTTP Range (32 ≈ 160 s/bulan; 64 hampir tidak lebih cepat)
    "segment_gap": 30,                       # titik grid berjarak > ini dalam satu baris dibaca terpisah
}

# ---------------------------------------------------------------- future-known: GFS 0.25 deg
# Sumber: dynamical.org NOAA GFS forecast (Zarr publik, CC BY 4.0, tanpa akun).
FUTURE = {
    "name": "gfs",
    "zarr_url": "https://data.dynamical.org/noaa/gfs/forecast/latest.zarr",
    "init_hours": [0, 6, 12, 18],            # run per hari yang disimpan
    "max_lead_hours": 48,                    # lead 0..48 jam (per jam)
    "variables": [
        "downward_short_wave_radiation_flux_surface",   # W/m2, rata-rata sejak reset 6-jaman terakhir
        "total_cloud_cover_atmosphere",                 # %, rata-rata sejak reset 6-jaman terakhir
        "temperature_2m",                               # degC, sesaat
        "relative_humidity_2m",                         # %, sesaat
        "wind_u_10m",                                   # m/s, sesaat
        "wind_v_10m",                                   # m/s, sesaat
        "precipitation_surface",                        # kg m-2 s-1 (= mm/s), rata-rata sejak step sebelumnya
    ],
    "zarr_concurrency": 32,                  # jumlah permintaan paralel di dalam zarr
}

# ---------------------------------------------------------------- jaringan
HTTP = {"retries": 6, "timeout_s": 120, "backoff_s": 2.0}

# ---------------------------------------------------------------- format output
PARQUET_COMPRESSION = "zstd"
