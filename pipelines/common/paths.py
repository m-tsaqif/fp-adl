"""Semua lokasi file output. Dihitung saat dipanggil agar override config/env ikut berlaku.

outputs/
  preprocessing/
    data/        array siap model (.npy), tabel sistem, statistik normalisasi, indeks window
    reports/     diagnostik dan ringkasan preprocessing
    logs/
  training/<run>/       history.csv, ringkasan, log
  forecasting/<run>/    metrik, forecast, interpretabilitas, log
  visualization/<run>/  gambar .png, log
models/<run>/           best.pt, last.pt, conformal.json, model_card.json
"""
from __future__ import annotations

from pathlib import Path

import config as C


# ---------------------------------------------------------------- preprocessing
def pre_dir() -> Path:
    return C.OUTPUT_DIR / "preprocessing"


def pre_data() -> Path:
    return pre_dir() / "data"


def pre_reports() -> Path:
    return pre_dir() / "reports"


def pre_logs() -> Path:
    return pre_dir() / "logs"


def pre_file(name: str) -> Path:
    return pre_data() / name


# nama file array preprocessing (satu sumber kebenaran)
SYSTEMS = "systems.parquet"
POINTS = "points.parquet"
CELLS = "cells.parquet"
CALENDAR = "calendar.npy"            # [K, 4]   sin/cos jam, sin/cos hari-dalam-tahun
SOLAR = "solar.npy"                  # [P, K, 2] sin(elevasi), GHI clear-sky / 1000
DAYLIGHT = "daylight.npy"            # [P, K]   uint8, mask siang
TARGET_RAW = "target_cf.npy"         # [S, K]   capacity factor setelah QC (NaN = hilang)
TARGET_FILLED = "target_cf_filled.npy"   # [S, K] untuk input model
TARGET_MISSING = "target_missing.npy"    # [S, K] uint8
PAST = "past.npy"                    # [P, K, E] satuan asli (belum distandarkan)
FUTURE = "future.npy"                # [Cc, D, T, Ef] satuan asli, per origin harian
FUTURE_RANK = "future_rank.npy"      # [Cc, D] int8 run yang dipakai (0=terbaru, -1=tidak ada)
STATIC = "static.npy"                # [S, A]   atribut statis mentah
STATS = "stats.json"                 # konstanta normalisasi (hanya dari data train)
GRID = "grid.json"                   # definisi grid waktu
WINDOWS = "windows_{split}.npy"      # [n, 2] int32 (sys_idx, day_idx)
SPLITS = ("train", "val", "calib", "test_seen", "test_holdout")


# ---------------------------------------------------------------- training / model
def train_dir(run: str) -> Path:
    return C.OUTPUT_DIR / "training" / run


def model_dir(run: str) -> Path:
    return C.MODELS_DIR / run


def forecast_dir(run: str) -> Path:
    return C.OUTPUT_DIR / "forecasting" / run


def viz_dir(run: str) -> Path:
    return C.OUTPUT_DIR / "visualization" / run
