"""Konfigurasi terpusat untuk semua pipeline (preprocessing, model, training, forecasting, visualisasi).

Semua nilai bisa ditimpa dari CLI tanpa mengubah file ini:
    python main.py train --set TRAIN.epochs=5 --set MODEL.adaptive=False

Folder output bisa dialihkan lewat variabel lingkungan (berguna untuk uji cepat):
    FPADL_OUTPUT_DIR, FPADL_MODELS_DIR, FPADL_RAW_DIR
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
RAW_DIR = Path(os.environ.get("FPADL_RAW_DIR", ROOT / "datasets" / "uk_pv"))   # hasil get-datasets
OUTPUT_DIR = Path(os.environ.get("FPADL_OUTPUT_DIR", ROOT / "outputs"))        # semua output pipeline
MODELS_DIR = Path(os.environ.get("FPADL_MODELS_DIR", ROOT / "models"))         # model hasil training

RUN_NAME = "adaptive_patchtst"      # nama run default (folder di models/, outputs/training/, ...)

# --------------------------------------------------------------------------- data & split
DATA = {
    "period_start": "2021-05-01",   # 00:00 UTC; grid per jam "hour-ending" mulai interval (00:00, 01:00]
    "period_end": "2025-04-30",     # inklusif
    # Split waktu global. Sebuah window (look-back + horizon) masuk ke suatu split
    # hanya jika SELURUH rentang waktunya berada di dalam periode split tersebut,
    # sehingga tidak ada window yang melintasi batas split.
    "train_start": "2021-05-01", "train_end": "2023-12-31",
    "val_start": "2024-01-01", "val_end": "2024-06-30",
    "test_start": "2024-07-01", "test_end": "2025-04-30",
}

WINDOW = {
    "lookback": 168,         # L: 7 hari
    "horizon": 24,           # T: 24 jam ke depan
    "origin_hour_utc": 0,    # satu origin per hari pada 00:00 UTC
}

# --------------------------------------------------------------------------- preprocessing
PREPROCESS = {
    # seleksi sistem
    "min_coverage": 0.70,            # fraksi setengah-jam terisi selama periode
    "kwp_min": 0.5, "kwp_max": 20.0,
    "max_systems": None,             # None = semua yang lolos; angka = sampel terstratifikasi spasial
    "seed": 42,
    # holdout spasial (uji cold-start): blok lat/lon diberikan utuh ke holdout
    "holdout_fraction": 0.15,
    "holdout_block_deg": 0.5,
    # kontrol kualitas target (dalam capacity factor, cf = daya / kWp)
    "neg_tolerance_cf": 0.02,        # -0.02 <= cf < 0 -> 0 ; cf < -0.02 -> NaN
    "cf_max": 1.2,                   # cf > 1.2 -> NaN
    "outage_min_clearsky_cf": 1.0,   # hari dengan potensi clear-sky >= 1 kWh/kWp ...
    "outage_max_ratio": 0.01,        # ... tetapi energi < 1% potensi -> seluruh hari NaN (outage)
    "night_max_cf": 0.05,            # cf > 0.05 saat matahari jauh di bawah horizon -> NaN
    "daylight_elev_deg": -3.0,       # mask siang: elevasi maks dalam interval > -3 derajat
    # pengisian celah untuk INPUT model (target asli tetap NaN untuk loss/metrik)
    "fill_short_gap_hours": 2,       # celah <= 2 jam: interpolasi linear
    "fill_days_back": 3,             # celah lebih panjang: nilai jam yang sama 1..3 hari sebelumnya
    # variabel exogen
    "past_vars": [                   # ECMWF IFS (Open-Meteo), nama kolom file mentah / turunan
        "shortwave_radiation", "direct_radiation", "cloud_cover", "cloud_cover_low",
        "temperature_2m", "dew_point_2m", "precipitation", "wind_speed_10m",
    ],
    "future_vars": [                 # NOAA GFS (dynamical.org), setelah de-averaging & konversi
        "gfs_shortwave_radiation", "gfs_cloud_cover", "gfs_temperature_2m",
        "gfs_relative_humidity_2m", "gfs_wind_speed_10m", "gfs_precipitation",
    ],
    # besaran yang sama distandarkan dengan konstanta past yang sama (kajian_teoritis Stage 1)
    "future_stats_from_past": {
        "gfs_shortwave_radiation": "shortwave_radiation",
        "gfs_cloud_cover": "cloud_cover",
        "gfs_temperature_2m": "temperature_2m",
        "gfs_wind_speed_10m": "wind_speed_10m",
        "gfs_precipitation": "precipitation",
    },
    "log1p_vars": ["precipitation", "gfs_precipitation"],
    "gfs_availability_delay_h": 5,   # run GFS dipakai hanya jika init_time <= origin - 5 jam
    "gfs_max_fallback_runs": 2,      # jika run terbaru hilang, mundur maksimal 2 run (12 jam)
    # validitas window
    "max_missing_lookback": 0.10,
    "max_missing_horizon": 0.25,
    "chunk_systems": 2000,           # ukuran blok sistem saat memproses array besar
    "diag_sample_systems": 500,      # sampel sistem untuk diagnostik
}

# --------------------------------------------------------------------------- model (kajian_teoritis.tex)
MODEL = {
    "n_patches": 14,           # N
    "resample_points": 12,     # P_r
    "density_floor": 1.0,      # a  -> panjang patch dalam [L/N * a/(a+1), L/N * (a+1)/a] = [6, 24]
    "d_model": 64,             # D
    "d_ff": 128,               # F
    "n_heads": 4,              # H
    "n_enc_layers": 2,         # N_e
    "n_dec_layers": 1,         # N_d
    "d_boundary": 32,          # D_b
    "boundary_kernel": 5,      # k
    "boundary_heads": 2,
    "band_width": 12,          # w (cross-attention lokal |t - t'| <= w)
    "out_patch": 6,            # P_out -> M = T / P_out query horizon
    "dur_hidden": 16,
    "seasonal_period": 24,     # s_0
    "series_emb_dim": 16,      # E_s difaktorkan: E_s = E'_s W_e (rank 16)
    "dropout": 0.1,
    "revin_eps": 1e-2,
    "softplus_beta": 20.0,     # batasan domain: output non-negatif
    "quantiles": [0.025, 0.5, 0.975],
    # ablasi
    "adaptive": True,          # False -> partisi seragam (PatchTST) dengan fusi exogen yang sama
    "use_past_exog": True,
    "use_future_exog": True,
    "use_series_id": True,
    "use_known_mask": True,    # output = 0 saat malam (mask siang dari geometri matahari)
}

# --------------------------------------------------------------------------- training
TRAIN = {
    "batch_size": 512,
    "epochs": 40,
    "samples_per_epoch": 250_000, # window diambil acak tiap epoch dari ±10 juta window train
    "val_samples": 100_000,         # subset tetap window validasi (early stopping)
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "warmup_frac": 0.03,
    "grad_clip": 1.0,
    "patience": 6,
    "boundary_lr_mult": 1.0,        # pengali learning rate untuk boundary predictor (Stage 2), untuk eksperimen
    "lambda_tv": 1e-3,              # lambda_1 (total variation logit densitas)
    "lambda_prior": 1e-3,           # lambda_2 (KL ke uniform)
    "night_weight": 0.1,            # bobot horizon untuk jam malam (varpi = m + eps (1 - m))
    "id_dropout": 0.1,              # peluang identitas sistem diganti token "unknown" (untuk cold-start)
    "amp_dtype": "bfloat16",        # "bfloat16" | "float16" | "float32"
    "data_device": "auto",          # "auto" | "cuda" | "cpu" (lokasi array data saat training)
    "gpu_data_budget_gb": 5.0,     # RTX 3050 8 GB: data penuh ±3,9 GB fp16 + model <0,4 GB
    "seed": 42,
    "log_every": 100,
}

# --------------------------------------------------------------------------- interval 95% (CQR)
CALIBRATION = {
    "alpha": 0.05,                  # interval 95%
    "max_windows": 300_000,
}

# --------------------------------------------------------------------------- forecasting / evaluasi
FORECAST = {
    "batch_size": 2048,
    "save_forecast_systems": 200,   # forecast lengkap disimpan untuk sampel sistem per kelompok
    "n_example_windows": 6,
    "n_boundary_examples": 4,
}

VIZ = {
    "dpi": 150,
}

# --------------------------------------------------------------------------- benchmark bersama (paper)
# python main.py benchmark --model <m>: semua model dievaluasi pada subset window test yang sama
# (uji Diebold-Mariano, grafik perbandingan). None = semua window split tersebut.
BENCHMARK = {
    "seed": 2026,
    "n_test_seen": 500_000,
    "n_test_holdout": None,
    "dm_hac_lag": None,        # None = floor(4 (n/100)^(2/9)) (Newey-West)
}

# --------------------------------------------------------------------------- model pembanding (baseline)
# Arsitektur dan hiperparameter diambil dari kode/skrip resmi atau paper masing-masing (konfigurasi
# dataset yang paling mirip dengan data PV per jam). Yang disesuaikan hanya dimensi data:
# look-back L = 168, horizon T = 24, satu channel per sistem (channel-independent), jumlah variabel.
# Anggaran training sama dengan model usulan (TRAIN: batch_size, samples_per_epoch, epochs, patience,
# val_samples, seed); loss, optimizer, learning rate, dan jadwal lr mengikuti masing-masing paper.
# micro_batch (opsional): batch 512 dipecah menjadi micro-batch dengan akumulasi gradien (batch efektif
# tetap 512) agar aktivasi muat di VRAM 8 GB bersama data; eval_batch_size: batch inferensi.
BASELINE_TRAIN = {
    "amp_dtype": "bfloat16",     # sama dengan model usulan; "float32" untuk presisi penuh
    "third_party_dir": str(ROOT / "third_party"),   # kode resmi di-clone ke sini (python main.py baselines-setup)
    "bn_recal_windows": 100_000,  # python main.py bn-recal: window train untuk re-estimasi statistik BatchNorm
}

BASELINES = {
    # PatchTST (Nie et al., ICLR 2023), kode resmi yuqinie98/PatchTST, skrip Electricity (data per jam terbesar)
    "patchtst": {
        "inputs": "target", "output": "point", "loss": "mse",
        "optim": {"name": "adam", "lr": 1e-4, "lradj": "TST", "pct_start": 0.2, "grad_clip": None},
        "arch": {"e_layers": 3, "n_heads": 16, "d_model": 128, "d_ff": 256, "dropout": 0.2,
                 "fc_dropout": 0.2, "head_dropout": 0.0, "patch_len": 16, "stride": 8,
                 "padding_patch": "end", "revin": 1, "affine": 0, "subtract_last": 0,
                 "individual": 0, "decomposition": 0, "kernel_size": 25},
    },
    # TimeXer (Wang et al., NeurIPS 2024), kode resmi thuml/TimeXer, skrip EPF (L=168, T=24, per jam)
    "timexer": {
        "inputs": "target+past_exog", "output": "point", "loss": "mse",
        "optim": {"name": "adam", "lr": 1e-4, "lradj": "type1", "grad_clip": None},
        "arch": {"patch_len": 24, "d_model": 512, "d_ff": 512, "e_layers": 3, "n_heads": 8,
                 "factor": 1, "dropout": 0.1, "activation": "gelu", "use_norm": 1},
    },
    # TimeMosaic (Ding et al., AAAI), kode resmi BenchCouncil/TimeMosaic, skrip Solar.
    # patch_len_list [8,16,32] (L=96) tidak membagi L=168; dipakai [8,12,24] (tetap 3 granularitas,
    # ukuran minimum 8 sehingga jumlah token = head bawaan (L-16)/8+2 = 21).
    "timemosaic": {
        "inputs": "target", "output": "point", "loss": "mae",
        "optim": {"name": "adam", "lr": 1e-3, "lradj": "type1", "grad_clip": None},
        "arch": {"channel": "CD", "e_layers": 3, "d_model": 512, "d_ff": 2048, "n_heads": 8,
                 "factor": 3, "dropout": 0.1, "activation": "gelu", "patch_len_list": "[8,12,24]",
                 "num_latent_token": 4, "seg_len": 6, "lambda_budget": 1e-3},
        "micro_batch": 256, "eval_batch_size": 1024,    # batch 512 penuh: puncak 4,8 GB aktivasi
    },
    # EntroPE (Abeywickrama et al., NeurIPS 2026), kode resmi Sachithx/EntroPE, skrip solar H=96.
    # Tahap 1: model entropi GPT kecil dilatih ulang pada data target train (prosedur train_entropy_model.py).
    "entrope": {
        "inputs": "target", "output": "point", "loss": "mse",
        "optim": {"name": "adam", "lr": 1e-2, "lradj": "TST", "pct_start": 0.3, "grad_clip": None},
        "arch": {"d_model": 16, "global_d_model": 64, "e_layers": 2, "n_heads": 4, "d_ff": 256,
                 "dropout": 0.1, "fc_dropout": 0.1, "head_dropout": 0.1, "patching_threshold": 0.95,
                 "monotonicity": 0, "max_patch_length": 16, "vocab_size": 256, "cross_attn_k": 1,
                 "revin": 1, "affine": 1, "subtract_last": 0, "activation": "gelu"},
        "entropy_model": {"n_layer": 2, "n_head": 4, "n_embd": 16, "dropout": 0.1, "epochs": 50,
                          "patience": 5, "lr": 1e-3, "weight_decay": 0.05, "clip_grad": 1.0,
                          "min_lr_factor": 0.05, "batch_sequences": 1024,
                          "windows_per_epoch": 500_000, "val_windows": 50_000},
    },
    # Temporal Fusion Transformer (Lim et al., IJF 2021), sesuai paper (static, past observed,
    # known future, output kuantil); blok GRN/VSN/LSTM/attention dari Time-Series-Library.
    # Hiperparameter: tabel paper untuk Electricity (L=168, T=24).
    "tft": {
        "inputs": "all", "output": "quantile", "loss": "pinball",
        "optim": {"name": "adam", "lr": 1e-3, "lradj": "constant", "grad_clip": 0.01},
        "arch": {"d_model": 160, "n_heads": 4, "dropout": 0.1},
        "micro_batch": 128, "eval_batch_size": 256,     # 21 GRN x 168 jam x d 160: batch 512 penuh 7 GB
    },
    # Wavelet-Energy-Driven Dynamic Patching (Alsree et al., 2026) -- REIMPLEMENTASI dari paper
    # (kode resmi belum dirilis). Mode "Learned" (model utama paper), konfigurasi Electricity H=96.
    "wavelet": {
        "inputs": "target", "output": "point", "loss": "mse",
        "optim": {"name": "adam", "lr": 1e-4, "lradj": "type1", "grad_clip": None},
        "arch": {"d_model": 512, "d_ff": 2048, "e_layers": 4, "n_heads": 8, "dropout": 0.0,
                 "fc_dropout": 0.3, "head_dropout": 0.0, "wavelet": "db8", "levels": 3,
                 "base_window": 8, "mode": "learned"},
    },
    # LSTM / GRU encoder-decoder dengan exogenous (implementasi sendiri, pipelines/baselines/adapters/rnn.py).
    # Input sama dengan model usulan: statis + ID -> state awal; encoder: target + past exogenous + waktu;
    # decoder (non-autoregresif): GFS + waktu. Output kuantil + pinball loss seperti model usulan.
    # Hiperparameter: konfigurasi umum seq2seq RNN untuk forecasting PV (2 layer, hidden 128, dropout 0,1),
    # Adam 1e-3 dengan gradient clipping 1,0 (praktik standar RNN).
    "lstm": {
        "inputs": "all", "output": "quantile", "loss": "pinball",
        "code_note": "implementasi sendiri (tidak ada kode resmi; arsitektur seq2seq standar)",
        "optim": {"name": "adam", "lr": 1e-3, "lradj": "constant", "grad_clip": 1.0},
        "arch": {"hidden_size": 128, "num_layers": 2, "dropout": 0.1, "series_emb_dim": 16},
    },
    "gru": {
        "inputs": "all", "output": "quantile", "loss": "pinball",
        "code_note": "implementasi sendiri (tidak ada kode resmi; arsitektur seq2seq standar)",
        "optim": {"name": "adam", "lr": 1e-3, "lradj": "constant", "grad_clip": 1.0},
        "arch": {"hidden_size": 128, "num_layers": 2, "dropout": 0.1, "series_emb_dim": 16},
    },
}

SECTIONS = ("DATA", "WINDOW", "PREPROCESS", "MODEL", "TRAIN", "CALIBRATION", "FORECAST", "VIZ", "BENCHMARK",
            "BASELINE_TRAIN", "BASELINES")


def snapshot() -> dict:
    """Salinan konfigurasi untuk disimpan bersama output."""
    out = {"RUN_NAME": RUN_NAME, "RAW_DIR": str(RAW_DIR), "OUTPUT_DIR": str(OUTPUT_DIR),
           "MODELS_DIR": str(MODELS_DIR)}
    for s in SECTIONS:
        out[s] = dict(globals()[s])
    return out
