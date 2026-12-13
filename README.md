# Learnable Adaptive PatchTST untuk Forecasting PV Global dengan Variabel Exogen

Implementasi PyTorch dari arsitektur **Exogenous-Aware Learnable-Boundary Adaptive PatchTST**
(lihat [kajian-arsitektur/kajian_teoritis.tex](kajian-arsitektur/kajian_teoritis.tex)). Arsitektur ini
dilatih sebagai **satu model global** untuk ±19 ribu sistem PV atap di Britania Raya (dataset UK PV),
dengan dua kelompok variabel exogen:

- **past exogenous**: cuaca hasil analisis ECMWF IFS (Open-Meteo);
- **future-known**: ramalan cuaca asli NOAA GFS yang terbit sebelum waktu prediksi, ditambah fitur waktu
  yang dihitung dari geometri matahari.

Tugas forecasting:
- **Kapan dan seberapa jauh:** setiap hari pukul 00:00 UTC, model memprediksi daya PV per jam untuk 24 jam
  ke depan (T = 24).
- **Input riwayat:** look-back 7 hari (L = 168 jam).
- **Interval:** model juga memberi **interval prediksi 95%** (conformalized quantile regression, CQR).

Daftar isi:
1. [Struktur direktori](#1-struktur-direktori)
2. [Instalasi](#2-instalasi)
3. [Data masukan](#3-data-masukan)
4. [Cara menjalankan](#4-cara-menjalankan)
5. [Pipeline preprocessing](#5-pipeline-preprocessing)
6. [Pipeline model (arsitektur)](#6-pipeline-model-arsitektur)
7. [Skema training](#7-skema-training)
8. [Skema testing](#8-skema-testing)
9. [Interval prediksi 95% (CQR)](#9-interval-prediksi-95-cqr)
10. [Pipeline forecasting dan visualisasi](#10-pipeline-forecasting-dan-visualisasi)
11. [Log dan lokasi output](#11-log-dan-lokasi-output)
12. [Konfigurasi](#12-konfigurasi)
13. [Eksperimen dan ablasi](#13-eksperimen-dan-ablasi)
14. [Model pembanding (baseline)](#14-model-pembanding-baseline)
15. [Hasil uji pada sampel kecil](#15-hasil-uji-pada-sampel-kecil)
16. [Keterbatasan dan catatan](#16-keterbatasan-dan-catatan)
17. [Troubleshooting](#17-troubleshooting)

---

## 1. Struktur direktori

```
fp-adl/
├── config.py                  konfigurasi terpusat semua pipeline
├── main.py                    entry point: python main.py <perintah>
├── requirements.txt           satu-satunya daftar dependensi (get-datasets + pipeline model)
├── README.md                  dokumen ini
│
├── get-datasets/              pengunduh data mentah UK PV + exogen (punya README sendiri)
├── datasets/uk_pv/            data mentah hasil get-datasets (input pipeline ini)
├── kajian-arsitektur/         kajian teoretis (.tex) dan gambar arsitektur (.svg/.pdf)
│
├── pipelines/
│   ├── common/                utilitas bersama
│   │   ├── paths.py             semua lokasi file output
│   │   ├── timegrid.py          grid waktu per jam dan aturan split
│   │   ├── solar.py             posisi matahari (NOAA) dan clear-sky (Haurwitz)
│   │   ├── logging_utils.py     log ke konsol + file
│   │   └── utils.py             seed, perangkat, simpan/muat, override --set
│   ├── preprocessing/         PIPELINE PREPROCESSING: data mentah -> array siap model
│   │   ├── run.py               orkestrasi langkah 1-7
│   │   ├── s1_systems.py        seleksi sistem, holdout spasial, atribut statis
│   │   ├── s2_calendar.py       fitur kalender, posisi matahari, mask siang
│   │   ├── s3_target.py         target: 30 menit -> per jam, QC, bad_data, outage, pengisian celah
│   │   ├── s4_past.py           past exogenous ECMWF IFS
│   │   ├── s5_future.py         future-known GFS: de-averaging, konversi, pemilihan run
│   │   ├── s6_windows.py        validitas window, split, statistik normalisasi
│   │   └── s7_diagnostics.py    cek keselarasan waktu, cek GFS, ketersediaan data
│   ├── model/                 PIPELINE MODEL: arsitektur (Stage 1-6)
│   │   ├── layers.py            RevIN, multi-head attention, FFN, layer encoder/decoder
│   │   ├── boundary.py          Stage 2: boundary predictor (CNN + banded cross-attention)
│   │   ├── partition.py         Stage 3-4: batas monoton + area-preserving resampling
│   │   ├── fusion.py            Stage 4: fusi exogen per patch + encoding waktu
│   │   ├── adaptive_patchtst.py model lengkap (Stage 1-6) + head kuantil
│   │   ├── losses.py            pinball, total variation, KL ke uniform
│   │   └── selftest.py          uji properti matematis (proposisi di kajian_teoritis.tex)
│   ├── training/              PIPELINE TRAINING
│   │   ├── data.py              pemuat array ke GPU + pembentukan batch window
│   │   ├── trainer.py           loop training, early stopping, checkpoint
│   │   ├── calibration.py       kalibrasi interval 95% (CQR)
│   │   └── run.py               orkestrasi: fit -> kalibrasi -> model card
│   ├── baselines/             MODEL PEMBANDING (dijalankan satu per satu, lihat §14)
│   │   ├── third_party.py       clone kode resmi pada commit terkunci + import apa adanya
│   │   ├── adapters/            batch WindowData -> input kode resmi tiap paper
│   │   │   ├── patchtst.py, timexer.py, timemosaic.py, entrope.py   kode resmi
│   │   │   ├── tft.py           TFT sesuai paper dari blok resmi Time-Series-Library
│   │   │   └── wavelet.py       Wavelet-Energy-Driven: implementasi ulang dari paper
│   │   ├── common.py            wrapper output, loss, jadwal lr resmi
│   │   ├── registry.py          membangun model (baru / dari checkpoint)
│   │   ├── trainer.py           loop training (anggaran sama dengan model usulan)
│   │   └── run.py               orkestrasi: fit -> kalibrasi -> model card
│   ├── forecasting/           PIPELINE FORECASTING: prediksi periode test + metrik
│   │   ├── predict.py           inferensi per batch + baseline persistence
│   │   ├── metrics.py           MAE, RMSE, MBE, skill, PICP, MPIW, Winkler
│   │   ├── compare.py           tabel perbandingan semua run (Tabel A / B)
│   │   └── run.py               evaluasi test + forecast satu sistem/tanggal
│   └── visualization/         PIPELINE VISUALISASI
│       ├── style.py             gaya grafik
│       ├── plots.py             fungsi grafik
│       └── run.py               membuat semua grafik dari output pipeline lain
│
├── third_party/               (dibuat oleh baselines-setup) kode resmi model pembanding, tidak diubah
├── outputs/                   (dibuat otomatis) semua output dan log, dipisah per pipeline
│   ├── preprocessing/{data, reports, logs}
│   ├── training/<run>/
│   ├── forecasting/<run>/
│   ├── visualization/<run>/
│   └── comparison/              tabel perbandingan model (python main.py compare)
└── models/<run>/              (dibuat otomatis) model hasil training
    ├── best.pt                  bobot dengan val loss terbaik (dipakai untuk forecast)
    ├── last.pt                  checkpoint terakhir (untuk --resume)
    ├── conformal.json           hasil kalibrasi interval 95%
    └── model_card.json          ringkasan model, parameter, input, hasil validasi
```

`<run>` adalah nama run: `adaptive_patchtst` (default), nama model pembanding (`patchtst`, `tft`, ...)
bila memakai `--model`, atau nama lain lewat `--run-name`. Satu kali preprocessing dipakai bersama oleh
semua run, termasuk varian ablasi dan model pembanding.

## 2. Instalasi

Prasyarat: Python 3.11+ dan GPU NVIDIA dengan driver yang mendukung CUDA 13.0. Kode sudah diuji pada
RTX 3050 8 GB, torch 2.14.1+cu130.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`requirements.txt` sudah memuat `--extra-index-url` PyTorch CUDA 13.0, jadi `torch` versi GPU ikut
terpasang.

**Catatan Windows Device Guard.** Laptop ini memakai Application Control, yang memblokir file `.exe`
atau `.dll` yang tidak ditandatangani:
- Selalu panggil alat lewat `python.exe -m ...`, jangan lewat `.venv\Scripts\<alat>.exe`.
- Beberapa versi paket sengaja dikunci (pandas < 3, numcodecs, zarr, omfiles, google-crc32c) karena versi
  yang lebih baru diblokir. Jangan naikkan versinya tanpa uji.

## 3. Data masukan

Data mentah diunduh oleh [get-datasets/](get-datasets/README.md) ke `datasets/uk_pv/` (±2,6 GB). Isinya:

| Komponen | Sumber | Resolusi | Variabel yang dipakai model |
|---|---|---|---|
| Target | UK PV (Open Climate Fix / Sheffield Solar), CC BY 4.0 | 30 menit, per sistem | `generation_Wh` → capacity factor per jam |
| Metadata sistem | UK PV `metadata.csv` | statis | lat, lon (±1 km), kWp, tilt, orientasi |
| Past exogenous | ECMWF IFS 9 km (Open-Meteo Open Data, AWS) | per jam, per titik grid | radiasi gelombang pendek, radiasi langsung, awan total, awan rendah, suhu 2 m, titik embun 2 m, hujan, kecepatan angin 10 m (dari u, v) |
| Future-known | NOAA GFS 0,25° (dynamical.org) | 4 run/hari, lead 0-48 jam, per sel grid | radiasi (DSWRF), awan total, suhu 2 m, RH 2 m, kecepatan angin 10 m, hujan |
| Fitur waktu (dihitung) | geometri matahari dari koordinat + waktu | per jam | sin/cos jam, sin/cos hari dalam tahun, sin elevasi matahari, GHI clear-sky |

Periode: **2021-05-01 s.d. 2025-04-30**, ditentukan oleh awal arsip GFS dynamical.org dan akhir UK PV.

Dua hal pada data sumber yang perlu diketahui:
- **Desember 2022 hampir kosong di sumber UK PV.** File bulan itu hanya berisi ±1,85 juta baris, padahal
  bulan lain ±30 juta, dan hanya ±1.300 sistem yang melapor. Window yang jatuh di bulan ini kebanyakan
  tidak valid dan otomatis terbuang. Penurunannya terlihat di `01_data_overview.png`.
- **April 2025 hanya sebagian**, karena data UK PV berakhir di bulan itu.

## 4. Cara menjalankan

Semua perintah dijalankan dari root project. Interpreter yang dipakai adalah `.venv\Scripts\python.exe`;
contoh di bawah menulisnya sebagai `python`.

### Jalankan semuanya

```powershell
python main.py all          # preprocess -> train (+ kalibrasi CQR) -> evaluate -> visualize
python main.py status       # cek output mana yang sudah ada
```

### Per langkah

| Perintah | Fungsi | Output utama |
|---|---|---|
| `python main.py selftest` | uji 18 properti matematis arsitektur (±10 detik) | hasil di konsol |
| `python main.py preprocess` | data mentah → array siap model | `outputs/preprocessing/` |
| `python main.py train` | training + kalibrasi interval 95% | `models/<run>/`, `outputs/training/<run>/` |
| `python main.py evaluate` | forecast seluruh periode test + metrik | `outputs/forecasting/<run>/` |
| `python main.py visualize` | 10 grafik | `outputs/visualization/<run>/` |
| `python main.py forecast --ss-id 2634 --date 2024-08-15` | satu forecast 24 jam + interval + grafik | `outputs/forecasting/<run>/single/` |
| `python main.py baselines-setup` | clone kode resmi model pembanding (sekali) | `third_party/` |
| `python main.py train --model tft` | latih satu model pembanding ([§14](#14-model-pembanding-baseline)) | `models/tft/`, `outputs/training/tft/` |
| `python main.py compare` | tabel perbandingan semua run yang sudah dievaluasi | `outputs/comparison/` |
| `python main.py bn-recal --model timemosaic` | run tambahan `timemosaic_bnrecal`: statistik BatchNorm diestimasi ulang, bobot tetap ([§14](#timemosaic-dua-baris-resmi-dan-bn-re-estimasi)) | `models/timemosaic_bnrecal/`, `outputs/training/timemosaic_bnrecal/` |

### Opsi umum

| Opsi | Fungsi |
|---|---|
| `--model NAMA` | `adaptive` (model usulan, default) atau model pembanding: `patchtst`, `timexer`, `timemosaic`, `entrope`, `tft`, `wavelet`; run default = nama model |
| `--run-name NAMA` | memberi nama run (folder terpisah di `models/` dan `outputs/*/`) |
| `--set SECTION.key=value` | menimpa nilai `config.py` tanpa mengedit file; boleh diulang |
| `--resume` | melanjutkan training dari `models/<run>/last.pt` |
| `--overwrite` | preprocessing: hitung ulang walau output sudah ada |
| `--only langkah ...` | preprocessing: hanya langkah tertentu, misalnya `--only windows diagnostics --overwrite` |

Preprocessing melewati langkah yang output-nya sudah ada. Jika satu langkah dihitung ulang, semua langkah
sesudahnya ikut dihitung ulang.

### Uji cepat sebelum run penuh (±5 menit)

Contoh ini memakai 300 sistem dan menyimpan semua output di folder terpisah, sehingga `outputs/` dan
`models/` utama tetap bersih:

```powershell
$env:FPADL_OUTPUT_DIR = "C:\temp\fpadl_test\outputs"
$env:FPADL_MODELS_DIR = "C:\temp\fpadl_test\models"
python main.py preprocess --set PREPROCESS.max_systems=300
python main.py train --run-name uji --set TRAIN.epochs=3 --set TRAIN.samples_per_epoch=100000
python main.py evaluate --run-name uji
python main.py visualize --run-name uji
Remove-Item Env:FPADL_OUTPUT_DIR, Env:FPADL_MODELS_DIR
```

### Perkiraan waktu dan ukuran (run penuh, ±19 ribu sistem, RTX 3050)

Angka ini diekstrapolasi dari uji 290 dan 3.000 sistem. Contohnya, preprocessing 3.000 sistem selesai
dalam 1,5 menit, dan training berjalan ±10.800 window/detik dengan data di GPU.

| Langkah | Perkiraan waktu | Ukuran output |
|---|---|---|
| preprocess | ±5–15 menit | ±9 GB di `outputs/preprocessing/data/` |
| train | ±100 detik per epoch (1 juta window); maksimum 40 epoch ≈ 70 menit, biasanya lebih cepat karena early stopping | `best.pt` ±2 MB, `last.pt` ±6 MB |
| evaluate | ±2–4 menit (±3 juta window test, ±27 ribu window/detik) | ±40 MB |
| visualize | < 1 menit | ±2 MB |

RAM 16 GB sudah cukup karena preprocessing memakai memory-map; GPU 8 GB juga cukup (data ±3,9 GB +
model < 0,4 GB).

## 5. Pipeline preprocessing

Kode: [pipelines/preprocessing/](pipelines/preprocessing/). Output: `outputs/preprocessing/data/`
(array `.npy` dan `.parquet` siap model), `reports/` (QC dan diagnostik), dan `logs/`.

**Grid waktu.** Semua data diletakkan pada grid per jam berkonvensi *hour-ending*:
- Indeks `k` = interval `(base + k jam, base + k+1 jam]`, dengan `base` = 2021-05-01 00:00 UTC.
- Totalnya K = 35.064 jam.
- Untuk origin hari `d`, indeks jam terakhir look-back adalah `t0 = 24d − 1`. Look-back = `t0−167 … t0`,
  horizon = `t0+1 … t0+24`, yaitu jam 01:00-24:00 UTC hari `d`.

### Langkah 1 — `systems`: seleksi sistem dan holdout spasial
- Sistem dipakai jika:
  - **cakupan data ≥ 70%** dari semua setengah-jam selama periode;
  - **0,5 ≤ kWp ≤ 20**;
  - koordinatnya valid.

  Hasilnya ±19,2 ribu sistem.
- **Holdout spasial (uji cold-start):**
  - Peta dibagi menjadi blok 0,5° × 0,5°.
  - Blok diambil acak (seed 42) sampai ±15% sistem masuk ke kelompok `holdout`.
  - Satu blok selalu utuh masuk ke train atau holdout, sehingga tetangga dekat sistem holdout tidak ada di
    data train.
- **Identitas sistem:** setiap sistem train mendapat `series_id` 1…S. Sistem holdout mendapat 0
  ("unknown"), karena model tidak boleh punya embedding khusus untuk mereka.
- **Pemetaan ke grid exogen:** setiap sistem dipetakan ke titik grid ECMWF (`past_point_id`) dan ke sel
  GFS (`cell_idx`) dari `datasets/uk_pv/metadata/systems.parquet`.
- **Atribut statis (A = 7):** log kWp, tilt, sin/cos orientasi, lat, lon, elevasi titik grid.
- **Output:** `systems.parquet`, `points.parquet`, `cells.parquet`, `static.npy`.

### Langkah 2 — `calendar`: kalender, matahari, mask siang
- **Kalender** `[K, 4]`: sin/cos jam dan sin/cos hari dalam tahun.
- **Posisi matahari** (algoritma NOAA), dihitung per titik grid ECMWF. Untuk setiap interval, nilainya
  dirata-rata (Simpson) dari titik awal, tengah, dan akhir interval. Hasilnya `solar.npy` `[P, K, 2]`:
  - sin elevasi;
  - GHI clear-sky Haurwitz dibagi 1000.
- **Mask siang** `m` (`daylight.npy`): bernilai 1 jika elevasi maksimum dalam interval > −3°. Saat mask = 0
  (malam), output model dipaksa 0. Metrik juga hanya dihitung saat siang.

### Langkah 3 — `target`: capacity factor per jam + kontrol kualitas
1. **Agregasi.** Dua nilai setengah-jam dijumlahkan menjadi energi per jam. Konvensi waktu UK PV:
   `datetime_GMT` adalah akhir interval 30 menit. Sebuah jam hanya terisi jika kedua setengah-jamnya ada.
2. **Capacity factor:** `cf = Wh / (kWp × 1000)`, yaitu daya rata-rata per kWp. Satu model global bisa
   dipakai lintas sistem karena skalanya sudah sama.
3. **QC per jam:**
   - −0,02 ≤ cf < 0 → 0; cf < −0,02 → NaN.
   - cf > 1,2 → NaN.
   - cf > 0,05 saat malam → NaN.
4. **`bad_data.csv`** dari UK PV: periode sistem yang ditandai buruk diubah menjadi NaN.
5. **Outage harian:** pada hari dengan potensi clear-sky ≥ 1 kWh/kWp, jika energi harian < 1% dari potensi,
   seluruh hari → NaN. Ini menangkap inverter mati yang tercatat sebagai 0.
6. **Dua versi target** disimpan:
   - `target_cf.npy`: target asli, NaN tetap NaN. Dipakai untuk **loss dan metrik**.
   - `target_cf_filled.npy`: celah diisi, hanya untuk **input look-back**. Urutan pengisian:
     - interpolasi linear untuk celah ≤ 2 jam;
     - jika celahnya lebih panjang, nilai jam yang sama 1-3 hari sebelumnya;
     - jika masih kosong, 0.

     Posisi yang diisi dicatat di `target_missing.npy`.
7. **Laporan QC:** `reports/qc_target.json`.

### Langkah 4 — `past`: past exogenous (ECMWF IFS)
- Data per titik grid disusun menjadi `past.npy` `[P, K, 8]` dalam satuan asli.
- Kecepatan angin dihitung dari u dan v.
- NaN yang tersisa sangat sedikit (±0,003%) dan diisi dengan interpolasi.

### Langkah 5 — `future`: future-known (NOAA GFS)
1. **De-averaging.** Pada GFS, DSWRF dan awan adalah *rata-rata sejak reset 6 jam terakhir*. Nilai per jam
   dihitung dengan `x(h) = (h − h0)·avg(h) − (h − 1 − h0)·avg(h − 1)`, dengan `h0` = jam reset.
2. **Konversi satuan:**
   - hujan kg m⁻² s⁻¹ × 3600 → mm/jam;
   - kecepatan angin dari u dan v;
   - radiasi dan awan di-clip ke nilai non-negatif dan 0-100%.
3. **Pemilihan run (anti-kebocoran):**
   - Untuk origin `t0` (00:00 UTC hari `d`), dipakai run terbaru dengan `init_time ≤ t0 − 5 jam`, yaitu
     **run 18Z hari sebelumnya**, lead 7-30 jam. Jeda 5 jam meniru waktu tunggu sampai ramalan GFS
     benar-benar tersedia.
   - Jika run itu hilang, mundur maksimal 2 run (12Z, lalu 06Z). Jika semuanya hilang, window dibuang.
4. **Output:**
   - `future.npy` `[sel, hari, 24, 6]`: nilai ramalan untuk 24 jam horizon;
   - `future_rank.npy`: run ke berapa yang dipakai, −1 = tidak ada.

### Langkah 6 — `windows`: validitas window, split, normalisasi
- **Window `(sistem, hari)` valid jika:**
  - data hilang di look-back ≤ 10%;
  - data hilang di horizon ≤ 25%;
  - ramalan GFS tersedia.
- **Split:** setiap window dimasukkan ke salah satu split, lihat [§8](#8-skema-testing).
- **Statistik normalisasi (`stats.json`):**
  - Mean dan std **hanya dari periode train dan sistem train**.
  - Hujan diberi `log1p` lebih dulu.
  - Variabel GFS yang besarannya sama dengan variabel past (radiasi, awan, suhu, angin, hujan) memakai
    konstanta yang sama, sehingga nilai masa lalu dan ramalan berada pada skala yang sama (Stage 1 di tex).
- **Target** tidak distandarkan global; ia dinormalisasi per window oleh RevIN di dalam model.

### Langkah 7 — `diagnostics`: pemeriksaan otomatis
- **Keselarasan waktu:** korelasi target dengan radiasi ECMWF pada lag −2…+2 jam. Lag terbaik harus 0;
  jika tidak, berarti konvensi waktunya salah.
- **De-averaging GFS:** korelasi radiasi GFS dengan radiasi ECMWF, sebelum dan sesudah de-averaging.
  Nilainya harus naik.
- **Ketersediaan target per bulan:** `target_availability_by_month.csv`.
- **Ringkasan:** `reports/summary.json`.

## 6. Pipeline model (arsitektur)

Kode: [pipelines/model/](pipelines/model/). Notasi dan proposisi mengikuti
[kajian_teoritis.tex](kajian-arsitektur/kajian_teoritis.tex).

| Stage | Isi | File | Rujukan tex |
|---|---|---|---|
| 1. Input & normalisasi | RevIN untuk target look-back (ε = 0,01); exogen sudah distandarkan global saat preprocessing | `layers.py` (`RevIN`) | eq:revin, eq:zscore |
| 2. Boundary predictor | CNN 1-D (kernel 5, dilasi 1 dan 2) untuk target dan exogen terpisah; cross-attention berjendela pita \|t − t′\| ≤ 12 dari target ke exogen, dengan gate; density head diinisialisasi nol | `boundary.py` | eq:band |
| 3. Batas monoton | densitas `d = a + softplus(u)`, batas = kuantil kumulatif densitas (bentuk tertutup via `searchsorted`); panjang patch dijamin dalam [L/N·a/(a+1), L/N·(a+1)/a] = [6, 24] jam untuk a = 1 | `partition.py` (`boundaries`) | eq:density–eq:jacbound, Prop. mono, bounds, nest, jac |
| 4. Resampling & fusi exogen | area-preserving resampling setiap patch ke P_r = 12 titik; embedding target + variable selection softmax atas 8 past exogenous + gated fusion; encoding durasi patch, posisi sinusoidal, dan fase musiman (s0 = 24) | `partition.py` (`area_resample`), `fusion.py` | eq:resample, eq:fusion, Prop. resample, fusion |
| 5. Encoder | 2 layer Transformer pre-LN (D = 64, H = 4, F = 128) atas N = 14 token patch + token seri (embedding ID rank 16 + atribut statis) | `layers.py`, `adaptive_patchtst.py` | §Stage 5 |
| 6. Horizon decoder | M = T/P_out = 4 query horizon dari future-known GFS + fitur waktu masa depan; 1 layer decoder (self-attention + cross-attention ke memori encoder); head linear → 6 jam × 3 kuantil; RevIN inverse; softplus (β = 20); dikali mask siang | `adaptive_patchtst.py` | eq:output, Prop. perm |

**Head kuantil** (perluasan dari `eq:output`). Di tex, output-nya satu titik dengan loss Huber. Implementasi
ini menghasilkan tiga kuantil (2,5%, 50%, 97,5%) untuk interval 95%:
- Median diprediksi langsung.
- Kuantil bawah = median − Σ softplus(offset), kuantil atas = median + Σ softplus(offset). Dengan begitu
  kuantil tidak pernah saling silang.
- Setelah RevIN inverse dan batasan non-negatif, ketiganya diurutkan ulang.

**Jumlah parameter:**
- **Backbone:** 169.621 parameter (tanpa tabel embedding ID; tidak bergantung pada jumlah sistem).
- **Tabel embedding ID:** (S + 1) × 16. Untuk ±16 ribu sistem train, tambahannya ±0,26 juta.
- **Rasio data per parameter:** data train berisi ±16 ribu sistem × ±23 ribu jam ≈ 3 × 10⁸ jam
  berlabel, jadi rasionya jauh di atas 100 jam per parameter.
- **Angka pastinya** tercatat di `models/<run>/model_card.json`.

**Selftest** (`python main.py selftest`) menguji 18 properti secara numerik:
- Prop. nest: u konstan menghasilkan partisi PatchTST.
- Prop. mono dan Prop. bounds.
- Batas KL.
- Jacobian autograd sama dengan bentuk tertutup, invarian skala, dan |∂e/∂u| ≤ 1/(4a).
- Resampling eksak pada partisi seragam, konservasi massa, dan nilai di antara min/max input.
- Decoder invarian terhadap urutan slot.
- Model lengkap:
  - kuantil terurut dan non-negatif;
  - output 0 saat malam;
  - inisialisasi sama dengan PatchTST;
  - gradien terhingga;
  - gradien loss forecast mencapai boundary head.
- Ablasi `adaptive=False` berjalan.

## 7. Skema training

Kode: [pipelines/training/](pipelines/training/).

1. **Data di GPU.**
   - Semua array (target terisi, past, future, matahari, mask, statis) distandarkan lalu disimpan sebagai
     float16 **di memori GPU**. Totalnya ±3,9 GB untuk run penuh, dengan batas `TRAIN.gpu_data_budget_gb`
     = 5.
   - Batch dibentuk langsung di GPU dengan indeks `(sistem, hari)`, tanpa DataLoader CPU.
   - Jika array tidak muat, otomatis disimpan di RAM dan batch dipindah ke GPU per langkah. Cara ini lebih
     lambat.
2. **Sampel per epoch.**
   - Split train berisi ±10 juta window (sistem × hari).
   - Setiap epoch mengambil **1.000.000 window acak** (`TRAIN.samples_per_epoch`), sehingga waktu per epoch
     tetap meski jumlah sistem besar.
   - Batch berukuran 512.
3. **Input per window:**
   - target look-back terisi (168);
   - past exogenous (168 × 8);
   - future-known GFS (24 × 6);
   - fitur waktu masa lalu dan masa depan (168 × 6 dan 24 × 6);
   - mask siang (24);
   - ID sistem;
   - atribut statis (7).
4. **Loss:** `ℒ = ℒ_pinball + λ₁·TV(u) + λ₂·KL(p̄ ‖ Uniform)`.
   - `ℒ_pinball`: rata-rata pinball loss untuk kuantil 0,025/0,5/0,975, hanya pada jam yang targetnya
     teramati.
   - Bobot horizon ϖ = m + 0,1·(1 − m): jam malam diberi bobot 0,1.
   - TV menghaluskan logit densitas batas; KL mencegah densitas runtuh ke satu titik. λ₁ = λ₂ = 10⁻³.
5. **Optimizer:** AdamW, lr 10⁻³, weight decay 10⁻².
   - Tanpa weight decay untuk bias, LayerNorm, embedding, posisi query, dan boundary head. Boundary head
     sudah diregularisasi oleh TV dan KL; weight decay malah akan menarik batas ke seragam.
   - Jadwal: warmup linear 3%, lalu cosine turun ke 5% lr.
   - Gradient clipping 1,0.
6. **Presisi campuran:** bf16 autocast. Bagian sensitif (Stage 3-4 dan output) dihitung dalam fp32.
7. **ID dropout 10%.** Selama training, 10% ID sistem diganti token "unknown" (0). Akibatnya model belajar
   memprediksi tanpa identitas, dan kemampuan ini dipakai untuk sistem holdout (cold-start).
8. **Validasi dan early stopping:**
   - Setiap epoch dihitung pinball loss pada 100.000 window tetap dari split `val`.
   - Model terbaik disimpan ke `models/<run>/best.pt`.
   - Training berhenti jika 6 epoch berturut-turut tidak membaik, atau setelah maksimum 40 epoch.
   - `last.pt` disimpan setiap epoch, sehingga training bisa dilanjutkan dengan `--resume`.
9. **Kalibrasi interval.** Setelah training, `best.pt` dimuat lalu dikalibrasi dengan CQR pada split
   `calib` ([§9](#9-interval-prediksi-95-cqr)). Hasilnya disimpan ke `models/<run>/conformal.json`.
10. **Catatan run:**
    - `outputs/training/<run>/history.csv`, per epoch:
      - loss train dan komponennya;
      - val loss, val MAE siang (cf dan kW);
      - lr;
      - std panjang patch, sebagai indikator apakah batas benar-benar beradaptasi.
    - `summary.json`, `config_snapshot.json`.
    - Log di `logs/`.

## 8. Skema testing

### Pembagian data: waktu × lokasi

Window `(sistem, hari)` masuk ke sebuah split hanya jika **seluruh** rentangnya, yaitu look-back 7 hari
ditambah horizon 24 jam, berada di dalam periode split itu (*full-window containment*). Akibatnya:
- Tidak ada window yang melintasi batas split.
- Ada jeda alami 7 hari antara target terakhir satu split dan target pertama split berikutnya.

| | Periode train<br>2021-05-01 – 2023-12-31 | Periode validasi<br>2024-01-01 – 2024-06-30 | Periode test<br>2024-07-01 – 2025-04-30 |
|---|---|---|---|
| **Sistem train (±85%)** | `train` | `val` (hari ganjil) → early stopping<br>`calib` (hari genap) → kalibrasi CQR | **`test_seen`** |
| **Sistem holdout (±15%, blok spasial)** | tidak dipakai | tidak dipakai | **`test_holdout`** (cold-start) |

- **`test_seen`** mengukur kemampuan memprediksi sistem yang sudah dikenal model, pada periode yang belum
  pernah dilihat. Ini mirip skenario operasional.
- **`test_holdout`** mengukur kemampuan memprediksi **lokasi baru** yang tidak pernah dilatih, tanpa
  embedding ID. Skenario ini relevan untuk menerapkan model ke titik PLTS baru.
- **Periode test berlangsung 10 bulan** (musim panas sampai musim semi), jadi semua musim tercakup.
- **`val` dan `calib`** diambil dari periode yang sama, tetapi harinya berselang-seling. Dengan begitu,
  data untuk early stopping tidak dipakai lagi untuk kalibrasi, dan keduanya tetap mencakup musim yang sama.
- **Statistik normalisasi** hanya dihitung dari `train`, jadi tidak ada informasi dari periode
  validasi/test yang bocor.

### Metrik

Semua metrik dihitung pada **jam siang yang targetnya teramati**. Jam malam selalu bernilai 0 dan akan
membuat error terlihat kecil secara semu.

| Metrik | Definisi | Satuan |
|---|---|---|
| MAE, RMSE | error median (q50) terhadap aktual | cf (per kWp) dan kW (cf × kWp) |
| MBE | rata-rata (forecast − aktual); positif = overforecast | cf |
| Skill MAE/RMSE | 1 − error model / error persistence | − (lebih besar lebih baik; > 0 berarti mengalahkan baseline) |
| PICP | fraksi aktual yang jatuh di dalam interval 95% | target ≈ 0,95 |
| MPIW | lebar rata-rata interval | cf |
| Winkler (interval score) | lebar + (2/α)·jarak aktual ke interval jika aktual di luar interval; menggabungkan lebar dan cakupan | cf (lebih kecil lebih baik) |

**Baseline persistence 24 jam:** forecast hari `d` = nilai aktual pada jam yang sama di hari `d − 1`, yaitu
24 jam terakhir look-back.

Metrik dilaporkan:
- per kelompok (`test_seen`, `test_holdout`) di `metrics_summary.json`;
- per langkah horizon 1-24 di `metrics_by_horizon.csv`;
- per bulan di `metrics_by_month.csv`.

## 9. Interval prediksi 95% (CQR)

Metodenya *conformalized quantile regression* (Romano dkk., 2019), dikalibrasi per langkah horizon:

1. Model menghasilkan kuantil `q̂_lo = q2.5` dan `q̂_hi = q97.5`.
2. Pada split `calib` (hari genap periode validasi, maksimum 300 ribu window), hitung skor
   `E = max(q̂_lo − y, y − q̂_hi)` untuk setiap jam siang yang teramati.
3. Untuk setiap langkah horizon `h`, ambil `Q̂_h` = kuantil ke-⌈(n+1)(1−α)⌉/n dari skor, dengan α = 0,05.
4. Interval akhir saat siang = `[max(0, q̂_lo − Q̂_h), q̂_hi + Q̂_h]`; saat malam = `[0, 0]`.
   - Jika kuantil mentah terlalu sempit (Q̂ > 0), interval diperlebar.
   - Jika terlalu lebar (Q̂ < 0), interval dipersempit.

Hasilnya:
- **Lebar adaptif:** sempit saat cerah, lebar saat berawan.
- **Cakupan rata-rata ≈ 95%,** dengan asumsi data kalibrasi dan data test bisa dipertukarkan
  (*exchangeable*); lihat [§16](#16-keterbatasan-dan-catatan).

## 10. Pipeline forecasting dan visualisasi

### `python main.py evaluate` → `outputs/forecasting/<run>/`

| File | Isi |
|---|---|
| `metrics_summary.json` | semua metrik untuk `test_seen` dan `test_holdout` + info kalibrasi |
| `metrics_by_horizon.csv`, `metrics_by_month.csv` | metrik per jam horizon / per bulan |
| `forecasts_sample_<split>.parquet` | forecast lengkap (median, lo95, hi95, aktual, persistence) untuk 200 sistem sampel per kelompok |
| `examples_<split>.npz` | contoh window cerah, campuran, berawan (untuk grafik) |
| `interpretability.json` | bobot rata-rata variable selection (kepentingan past exogenous), densitas resolusi rata-rata per jam look-back, distribusi panjang patch |

### `python main.py forecast --ss-id <ID> --date <YYYY-MM-DD>` → `outputs/forecasting/<run>/single/`

Satu forecast untuk satu sistem dan satu tanggal origin:
- tabel CSV: waktu, forecast kW, batas bawah dan atas 95%, aktual, persistence;
- grafik PNG.

`ss_id` harus sistem yang lolos seleksi preprocessing; daftarnya ada di
`outputs/preprocessing/data/systems.parquet`.

### `python main.py visualize` → `outputs/visualization/<run>/`

| Grafik | Isi |
|---|---|
| `01_data_overview.png` | lokasi sistem (train vs holdout) dan ketersediaan target per bulan |
| `02_preprocessing_checks.png` | uji lag keselarasan waktu dan efek de-averaging GFS |
| `03_training_curves.png` | loss train/val, MAE validasi, learning rate, std panjang patch |
| `04_forecast_examples_<split>.png` | contoh forecast 24 jam dan interval 95% (cerah/campuran/berawan) |
| `05_adaptive_patches.png` | batas patch hasil belajar vs seragam pada contoh window |
| `06_resolution_density.png` | densitas resolusi rata-rata per jam look-back dan histogram panjang patch |
| `07_variable_importance.png` | kepentingan past exogenous (bobot variable selection) |
| `08_error_by_horizon.png` | MAE model vs persistence dan cakupan interval per jam horizon |
| `09_scatter.png` | forecast vs aktual (hexbin) |
| `10_monthly_metrics.png` | MAE dan cakupan interval per bulan |

## 11. Log dan lokasi output

Setiap pipeline menulis log ke konsol dan ke file bertanda waktu (`<pipeline>_YYYYMMDD_HHMMSS.log`, UTF-8)
di folder `logs/` miliknya:

| Pipeline | Log | Output |
|---|---|---|
| preprocessing | `outputs/preprocessing/logs/` | `outputs/preprocessing/data/` (array), `reports/` (QC, diagnostik, `config_snapshot.json`) |
| training | `outputs/training/<run>/logs/` | `outputs/training/<run>/` (history, ringkasan, config) + `models/<run>/` (bobot, kalibrasi, model card) |
| forecasting | `outputs/forecasting/<run>/logs/` | `outputs/forecasting/<run>/` |
| visualisasi | `outputs/visualization/<run>/logs/` | `outputs/visualization/<run>/` |
| perbandingan model | `outputs/comparison/logs/` | `outputs/comparison/comparison.{csv,md}` |
| clone kode resmi pembanding | `outputs/baselines_setup/logs/` | `third_party/<repo>/` |
| re-estimasi BatchNorm (`bn-recal`) | `outputs/training/<run>_bnrecal/logs/` | `models/<run>_bnrecal/`, `outputs/training/<run>_bnrecal/` |

Model pembanding memakai lokasi yang sama dengan run biasa (`<run>` = nama model). EntroPE menyimpan model
entropi tahap 1 di `models/entrope/entropy_model/` (`params.json`, `ukpv.pt`, `done.json`).

Konfigurasi yang dipakai, termasuk override `--set`, disimpan sebagai `config_snapshot.json` di output
preprocessing dan training, sehingga setiap hasil bisa direproduksi.

## 12. Konfigurasi

Semua parameter ada di [config.py](config.py), dikelompokkan per bagian:

| Bagian | Isi utama |
|---|---|
| `DATA` | periode data dan tanggal split train/val/test |
| `WINDOW` | look-back L = 168, horizon T = 24, jam origin 00 UTC |
| `PREPROCESS` | seleksi sistem, holdout spasial, aturan QC, pengisian celah, daftar variabel exogen, aturan run GFS, aturan validitas window |
| `MODEL` | hiperparameter arsitektur (N, P_r, a, D, F, H, layer, w, P_out, kuantil) + saklar ablasi |
| `TRAIN` | batch, epoch, sampel per epoch, optimizer, λ, ID dropout, AMP, lokasi data |
| `CALIBRATION` | α = 0,05 (interval 95%), jumlah window kalibrasi |
| `FORECAST`, `VIZ` | ukuran batch inferensi, jumlah sampel/contoh yang disimpan, dpi grafik |

Folder data dan output bisa dialihkan dengan variabel lingkungan `FPADL_RAW_DIR`, `FPADL_OUTPUT_DIR`, dan
`FPADL_MODELS_DIR`.

## 13. Eksperimen dan ablasi

Gunakan `--run-name` yang berbeda untuk setiap varian. Preprocessing cukup dijalankan sekali, kecuali
untuk varian yang mengubah `PREPROCESS`, `DATA`, atau `WINDOW`.

```powershell
python main.py train --run-name full                                   # model usulan
python main.py train --run-name uniform   --set MODEL.adaptive=False   # PatchTST seragam + fusi exogen yang sama
python main.py train --run-name no_past   --set MODEL.use_past_exog=False
python main.py train --run-name no_future --set MODEL.use_future_exog=False
python main.py train --run-name no_id     --set MODEL.use_series_id=False
python main.py train --run-name bnd_lr10  --set TRAIN.boundary_lr_mult=10
python main.py train --run-name pr6       --set MODEL.resample_points=6
python main.py train --run-name small     --set MODEL.d_model=32 --set MODEL.d_ff=64 --set MODEL.d_boundary=16
# lalu untuk setiap run:
python main.py evaluate --run-name <nama>
python main.py visualize --run-name <nama>
```

Ablasi terpenting untuk klaim riset adalah **`full` vs `uniform`**. Bedanya hanya pada batas patch, sedangkan
mekanisme exogen identik, jadi selisih error keduanya adalah kontribusi murni adaptive patching.

## 14. Model pembanding (baseline)

Enam model pembanding dilatih dan dievaluasi **satu per satu**, masing-masing dengan perintahnya sendiri.
Semuanya memakai output preprocessing, window, split, kalibrasi interval, dan metrik yang sama dengan model
usulan. Arsitektur dan hiperparameternya mengikuti paper atau kode resmi masing-masing.

### Daftar model

| `--model` | Paper | Kode yang dipakai | Input | Output | Parameter* |
|---|---|---|---|---|---|
| `patchtst` | Nie dkk., ICLR 2023 | resmi, `yuqinie98/PatchTST` @ `204c21e` (Apache-2.0) | target | titik | 466.843 |
| `timexer` | Wang dkk., NeurIPS 2024 | resmi, `thuml/TimeXer` @ `7601190` | target + past exogenous + fitur waktu | titik | 8.087.576 |
| `timemosaic` | Ding dkk., AAAI 2026 | resmi, `BenchCouncil/TimeMosaic` @ `214423b` | target | titik | 9.835.293 |
| `entrope` | Abeywickrama dkk., 2025 | resmi, `Sachithx/EntroPE` @ `6c2e578` | target | titik | 230.826 (+ model entropi 13.008) |
| `tft` | Lim dkk., IJF 2021 | blok resmi Time-Series-Library (repo TimeXer), input sesuai paper | statis + ID + target + past exogenous + GFS + fitur waktu | kuantil | 7.012.428 + 160 × jumlah sistem train |
| `wavelet` | Alsree dkk., 2026 | **implementasi ulang dari paper** (repo resmi belum berisi kode) | target | titik | 14.856.762 |

\* L = 168, T = 24, 8 past exogenous, 6 ramalan GFS, 6 fitur waktu, 7 atribut statis.

Sumber hiperparameter (komentar lengkap di `config.py` bagian `BASELINES`):

| Model | Konfigurasi yang diambil | Loss | Optimizer, lr, jadwal |
|---|---|---|---|
| PatchTST | skrip Electricity: 3 layer, 16 head, d 128, FFN 256, patch 16 / stride 8, dropout 0,2, RevIN | MSE | Adam 1e-4, OneCycle (`lradj TST`, pct_start 0,2) |
| TimeXer | skrip EPF (L 168, T 24): patch 24, 3 layer, d 512, FFN 512, 8 head | MSE | Adam 1e-4, `type1` (lr dibagi dua tiap epoch) |
| TimeMosaic | skrip Solar: kanal CD, 3 layer, d 512, FFN 2048, 4 prompt token per segmen 6 jam | MAE + 0,001 × regularisasi anggaran granularitas (dari `exp_TimeMosaic.py`) | Adam 1e-3, `type1` |
| EntroPE | skrip solar: d 16, global d 64, 2 layer, 4 head, ambang entropi persentil 0,95, patch maks 16 | MSE | Adam 1e-2, OneCycle (pct_start 0,3) |
| TFT | tabel hiperparameter Electricity di paper: state 160, 4 head, dropout 0,1 | pinball (q 0,025 / 0,5 / 0,975) | Adam 1e-3 tetap, gradient clipping 0,01 |
| Wavelet-Energy | konfigurasi Electricity di paper: mode Learned, db8, J = 3, window dasar 8, d 512, FFN 2048, 4 layer, 8 head | MSE | Adam 1e-4, `type1` |

### Cara menjalankan

```powershell
python main.py baselines-setup              # sekali: clone kode resmi ke third_party/ pada commit terkunci

# satu model per perintah; run default = nama model
python main.py train     --model patchtst   # patchtst | timexer | timemosaic | entrope | tft | wavelet
python main.py evaluate  --model patchtst
python main.py visualize --model patchtst
python main.py forecast  --model patchtst --ss-id 2405 --date 2024-08-15

# khusus TimeMosaic, setelah train selesai (lihat subbagian di bawah)
python main.py bn-recal  --model timemosaic # membuat run timemosaic_bnrecal dari checkpoint yang sama
python main.py evaluate  --run-name timemosaic_bnrecal
python main.py visualize --run-name timemosaic_bnrecal

python main.py compare                      # tabel semua run yang sudah dievaluasi
```

- Hasil disimpan seperti model usulan: `models/<model>/`, `outputs/training/<model>/`,
  `outputs/forecasting/<model>/`, `outputs/visualization/<model>/`.
- `train --resume` melanjutkan dari `last.pt`.
- Hiperparameter bisa diubah dengan override bertingkat, misalnya
  `--set BASELINES.patchtst.optim.lr=5e-5`. Gunakan `--run-name` yang berbeda bila mengubahnya.
- Kode resmi tidak disalin ke project karena beberapa repo tidak mencantumkan lisensi. `baselines-setup`
  meng-clone repo ke `third_party/` (di-.gitignore), dan adapter meng-import kelas modelnya apa adanya.
  Folder ini tidak boleh diedit; setup memberi peringatan bila ada perubahan lokal.

### Protokol perbandingan

**Sama untuk semua model, termasuk model usulan:**
- data, window (L = 168, T = 24, origin 00 UTC), split train / val / calib / test_seen / test_holdout;
- anggaran training: batch 512, 1 juta window acak per epoch, maksimum 40 epoch, early stopping patience 6
  pada subset validasi yang sama (100 ribu window, seed sama), seed, AMP bfloat16;
- perlakuan output: output × mask siang (malam = 0) dan dipotong ≥ 0 saat inferensi;
- interval 95% dikalibrasi pada split `calib`. Model kuantil (usulan, TFT) memakai CQR. Model titik memakai
  split conformal: skor |y − ŷ| per langkah horizon, interval ŷ ± Q_h. Kedua cara itu dijalankan oleh kode
  yang sama;
- metrik dan baseline persistence.

**Mengikuti paper/kode resmi masing-masing:** arsitektur, hiperparameter, loss, optimizer, learning rate,
jadwal lr, dan gradient clipping. Target distandarkan global dengan mean/std capacity factor periode train,
setara `StandardScaler` di pipeline resmi. Loss dihitung pada skala terstandar itu, dan output
dikembalikan ke capacity factor.

**Penyesuaian yang tidak bisa dihindari (laporkan di paper):**
- **Ukuran batch 512** (paper memakai 4–64). Pada model channel-independent, batch efektif paper adalah
  batch × jumlah kanal (misalnya 32 × 137 pada Solar), jadi 512 deret univariat masih sebanding.
- **TFT dan TimeMosaic memakai akumulasi gradien** (micro-batch 128 dan 256, batch efektif tetap 512).
  Tanpa itu aktivasinya (7 GB dan 4,8 GB) tidak muat di VRAM 8 GB bersama data. Pada TimeMosaic,
  regularisasi anggaran dihitung per micro-batch; bobotnya 0,001 sehingga dampaknya kecil.
- **TimeMosaic:** `patch_len_list` [8, 12, 24], bukan [8, 16, 32], karena L = 168 tidak habis dibagi 32.
  Kode resmi mengandaikan granularitas terkecil 8, sehingga jumlah token tetap 21.
- **EntroPE:**
  - Model entropi dilatih ulang pada target UK PV dengan prosedur dan fungsi resmi (`train_epoch`,
    `evaluate`, `EarlyStopping`, format `params.json`): 500 ribu window per epoch, maksimum 50 epoch,
    patience 5. Hasilnya di `models/entrope/entropy_model/`.
  - Rentang kuantisasi tokenizer dihitung dengan `find_quant_range` resmi pada ±10 juta nilai train, lalu
    disimpan di checkpoint.
  - `local_attention_window_len` = L = 168 (skrip resmi: 96 = L mereka).
- **TFT:**
  - Kuantil 0,025 / 0,5 / 0,975 (paper: 0,1 / 0,5 / 0,9) agar langsung membentuk interval 95%.
  - Ramalan GFS hanya ada untuk horizon; di look-back perannya diisi cuaca terukur (past exogenous).
  - ID sistem memakai entity embedding dengan ID dropout yang sama seperti model usulan, sehingga sistem
    holdout (ID 0 = "tidak dikenal") tetap bisa diprediksi.
- **TimeXer:** hanya past exogenous yang dipakai, sesuai paper; ramalan GFS masa depan tidak masuk.
- **Wavelet-Energy (implementasi ulang).** Pilihan yang tidak dirinci paper:
  - ekstensi batas sirkular pada DWT;
  - urutan token skala kasar ke halus (a₃, d₃, d₂, d₁) untuk mask kausal;
  - proyeksi W_s terpisah per pita;
  - positional embedding dipelajari;
  - RevIN affine;
  - fc_dropout setelah proyeksi patch dan token skala.

  Batas patch dihitung dari filter db8 awal yang dibekukan, sedangkan token skala memakai filter yang
  dilatih, sesuai paper. Begitu kode resmi dirilis, ganti adapter ini.

### TimeMosaic: dua baris (resmi dan BN re-estimasi)

Pada uji kami, TimeMosaic dengan kode resmi memberi error validasi yang jauh lebih besar daripada error
training-nya. Diagnosis pada checkpoint yang sama (300 sistem, 4 epoch × 102.400 window):

| Mode pada checkpoint yang sama | MAE validasi siang (cf) |
|---|---|
| evaluasi resmi (`model.eval()`) | 0,186 |
| mode train (dropout dan BatchNorm aktif) | 0,095 |
| mode train, dropout dimatikan | 0,087 |
| `eval()`, hanya BatchNorm memakai statistik batch | 0,087 |
| `eval()` + running statistics BatchNorm diestimasi ulang (dropout mati) | 0,087 |
| granularitas lewat Gumbel-softmax vs argmax | 0,186 vs 0,186 (sama) |

Penyebabnya adalah **variance shift dropout–BatchNorm** (Li dkk., CVPR 2019), bukan pemilihan
granularitas. Encoder TimeMosaic diakhiri BatchNorm yang menerima fitur setelah dropout. Saat training,
dropout memperbesar variansi fitur itu (running variance sekitar 9 juta kali lebih besar daripada variansi saat
dropout mati), sehingga statistik yang dipakai saat evaluasi tidak cocok. Re-estimasi tidak menolong model
lain: PatchTST tetap 0,083 → 0,085, dan model lain tidak memakai BatchNorm.

Karena itu TimeMosaic dilaporkan dua kali:
- **`timemosaic`**: kode dan evaluasi resmi, tanpa perubahan.
- **`timemosaic_bnrecal`**: checkpoint yang sama, **bobot tidak diubah**. Running mean/var setiap BatchNorm
  dihitung ulang sebagai rata-rata kumulatif pada 100 ribu window train dengan dropout mati ("precise BN"),
  lalu dikalibrasi conformal ulang pada split calib. Tidak ada training tambahan; prosesnya ±10 menit
  pada run penuh.

`bn-recal` menulis `models/<run>_bnrecal/` (`best.pt`, `conformal.json`, `model_card.json` dengan blok
`bn_recalibration` berisi MAE validasi sebelum/sesudah) dan menyalin `history.csv` run sumber. Di tabel
perbandingan, run ini muncul sebagai "TimeMosaic (BN re-estimasi)". Sebutkan di paper bahwa baris ini
adalah koreksi pasca-training terhadap evaluasi resmi. Perintah ini menolak model yang tidak memakai
BatchNorm.

### Desain tabel hasil

`python main.py compare` menulis `outputs/comparison/comparison.csv` dan `comparison.md`. Isinya dua
tabel per split test:

| Tabel | Model | Pertanyaan yang dijawab |
|---|---|---|
| **A. Input target saja** | PatchTST, TimeMosaic, EntroPE, Wavelet-Energy, dan model usulan tanpa exogenous | Apakah mekanisme batas patch usulan lebih baik daripada metode patching adaptif lain? |
| **B. Dengan exogenous** | TimeXer, TFT, model usulan lengkap | Apakah cara usulan memakai exogenous lebih baik? |

Varian model usulan untuk Tabel A:

```powershell
python main.py train --run-name adaptive_target_only --set MODEL.use_past_exog=False --set MODEL.use_future_exog=False
python main.py evaluate --run-name adaptive_target_only
```

Varian ini masih memakai fitur waktu, atribut statis, dan ID sistem, karena ketiganya bagian dari
arsitektur. Untuk perbandingan yang lebih ketat, tambahkan `--set MODEL.use_series_id=False` dan sebutkan
perbedaan ini di paper.

### Perkiraan waktu dan memori (RTX 3050 8 GB, data di GPU)

Diukur pada batch 512 dengan bfloat16. Kecepatan per window hampir tidak bergantung pada jumlah sistem.

| Model | Train (window/s) | Menit per epoch (1 juta window) | Puncak memori training | Evaluasi (window/s) |
|---|---|---|---|---|
| PatchTST | ±31.800 | ±0,5 | 0,5 GB | ±69.000 |
| TimeXer | ±6.900 | ±2,5 | 1,1 GB | ±53.000 |
| EntroPE | ±2.850 | ±6 (+ tahap 1 ±1 menit per epoch) | 1,8 GB | ±4.900 |
| Wavelet-Energy | ±2.800 | ±6 | 1,1 GB | ±7.600 |
| TimeMosaic | ±840 (micro-batch 256) | ±20 | 2,6 GB | ±2.400 |
| TFT | ±610 (micro-batch 128) | ±28 | 2,0 GB | ±2.100 |

- Model dengan jadwal `type1` (TimeXer, TimeMosaic, Wavelet-Energy) biasanya berhenti sekitar epoch 10–16,
  karena lr sudah sangat kecil.
- TFT memakai lr tetap, jadi bisa berjalan hingga 40 epoch (±19 jam). Itu batas atas; early stopping
  biasanya berhenti lebih awal.
- Untuk percobaan cepat, kecilkan anggaran untuk **semua** model sekaligus, misalnya
  `--set TRAIN.samples_per_epoch=300000`, agar perbandingan tetap adil.

## 15. Hasil uji pada sampel kecil

Pengujian ini **bukan hasil akhir**. Tujuannya memastikan pipeline berjalan dari awal sampai akhir dan
angka-angkanya masuk akal. Konfigurasinya: 290 sistem (245 train, 45 holdout), periode penuh, 10 epoch ×
163.840 window, ±15 detik per epoch.

**Preprocessing:**
- Window valid 65,3%: train 162.904; val 16.403; calib 16.411; test_seen 37.900; test_holdout 6.682.
- Keselarasan waktu: lag terbaik 0 jam (r = 0,845; lag ±1: 0,80-0,81). Ini mengonfirmasi konvensi
  hour-ending.
- De-averaging GFS menaikkan korelasi radiasi GFS–ECMWF dari 0,865 menjadi 0,922.
- Run GFS utama (18Z) tersedia untuk 99,86% pasangan (sel, hari).

**Selftest:** 18/18 lulus.

**Metrik test** (jam siang, run `pr12` = konfigurasi default):

| Kelompok | MAE (cf) | MAE (kW) | Skill MAE vs persistence | PICP 95% | MPIW (cf) |
|---|---|---|---|---|---|
| test_seen | 0,0531 | 0,155 | 0,40 | 0,950 | 0,254 |
| test_holdout (cold-start) | 0,0611 | 0,183 | 0,39 | 0,947 | 0,279 |

- **Interval:** CQR menaikkan cakupan kuantil mentah dari ±0,81 menjadi 0,95.
- **Cold-start:** error hanya ±15% lebih besar daripada sistem yang dikenal.

**Adaptive vs seragam** (MAE test_seen / test_holdout, cf):

| Varian | test_seen | test_holdout | Std panjang patch (jam) |
|---|---|---|---|
| adaptive, P_r = 12 (default) | 0,0531 | 0,0611 | 0,08 |
| seragam, P_r = 12 | 0,0527 | 0,0610 | 0 |
| adaptive, P_r = 6 | 0,0525 | 0,0600 | 0,10 |
| seragam, P_r = 6 | 0,0520 | 0,0600 | 0 |
| adaptive, P_r = 12, lr boundary × 10 | val MAE 0,0521 | − | 0,05 |

**Uji 3.000 sistem** (2.512 train, 483 holdout; hanya 2 epoch × 400 ribu window, sekitar 1,3 menit):

| Kelompok | MAE (cf) | Skill MAE | PICP 95% | MPIW (cf) |
|---|---|---|---|---|
| test_seen | 0,0535 | 0,41 | 0,938 | 0,249 |
| test_holdout | 0,0549 | 0,41 | 0,943 | 0,257 |

- **Cold-start:** dengan 10 kali lebih banyak sistem, selisih error cold-start turun dari ±15% menjadi ±3%.
  Ini indikasi bahwa model global memang memanfaatkan keragaman lokasi.
- **Cakupan interval per bulan:** sesuai target (0,93–0,96) untuk Juli–Oktober dan Januari–April, tetapi
  **turun ke 0,82–0,87 pada Desember 2024**. Skill pada bulan itu juga rendah (0,06–0,14). Lihat
  [§16](#16-keterbatasan-dan-catatan).

**Pada skala ini batas patch hampir tidak bergerak.** Densitas resolusi menyimpang hanya ±0,04% dari
seragam, dan semua varian berbeda dalam batas noise. Temuan ini konsisten dengan Zucchi dkk.
(arXiv 2606.04074) bahwa adaptive patching tidak selalu lebih baik daripada patch tetap. Run penuh dengan
data ±60 kali lebih banyak dan ablasi `uniform` diperlukan untuk menyimpulkan secara pasti.

**Uji model pembanding** (300 sistem; hanya 2 epoch × 20.480 window). Uji ini memastikan setiap model
berjalan dari training sampai grafik. Angkanya **tidak boleh dipakai untuk membandingkan model**, karena
anggarannya ±1/50 dari satu epoch run penuh.

| Model | MAE test_seen (cf) | MAE test_holdout (cf) | PICP 95% test_seen | Cakupan pada calib |
|---|---|---|---|---|
| PatchTST | 0,0833 | 0,0936 | 0,962 | 0,950 |
| TimeXer | 0,0805 | 0,0916 | 0,963 | 0,950 |
| EntroPE | 0,0838 | 0,0949 | 0,964 | 0,950 |
| Wavelet-Energy | 0,0829 | 0,0932 | 0,964 | 0,950 |
| TFT | 0,0693 | 0,0774 | 0,945 | 0,954 |
| TimeMosaic (resmi) | 0,1795 | 0,2043 | 0,961 | 0,950 |
| TimeMosaic (BN re-estimasi)¹ | 0,0873 | 0,0998 | 0,965 | 0,950 |

- Semua keluaran diperiksa: ≥ 0, tepat 0 saat malam, dan kuantil monoton.
- DWT pada Wavelet-Energy diuji terpisah: koefisien db8 ortonormal (Σh = √2, ‖h‖ = 1), rekonstruksi
  sempurna, energi terbagi tepat ke pita, dan sinus lambat/cepat jatuh ke pita a₃/d₁.
- **TimeMosaic (resmi)** jauh lebih buruk karena variance shift dropout–BatchNorm pada evaluasi resmi, bukan
  karena adapter. Diagnosis dan koreksinya dijelaskan di
  [§14](#timemosaic-dua-baris-resmi-dan-bn-re-estimasi).
- ¹ Dari run uji yang sedikit lebih panjang (4 epoch × 102.400 window); run resmi yang sama pada anggaran
  itu memberi 0,1713 / 0,1952. Re-estimasi memakai 20 ribu window train.

## 16. Keterbatasan dan catatan

- **Adaptasi batas lemah pada uji kecil** ([§15](#15-hasil-uji-pada-sampel-kecil)). Laporkan hasil
  `full` vs `uniform` apa adanya. Std panjang patch di `history.csv` dan `06_resolution_density.png`
  menunjukkan seberapa jauh batas benar-benar bergeser.
- **Asumsi CQR.** Kalibrasi memakai Januari-Juni 2024, sedangkan test Juli 2024-April 2025.
  - Jaminan cakupan 95% hanya berlaku rata-rata, dan hanya jika kedua periode bisa dipertukarkan.
  - Pada uji 3.000 sistem, cakupan rata-rata 0,94, tetapi Desember hanya 0,82–0,87. Saat matahari sangat
    rendah, outputnya kecil dan sering terganggu salju atau embun beku. Kondisi ini jarang muncul di data
    kalibrasi.
  - Periksa `10_monthly_metrics.png` setelah run penuh. Perbaikan yang bisa dicoba adalah CQR bersyarat
    (Mondrian) per kelompok elevasi matahari atau GHI clear-sky, karena kondisi itu juga ada di periode
    kalibrasi.
- **Exogen berupa produk model, bukan pengukuran lokal:**
  - past = analisis ECMWF 9 km;
  - future = ramalan GFS 25 km, tanpa variabel awan rendah;
  - koordinat sistem UK PV dibulatkan ±1 km.
- **Data sumber:** Desember 2022 hampir kosong, April 2025 parsial ([§3](#3-data-masukan)).
- **Perbedaan dengan tex:**
  - output head berupa kuantil dengan pinball loss, bukan titik dengan Huber ([§6](#6-pipeline-model-arsitektur));
  - weight decay tidak diterapkan pada boundary head.
- **Malam hari:** output dipaksa 0 dengan mask geometri matahari. Metrik hanya dihitung saat siang.
- **Satu origin per hari (00 UTC).** Untuk origin lain, ubah `WINDOW.origin_hour_utc` lalu jalankan ulang
  preprocessing. Aturan run GFS (`init ≤ t0 − 5 jam`) menyesuaikan otomatis.

## 17. Troubleshooting

| Masalah | Solusi |
|---|---|
| `torch.cuda.is_available()` = False | Perbarui driver NVIDIA (harus mendukung CUDA 13.0); pastikan `torch` terpasang dari index cu130 (`pip show torch` → `+cu130`) |
| `... was blocked by your organization's Device Guard policy` | Panggil lewat `python.exe -m <modul>`; jangan menaikkan versi paket yang dikunci di `requirements.txt` |
| GPU kehabisan memori | `--set TRAIN.batch_size=256`, atau simpan data di RAM: `--set TRAIN.data_device=cpu` |
| Log training menulis "data di cpu" padahal GPU cukup | Naikkan batas: `--set TRAIN.gpu_data_budget_gb=6` |
| Training terputus | `python main.py train --resume` (lanjut dari `last.pt`, jadwal lr ikut dilanjutkan) |
| Ingin mengulang satu langkah preprocessing | `python main.py preprocess --only windows diagnostics --overwrite` |
| `forecast` gagal: ss_id tidak ada | Sistem itu tidak lolos seleksi; pilih ID dari `outputs/preprocessing/data/systems.parquet` |
| Satu grafik gagal | Grafik lain tetap dibuat; pesan error ada di `outputs/visualization/<run>/logs/` |
| Karakter `°` tampil aneh di konsol | Masalah tampilan konsol cp1252 saja; file log tetap UTF-8 |
| `Kode resmi ... belum ada di third_party` | Jalankan `python main.py baselines-setup` (butuh `git` dan internet) |
| `Modul 'layers' dari repo lain sudah ter-import` | Jalankan satu model pembanding per proses (satu perintah `main.py` per model) |
| Training tiba-tiba sangat lambat (window/s turun 5–10 kali) | VRAM penuh lalu meluber ke RAM sistem; biasanya karena dua training berjalan bersamaan. Jalankan satu per satu |
| Model pembanding kehabisan memori GPU | Perkecil micro-batch, mis. `--set BASELINES.tft.micro_batch=64`, atau `--set TRAIN.data_device=cpu` |
