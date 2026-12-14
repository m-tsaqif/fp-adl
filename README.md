# Learnable Adaptive PatchTST untuk Forecasting PV Day-Ahead dengan Variabel Exogen

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data](https://img.shields.io/badge/Data-UK%20PV%20%C2%B7%20ECMWF%20IFS%20%C2%B7%20NOAA%20GFS-2F6FBF)](get-datasets/README.md)

Implementasi PyTorch lengkap dari **Exogenous-Aware Learnable-Boundary Adaptive PatchTST**: Transformer
berbasis patch yang **mempelajari batas patch-nya sendiri** dan menggabungkan dua jenis variabel cuaca.
Model dilatih sebagai **satu model global** untuk 19.209 sistem PV atap di Britania Raya, lalu dibandingkan
dengan tujuh model pembanding pada data, split, dan anggaran training yang sama.

| | |
|---|---|
| **Tugas** | setiap hari pukul 00:00 UTC, prediksi daya PV per jam untuk 24 jam ke depan (T = 24) dari riwayat 7 hari (L = 168) |
| **Target** | capacity factor (energi per jam / kWp) dari dataset UK PV (Open Climate Fix / Sheffield Solar) |
| **Past exogenous** | cuaca hasil analisis ECMWF IFS 9 km (Open-Meteo), 8 variabel |
| **Future-known** | ramalan NOAA GFS 0,25° yang **benar-benar terbit sebelum waktu prediksi**, 6 variabel, ditambah fitur waktu dari geometri matahari |
| **Output** | median + interval prediksi 95% (conformalized quantile regression, CQR) |
| **Evaluasi** | sistem yang dikenal (*test_seen*) dan lokasi baru yang tidak pernah dilatih (*test_holdout*, cold-start), uji Diebold–Mariano |

<p align="center">
  <img src="docs/figures/architecture_overview.svg" alt="Gambaran umum arsitektur" width="560">
</p>

---

## Daftar isi

- [Hasil utama](#hasil-utama)
- [Mulai cepat](#mulai-cepat)
- [Struktur repository](#struktur-repository)
- [Instalasi](#instalasi)
- [Data](#data)
- [Perintah CLI](#perintah-cli)
- [Pipeline preprocessing](#pipeline-preprocessing)
- [Arsitektur model](#arsitektur-model)
- [Skema training](#skema-training)
- [Skema testing dan metrik](#skema-testing-dan-metrik)
- [Interval prediksi 95% (CQR)](#interval-prediksi-95-cqr)
- [Output forecasting dan visualisasi](#output-forecasting-dan-visualisasi)
- [Log dan lokasi output](#log-dan-lokasi-output)
- [Konfigurasi](#konfigurasi)
- [Ablasi](#ablasi)
- [Model pembanding](#model-pembanding)
- [Pipeline paper: EDA, benchmark bersama, uji DM](#pipeline-paper-eda-benchmark-bersama-uji-dm)
- [Keterbatasan](#keterbatasan)
- [Troubleshooting](#troubleshooting)
- [Atribusi, sitasi, dan lisensi](#atribusi-sitasi-dan-lisensi)

---

## Hasil utama

Run penuh: 19.209 sistem (16.064 train, 3.145 holdout spasial), periode test 2024-07-01 s.d. 2025-04-30.
Semua metrik dihitung pada **jam siang yang targetnya teramati**, dan semua model dievaluasi pada window
test yang sama ([benchmark bersama](#pipeline-paper-eda-benchmark-bersama-uji-dm)).

| Model | Input | MAE (cf) seen | MAE (cf) holdout | Skill vs persistence | PICP 95% | Winkler (cf) |
|---|---|---|---|---|---|---|
| **Model usulan** | target + past + future + waktu | **0,0540** | **0,0577** | **0,397** | 0,942 | 0,330 |
| GRU (seq2seq) | sama dengan usulan | 0,0543 | 0,0581 | 0,394 | 0,956 | **0,324** |
| LSTM (seq2seq) | sama dengan usulan | 0,0548 | 0,0586 | 0,388 | 0,960 | **0,324** |
| TimeXer | target + past + waktu | 0,0798 | 0,0840 | 0,110 | 0,962 | 0,464 |
| PatchTST | target | 0,0796 | 0,0840 | 0,111 | 0,963 | 0,451 |
| EntroPE | target | 0,0811 | 0,0857 | 0,095 | 0,963 | 0,458 |
| Wavelet-Energy | target | 0,0803 | 0,0845 | 0,104 | 0,962 | 0,455 |
| TimeMosaic (BN re-estimasi) | target | 0,0880 | 0,0917 | 0,018 | 0,964 | 0,515 |
| TimeMosaic (resmi) | target | 0,0897 | 0,0933 | −0,001 | 0,964 | 0,520 |
| Persistence 24 jam | − | 0,0896 | 0,0956 | 0 | − | − |

Skill, PICP, dan Winkler di tabel adalah nilai *test_seen*. cf = capacity factor (per kWp).

**Temuan penting**

- **Ramalan cuaca masa depan adalah faktor penentu.** Tanpa input GFS, MAE naik ±41%, mendekati level
  Transformer yang hanya memakai target. Semua model yang memakai GFS unggul jauh (uji DM, |DM| > 11).
- **Model usulan punya MAE/RMSE terendah, tetapi setara secara statistik dengan GRU dan LSTM** yang
  memakai input yang sama (p ≥ 0,62).
- **Cold-start bekerja.** Error pada lokasi yang tidak pernah dilatih hanya ±7% lebih besar daripada
  sistem yang dikenal.
- **Batas patch yang dipelajari tetap hampir seragam** (std panjang patch ±0,03–0,08 jam), dan ablasi
  patch seragam tidak berbeda signifikan pada MAE. Penjelasannya ada di paper: pada P_r = 12 tokenisasi
  seragam sudah tidak kehilangan informasi, dan begitu NWP tersedia gradien ke batas patch menjadi lemah.
- **Kelemahan musim dingin.** Skill Desember 0,02 (GRU 0,18), dan cakupan interval Desember 0,79
  (GRU 0,96).

<p align="center">
  <img src="docs/figures/results_horizon.png" alt="MAE per jam horizon" width="49%">
  <img src="docs/figures/results_sky.png" alt="Skill per kondisi langit" width="49%">
</p>
<p align="center">
  <img src="docs/figures/results_intervals.png" alt="Interval prediksi 95%" width="98%">
</p>

Grafik lain (MAE bulanan, contoh forecast, analisis batas patch) ada di [docs/figures/](docs/figures/).
Semua angka di atas berasal dari satu seed per model.

---

## Mulai cepat

```powershell
# 1. Lingkungan
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Data mentah (±2,6 GB, ±4 jam; butuh akun Hugging Face gratis) — lihat get-datasets/README.md
cd get-datasets; ..\.venv\Scripts\python.exe main.py all; cd ..

# 3. Model usulan: preprocessing -> training + kalibrasi -> evaluasi -> grafik
.venv\Scripts\python.exe main.py all
```

Contoh di README ini menulis `.venv\Scripts\python.exe` sebagai `python`. Semua perintah dijalankan dari
root repository.

---

## Struktur repository

```
fp-adl/
├── main.py                    entry point: python main.py <perintah>
├── config.py                  konfigurasi terpusat semua pipeline
├── requirements.txt           satu-satunya daftar dependensi (get-datasets + pipeline model)
├── docs/figures/              gambar arsitektur dan hasil untuk README
├── get-datasets/              pengunduh data mentah UK PV + exogen (README sendiri)
│
├── pipelines/
│   ├── common/                utilitas bersama
│   │   ├── paths.py             semua lokasi file output
│   │   ├── timegrid.py          grid waktu per jam dan aturan split
│   │   ├── solar.py             posisi matahari (NOAA) dan clear-sky (Haurwitz)
│   │   ├── logging_utils.py     log ke konsol + file
│   │   └── utils.py             seed, perangkat, simpan/muat, override --set
│   ├── preprocessing/         data mentah -> array siap model
│   │   ├── run.py               orkestrasi langkah 1-7
│   │   ├── s1_systems.py        seleksi sistem, holdout spasial, atribut statis
│   │   ├── s2_calendar.py       fitur kalender, posisi matahari, mask siang
│   │   ├── s3_target.py         30 menit -> per jam, QC, bad_data, outage, pengisian celah
│   │   ├── s4_past.py           past exogenous ECMWF IFS
│   │   ├── s5_future.py         future-known GFS: de-averaging, konversi, pemilihan run
│   │   ├── s6_windows.py        validitas window, split, statistik normalisasi
│   │   └── s7_diagnostics.py    keselarasan waktu, cek GFS, ketersediaan data
│   ├── model/                 arsitektur (Stage 1-6)
│   │   ├── layers.py            RevIN, multi-head attention, FFN, layer encoder/decoder
│   │   ├── boundary.py          Stage 2: boundary predictor (CNN + banded cross-attention)
│   │   ├── partition.py         Stage 3-4: batas monoton + area-preserving resampling
│   │   ├── fusion.py            Stage 4: fusi exogen per patch + encoding waktu
│   │   ├── adaptive_patchtst.py model lengkap + head kuantil
│   │   ├── losses.py            pinball, total variation, KL ke uniform
│   │   └── selftest.py          uji properti matematis arsitektur
│   ├── training/              loop training, early stopping, kalibrasi CQR, model card
│   ├── baselines/             model pembanding
│   │   ├── third_party.py       clone kode resmi pada commit terkunci + import apa adanya
│   │   ├── adapters/            batch -> input kode resmi tiap paper
│   │   │   ├── patchtst.py, timexer.py, timemosaic.py, entrope.py   kode resmi
│   │   │   ├── tft.py           TFT sesuai paper dari blok Time-Series-Library
│   │   │   ├── wavelet.py       Wavelet-Energy-Driven: implementasi ulang dari paper
│   │   │   └── rnn.py           LSTM / GRU seq2seq dengan exogen
│   │   ├── common.py, registry.py, trainer.py, run.py
│   ├── forecasting/           prediksi periode test + metrik
│   │   ├── predict.py           inferensi per batch + baseline persistence
│   │   ├── metrics.py           MAE, RMSE, MBE, skill, PICP, MPIW, Winkler
│   │   ├── compare.py           tabel perbandingan semua run
│   │   ├── benchmark.py         evaluasi semua model pada window test yang sama
│   │   ├── significance.py      uji Diebold-Mariano (HAC, koreksi HLN, Holm)
│   │   └── run.py               evaluasi test + forecast satu sistem/tanggal
│   └── visualization/         grafik per run, EDA, dan grafik perbandingan untuk paper
│
│   --- dibuat otomatis, tidak ikut di-commit (.gitignore) ---
├── datasets/uk_pv/            data mentah hasil get-datasets
├── third_party/               kode resmi model pembanding (python main.py baselines-setup)
├── outputs/                   semua output dan log, dipisah per pipeline
└── models/<run>/              best.pt, last.pt, conformal.json, model_card.json
```

`<run>` adalah nama run: `adaptive_patchtst` (default), nama model pembanding bila memakai `--model`, atau
nama bebas lewat `--run-name`. Satu kali preprocessing dipakai bersama oleh semua run.

Folder lokal yang tidak ikut di repository: `paper/` (naskah IEEE Access), `template-ieee-access/`, dan
`kajian-arsitektur/` (kajian teoretis `.tex` dan sumber gambar arsitektur). Rujukan "Prop." dan "eq:" di
bawah mengacu pada kajian teoretis tersebut.

---

## Instalasi

**Prasyarat:** Python 3.11+ dan GPU NVIDIA dengan driver yang mendukung CUDA 13.0. Diuji pada Windows 11,
Python 3.12, RTX 3050 8 GB, `torch 2.14.1+cu130`.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python main.py selftest      # 18 uji properti matematis, ±10 detik
```

`requirements.txt` memuat `--extra-index-url` PyTorch CUDA 13.0, jadi versi GPU ikut terpasang.

> **Windows Application Control / Device Guard.** Pada mesin yang memblokir `.exe`/`.dll` tak bertanda
> tangan, panggil alat lewat `python.exe -m ...` (bukan `.venv\Scripts\<alat>.exe`). Beberapa paket sengaja
> dikunci versinya (pandas < 3, numcodecs, zarr, omfiles, google-crc32c) karena versi yang lebih baru
> diblokir; jangan naikkan tanpa uji.

---

## Data

Data mentah diunduh oleh [get-datasets/](get-datasets/README.md) ke `datasets/uk_pv/` (±2,6 GB).

| Komponen | Sumber | Resolusi | Variabel yang dipakai model |
|---|---|---|---|
| Target | UK PV (Open Climate Fix / Sheffield Solar), CC BY 4.0 | 30 menit, per sistem | `generation_Wh` → capacity factor per jam |
| Metadata sistem | UK PV `metadata.csv` | statis | lat, lon (±1 km), kWp, tilt, orientasi |
| Past exogenous | ECMWF IFS 9 km (Open-Meteo Open Data, AWS) | per jam, per titik grid | radiasi gelombang pendek, radiasi langsung, awan total, awan rendah, suhu 2 m, titik embun 2 m, hujan, kecepatan angin 10 m |
| Future-known | NOAA GFS 0,25° (dynamical.org) | 4 run/hari, lead 0–48 jam | radiasi (DSWRF), awan total, suhu 2 m, RH 2 m, kecepatan angin 10 m, hujan |
| Fitur waktu (dihitung) | geometri matahari dari koordinat + waktu | per jam | sin/cos jam, sin/cos hari dalam tahun, sin elevasi matahari, GHI clear-sky |

**Periode: 2021-05-01 s.d. 2025-04-30**, yaitu irisan awal arsip GFS dynamical.org dan akhir UK PV.

Catatan data sumber:
- **Desember 2022 hampir kosong di UK PV** (±1,85 juta baris vs ±30 juta pada bulan lain; ±1.300 sistem
  melapor). Window di bulan ini kebanyakan tidak valid dan terbuang otomatis.
- **April 2025 hanya sebagian**, karena UK PV berakhir di bulan itu.

---

## Perintah CLI

### Model usulan

```powershell
python main.py all          # preprocess -> train (+ kalibrasi CQR) -> evaluate -> visualize
python main.py status       # cek output mana yang sudah ada
```

| Perintah | Fungsi | Output utama |
|---|---|---|
| `python main.py selftest` | uji 18 properti matematis arsitektur | konsol |
| `python main.py preprocess` | data mentah → array siap model | `outputs/preprocessing/` |
| `python main.py train` | training + kalibrasi interval 95% | `models/<run>/`, `outputs/training/<run>/` |
| `python main.py evaluate` | forecast seluruh periode test + metrik | `outputs/forecasting/<run>/` |
| `python main.py visualize` | 10 grafik per run | `outputs/visualization/<run>/` |
| `python main.py forecast --ss-id 2634 --date 2024-08-15` | satu forecast 24 jam + interval + grafik | `outputs/forecasting/<run>/single/` |

### Model pembanding dan paper

| Perintah | Fungsi | Output utama |
|---|---|---|
| `python main.py baselines-setup` | clone kode resmi model pembanding (sekali) | `third_party/` |
| `python main.py train --model gru` | latih satu model pembanding ([daftar](#model-pembanding)) | `models/gru/`, `outputs/training/gru/` |
| `python main.py bn-recal --model timemosaic` | run tambahan `timemosaic_bnrecal` ([penjelasan](#timemosaic-dua-baris)) | `models/timemosaic_bnrecal/` |
| `python main.py compare` | tabel perbandingan semua run yang sudah dievaluasi | `outputs/comparison/` |
| `python main.py eda` | EDA dataset | `outputs/eda/` |
| `python main.py benchmark --run-name <run>` | evaluasi satu run pada window test bersama | `outputs/comparison/benchmark/<run>.npz` |
| `python main.py significance` | uji Diebold-Mariano antar semua run yang sudah di-benchmark | `outputs/comparison/significance/` |
| `python main.py paper-figures` | grafik perbandingan + tabel LaTeX | `outputs/comparison/figures/`, `tables/` |

### Opsi umum

| Opsi | Fungsi |
|---|---|
| `--model NAMA` | `adaptive` (default) atau `patchtst`, `timexer`, `timemosaic`, `entrope`, `wavelet`, `lstm`, `gru`, `tft`; run default = nama model |
| `--run-name NAMA` | nama run (folder terpisah di `models/` dan `outputs/*/`) |
| `--set SECTION.key=value` | menimpa nilai `config.py` tanpa mengedit file; boleh diulang, boleh bertingkat (`BASELINES.gru.optim.lr=5e-4`) |
| `--resume` | lanjutkan training dari `models/<run>/last.pt` |
| `--overwrite` | preprocessing: hitung ulang walau output sudah ada |
| `--only langkah ...` | preprocessing: hanya langkah tertentu, misalnya `--only windows diagnostics --overwrite` |

Preprocessing melewati langkah yang output-nya sudah ada; jika satu langkah dihitung ulang, langkah
sesudahnya ikut dihitung ulang.

### Uji cepat (±5 menit)

300 sistem, output di folder terpisah sehingga `outputs/` dan `models/` utama tetap bersih:

```powershell
$env:FPADL_OUTPUT_DIR = "C:\temp\fpadl_test\outputs"
$env:FPADL_MODELS_DIR = "C:\temp\fpadl_test\models"
python main.py preprocess --set PREPROCESS.max_systems=300
python main.py train --run-name uji --set TRAIN.epochs=3 --set TRAIN.samples_per_epoch=100000
python main.py evaluate --run-name uji
python main.py visualize --run-name uji
Remove-Item Env:FPADL_OUTPUT_DIR, Env:FPADL_MODELS_DIR
```

### Waktu dan ukuran (run penuh, RTX 3050 8 GB)

| Langkah | Waktu | Ukuran output |
|---|---|---|
| preprocess | ±5–15 menit | ±9 GB di `outputs/preprocessing/data/` |
| train | ±17 detik per epoch (250 ribu window); early stopping biasanya di epoch 7–12 | `best.pt` ±2 MB, `last.pt` ±6 MB |
| evaluate | ±2–4 menit (±3 juta window test) | ±40 MB |
| visualize | < 1 menit | ±2 MB |

RAM 16 GB cukup karena preprocessing memakai memory-map. GPU 8 GB cukup (data ±3,9 GB + model < 0,4 GB).
**Jalankan satu job GPU pada satu waktu**; dua job bersamaan membuat VRAM meluber ke RAM dan keduanya
melambat 5–10 kali.

---

## Pipeline preprocessing

Kode: [pipelines/preprocessing/](pipelines/preprocessing/). Output: `outputs/preprocessing/data/`
(array `.npy`/`.parquet` siap model), `reports/` (QC dan diagnostik), `logs/`.

**Grid waktu.** Per jam, konvensi *hour-ending*: indeks `k` = interval `(base + k jam, base + k+1 jam]`,
`base` = 2021-05-01 00:00 UTC, K = 35.064 jam. Untuk origin hari `d`, `t0 = 24d − 1`; look-back
`t0−167 … t0`, horizon `t0+1 … t0+24` (01:00–24:00 UTC hari `d`).

| Langkah | Isi |
|---|---|
| **1. `systems`** | Sistem dipakai jika cakupan data ≥ 70%, 0,5 ≤ kWp ≤ 20, koordinat valid (hasil: 19.209). **Holdout spasial:** peta dibagi blok 0,5° × 0,5°; blok diambil acak (seed 42) sampai ±15% sistem masuk `holdout`, satu blok selalu utuh. Sistem train mendapat `series_id` 1…S, holdout mendapat 0 ("unknown"). Pemetaan ke titik grid ECMWF dan sel GFS. Atribut statis (A = 7): log kWp, tilt, sin/cos orientasi, lat, lon, elevasi. |
| **2. `calendar`** | Kalender `[K, 4]` (sin/cos jam dan hari dalam tahun). Posisi matahari (algoritma NOAA) per titik grid, dirata-rata Simpson dalam interval: sin elevasi dan GHI clear-sky Haurwitz / 1000. Mask siang `m` = 1 jika elevasi maksimum dalam interval > −3°. |
| **3. `target`** | Dua setengah-jam → energi per jam (jam terisi hanya jika keduanya ada). `cf = Wh / (kWp × 1000)`. QC: −0,02 ≤ cf < 0 → 0; cf < −0,02, cf > 1,2, atau cf > 0,05 saat malam → NaN. Periode di `bad_data.csv` → NaN. Outage harian (energi < 1% potensi clear-sky) → NaN. Disimpan dua versi: `target_cf.npy` (asli, untuk loss/metrik) dan `target_cf_filled.npy` (celah diisi, hanya untuk input look-back). |
| **4. `past`** | `past.npy` `[P, K, 8]` dalam satuan asli; kecepatan angin dari u/v; NaN tersisa (±0,003%) diinterpolasi. |
| **5. `future`** | **De-averaging** GFS (DSWRF dan awan adalah rata-rata sejak reset 6 jam): `x(h) = (h − h0)·avg(h) − (h − 1 − h0)·avg(h − 1)`. Konversi hujan ke mm/jam, angin dari u/v, clip ke rentang fisik. **Anti-kebocoran:** untuk origin `t0` dipakai run terbaru dengan `init_time ≤ t0 − 5 jam`, yaitu run 18Z hari sebelumnya (lead 7–30 jam); mundur maksimal 2 run bila hilang. |
| **6. `windows`** | Window `(sistem, hari)` valid jika data hilang ≤ 10% di look-back, ≤ 25% di horizon, dan ramalan GFS ada. Split (lihat [skema testing](#skema-testing-dan-metrik)). Statistik normalisasi **hanya dari periode train dan sistem train**; hujan diberi `log1p`; variabel GFS yang sepadan dengan variabel past memakai konstanta yang sama. Target dinormalisasi per window oleh RevIN di dalam model. |
| **7. `diagnostics`** | Korelasi target–radiasi pada lag −2…+2 jam (lag terbaik harus 0; hasil run penuh: 0, r = 0,845). Korelasi radiasi GFS–ECMWF sebelum/sesudah de-averaging (0,867 → 0,924). Ketersediaan target per bulan. |

---

## Arsitektur model

Kode: [pipelines/model/](pipelines/model/).

<p align="center">
  <img src="docs/figures/architecture_detail.svg" alt="Arsitektur per stage" width="100%">
</p>

| Stage | Isi | File |
|---|---|---|
| 1. Input & normalisasi | RevIN untuk target look-back (ε = 0,01); exogen distandarkan global saat preprocessing | `layers.py` |
| 2. Boundary predictor | CNN 1-D (kernel 5, dilasi 1 dan 2) terpisah untuk target dan exogen; cross-attention berjendela pita \|t − t′\| ≤ 12 dari target ke exogen dengan gate; density head diinisialisasi nol | `boundary.py` |
| 3. Batas monoton | densitas `d = a + softplus(u)`, batas = kuantil kumulatif densitas (bentuk tertutup via `searchsorted`); panjang patch dijamin dalam [6, 24] jam untuk a = 1, N = 14 | `partition.py` |
| 4. Resampling & fusi exogen | area-preserving resampling setiap patch ke P_r = 12 titik; embedding target + variable selection softmax atas past exogenous + gated fusion; encoding durasi patch, posisi, dan fase harian | `partition.py`, `fusion.py` |
| 5. Encoder | 2 layer Transformer pre-LN (D = 64, H = 4, F = 128) atas 14 token patch + token seri (embedding ID rank 16 + atribut statis) | `layers.py`, `adaptive_patchtst.py` |
| 6. Horizon decoder | 4 query horizon dari future-known GFS + fitur waktu; 1 layer decoder (self-attention + cross-attention ke memori encoder); head linear → 6 jam × 3 kuantil; RevIN inverse; softplus; dikali mask siang | `adaptive_patchtst.py` |

**Head kuantil.** Median diprediksi langsung; kuantil 2,5% dan 97,5% = median ∓ Σ softplus(offset),
sehingga kuantil tidak pernah saling silang. Setelah RevIN inverse dan batasan non-negatif ketiganya
diurutkan ulang.

**Jumlah parameter.** Backbone 169.621 parameter, ditambah tabel embedding ID (S + 1) × 16 (±0,26 juta
untuk ±16 ribu sistem train). Data train berisi ±3 × 10⁸ jam berlabel, jauh di atas 100 jam per parameter.
Angka pasti tercatat di `models/<run>/model_card.json`.

**Selftest** (`python main.py selftest`) memeriksa secara numerik: u konstan menghasilkan partisi PatchTST;
batas monoton dan panjang patch dalam rentang terjamin; batas KL; Jacobian autograd sama dengan bentuk
tertutup dan |∂e/∂u| ≤ 1/(4a); resampling eksak pada partisi seragam dan konservasi massa; decoder invarian
terhadap urutan slot; model lengkap menghasilkan kuantil terurut, non-negatif, 0 saat malam, gradien
terhingga yang mencapai boundary head; dan ablasi `adaptive=False` berjalan.

---

## Skema training

Kode: [pipelines/training/](pipelines/training/).

1. **Data di GPU.** Semua array distandarkan lalu disimpan sebagai float16 di memori GPU (±3,9 GB,
   batas `TRAIN.gpu_data_budget_gb` = 5). Batch dibentuk langsung di GPU dari indeks `(sistem, hari)`. Jika
   tidak muat, data otomatis disimpan di RAM (lebih lambat).
2. **Sampel per epoch.** Dari ±10,3 juta window train, setiap epoch mengambil **250.000 window acak**
   (`TRAIN.samples_per_epoch`), batch 512.
3. **Input per window:** target look-back terisi (168), past exogenous (168 × 8), GFS (24 × 6), fitur waktu
   masa lalu dan masa depan (168 × 6, 24 × 6), mask siang (24), ID sistem, atribut statis (7).
4. **Loss:** `ℒ = ℒ_pinball + λ₁·TV(u) + λ₂·KL(p̄ ‖ Uniform)`, dengan λ₁ = λ₂ = 10⁻³. Pinball loss untuk
   kuantil 0,025/0,5/0,975 hanya pada jam yang teramati; jam malam berbobot 0,1. TV menghaluskan logit
   densitas batas; KL mencegah densitas runtuh.
5. **Optimizer:** AdamW, lr 10⁻³, weight decay 10⁻² (tidak untuk bias, LayerNorm, embedding, dan boundary
   head), warmup linear 3% lalu cosine ke 5% lr, gradient clipping 1,0, bf16 autocast (Stage 3–4 dan output
   dalam fp32).
6. **ID dropout 10%:** sebagian ID diganti token "unknown", sehingga model juga bisa memprediksi sistem
   holdout tanpa identitas.
7. **Early stopping:** pinball loss pada 100.000 window validasi tetap setiap epoch; `best.pt` disimpan
   saat membaik; berhenti setelah 6 epoch tanpa perbaikan atau 40 epoch. `last.pt` disimpan setiap epoch
   untuk `--resume`.
8. **Kalibrasi:** `best.pt` dikalibrasi dengan CQR pada split `calib` → `models/<run>/conformal.json`.
9. **Catatan run:** `outputs/training/<run>/history.csv` (loss, val MAE, lr, std panjang patch per epoch),
   `summary.json`, `config_snapshot.json`, `logs/`.

Val loss terbaik biasanya tercapai di epoch 1–3. Window antar-sistem pada hari yang sama berbagi cuaca,
sehingga informasi baru dari data train cepat habis; training lebih lama hanya mempersempit kuantil ekor
pada periode train. Early stopping menangani hal ini.

---

## Skema testing dan metrik

### Pembagian data: waktu × lokasi

Window masuk ke sebuah split hanya jika **seluruh** look-back dan horizon-nya berada di periode split itu,
sehingga ada jeda alami 7 hari di setiap batas.

| | Train<br>2021-05-01 – 2023-12-31 | Validasi<br>2024-01-01 – 2024-06-30 | Test<br>2024-07-01 – 2025-04-30 |
|---|---|---|---|
| **Sistem train (±85%)** | `train` | `val` (hari ganjil) → early stopping<br>`calib` (hari genap) → kalibrasi CQR | **`test_seen`** |
| **Sistem holdout (±15%, blok spasial)** | − | − | **`test_holdout`** (cold-start) |

- **`test_seen`**: sistem yang dikenal, periode yang belum pernah dilihat (skenario operasional).
- **`test_holdout`**: lokasi baru tanpa embedding ID (skenario titik PLTS baru).
- Periode test 10 bulan mencakup semua musim.
- `val` dan `calib` diambil dari periode yang sama dengan hari berselang-seling, sehingga data early
  stopping tidak dipakai ulang untuk kalibrasi.

### Metrik

Hanya pada **jam siang yang targetnya teramati** (jam malam selalu 0 dan akan membuat error tampak kecil).

| Metrik | Definisi | Satuan |
|---|---|---|
| MAE, RMSE | error median (q50) terhadap aktual | cf dan kW (cf × kWp) |
| MBE | rata-rata (forecast − aktual); positif = overforecast | cf |
| Skill | 1 − error model / error persistence 24 jam | − (> 0 = mengalahkan persistence) |
| PICP | fraksi aktual di dalam interval 95% | target ≈ 0,95 |
| MPIW | lebar rata-rata interval | cf |
| Winkler | lebar + (2/α)·jarak aktual ke interval bila di luar | cf (lebih kecil lebih baik) |

Persistence 24 jam: forecast hari `d` = aktual pada jam yang sama di hari `d − 1`. Metrik dilaporkan per
kelompok (`metrics_summary.json`), per langkah horizon (`metrics_by_horizon.csv`), dan per bulan
(`metrics_by_month.csv`).

---

## Interval prediksi 95% (CQR)

*Conformalized quantile regression* (Romano dkk., 2019), dikalibrasi per langkah horizon:

1. Model menghasilkan `q̂_lo = q2.5` dan `q̂_hi = q97.5`.
2. Pada split `calib` (maksimum 300 ribu window), skor `E = max(q̂_lo − y, y − q̂_hi)` per jam siang.
3. Per langkah horizon `h`, `Q̂_h` = kuantil ke-⌈(n+1)(1−α)⌉/n dari skor, α = 0,05.
4. Interval siang = `[max(0, q̂_lo − Q̂_h), q̂_hi + Q̂_h]`; malam = `[0, 0]`.

Lebarnya adaptif (sempit saat cerah, lebar saat berawan). Cakupan ≈ 95% berlaku rata-rata dan dengan
asumsi periode kalibrasi dan test bisa dipertukarkan (lihat [keterbatasan](#keterbatasan)). Model titik
(PatchTST dkk.) memakai split conformal `ŷ ± Q_h` dengan kode yang sama.

---

## Output forecasting dan visualisasi

**`python main.py evaluate`** → `outputs/forecasting/<run>/`

| File | Isi |
|---|---|
| `metrics_summary.json` | semua metrik untuk `test_seen` dan `test_holdout` + info kalibrasi |
| `metrics_by_horizon.csv`, `metrics_by_month.csv` | metrik per jam horizon / per bulan |
| `forecasts_sample_<split>.parquet` | forecast lengkap (median, lo95, hi95, aktual, persistence) untuk 200 sistem sampel |
| `examples_<split>.npz` | contoh window cerah, campuran, berawan |
| `interpretability.json` | bobot variable selection, densitas resolusi per jam look-back, distribusi panjang patch |

**`python main.py forecast --ss-id <ID> --date <YYYY-MM-DD>`** → `outputs/forecasting/<run>/single/`:
CSV (waktu, forecast kW, batas 95%, aktual, persistence) dan grafik. `ss_id` harus sistem yang lolos
seleksi (`outputs/preprocessing/data/systems.parquet`).

**`python main.py visualize`** → `outputs/visualization/<run>/`

| Grafik | Isi |
|---|---|
| `01_data_overview.png` | lokasi sistem (train vs holdout) dan ketersediaan target per bulan |
| `02_preprocessing_checks.png` | uji lag keselarasan waktu dan efek de-averaging GFS |
| `03_training_curves.png` | loss train/val, MAE validasi, learning rate, std panjang patch |
| `04_forecast_examples_<split>.png` | contoh forecast 24 jam dan interval 95% |
| `05_adaptive_patches.png` | batas patch hasil belajar vs seragam |
| `06_resolution_density.png` | densitas resolusi per jam look-back dan histogram panjang patch |
| `07_variable_importance.png` | kepentingan past exogenous |
| `08_error_by_horizon.png` | MAE model vs persistence dan cakupan per jam horizon |
| `09_scatter.png` | forecast vs aktual (hexbin) |
| `10_monthly_metrics.png` | MAE dan cakupan per bulan |

---

## Log dan lokasi output

Setiap pipeline menulis log ke konsol dan ke file bertanda waktu (`<pipeline>_YYYYMMDD_HHMMSS.log`, UTF-8).

| Pipeline | Log | Output |
|---|---|---|
| preprocessing | `outputs/preprocessing/logs/` | `outputs/preprocessing/data/`, `reports/` |
| training | `outputs/training/<run>/logs/` | `outputs/training/<run>/` + `models/<run>/` |
| forecasting | `outputs/forecasting/<run>/logs/` | `outputs/forecasting/<run>/` |
| visualisasi | `outputs/visualization/<run>/logs/` | `outputs/visualization/<run>/` |
| perbandingan, benchmark, DM, paper | `outputs/comparison/logs/` | `outputs/comparison/` |
| EDA | `outputs/eda/logs/` | `outputs/eda/` |
| setup kode pembanding | `outputs/baselines_setup/logs/` | `third_party/<repo>/` |

Konfigurasi yang dipakai, termasuk override `--set`, disimpan sebagai `config_snapshot.json`, sehingga
setiap hasil bisa direproduksi.

---

## Konfigurasi

Semua parameter ada di [config.py](config.py):

| Bagian | Isi utama |
|---|---|
| `DATA` | periode data dan tanggal split |
| `WINDOW` | look-back L = 168, horizon T = 24, jam origin 00 UTC |
| `PREPROCESS` | seleksi sistem, holdout spasial, QC, pengisian celah, variabel exogen, aturan run GFS, validitas window |
| `MODEL` | hiperparameter arsitektur (N, P_r, a, D, F, H, layer, P_out, kuantil) + saklar ablasi |
| `TRAIN` | batch, epoch, sampel per epoch, optimizer, λ, ID dropout, AMP, lokasi data |
| `CALIBRATION` | α = 0,05, jumlah window kalibrasi |
| `FORECAST`, `VIZ` | batch inferensi, jumlah sampel/contoh, dpi |
| `BENCHMARK` | subset window test bersama dan lag HAC untuk uji DM |
| `BASELINE_TRAIN`, `BASELINES` | anggaran dan hiperparameter setiap model pembanding |

Folder data dan output bisa dialihkan dengan variabel lingkungan `FPADL_RAW_DIR`, `FPADL_OUTPUT_DIR`,
`FPADL_MODELS_DIR`.

---

## Ablasi

Setiap varian memakai `--run-name` sendiri; preprocessing tidak perlu diulang.

| Run | Override | MAE seen | Δ MAE | Winkler seen |
|---|---|---|---|---|
| `adaptive_patchtst` (penuh) | − | 0,0540 | − | 0,330 |
| `abl_uniform` | `--set MODEL.adaptive=False` | 0,0549 | +1,6% | 0,338 |
| `abl_no_future` | `--set MODEL.use_future_exog=False` | 0,0762 | **+41,1%*** | 0,408 |
| `abl_no_past` | `--set MODEL.use_past_exog=False` | 0,0540 | −0,1% | 0,319 |
| `abl_no_id` | `--set MODEL.use_series_id=False` | 0,0539 | −0,2% | 0,322 |
| `abl_target_only` | `--set MODEL.use_past_exog=False --set MODEL.use_future_exog=False` | 0,0771 | **+42,8%*** | 0,384 |
| `abl_pr4_uniform` | `--set MODEL.resample_points=4 --set MODEL.adaptive=False` | 0,0544 | +0,8% | 0,328 |
| `abl_pr4_adaptive` | `--set MODEL.resample_points=4` | 0,0541 | +0,2% | 0,329 |

\* signifikan pada uji DM (Holm). Hanya penghapusan input GFS yang mengubah MAE secara signifikan.

```powershell
python main.py train    --run-name abl_uniform --set MODEL.adaptive=False
python main.py evaluate --run-name abl_uniform
```

Ablasi terpenting untuk klaim riset adalah **penuh vs `abl_uniform`**: mekanisme exogen identik, jadi
selisihnya adalah kontribusi murni batas patch yang dipelajari. Varian lain yang tersedia:
`--set TRAIN.boundary_lr_mult=10`, `--set MODEL.resample_points=6`, atau model kecil
`--set MODEL.d_model=32 --set MODEL.d_ff=64 --set MODEL.d_boundary=16`.

---

## Model pembanding

Setiap model dilatih dan dievaluasi **satu per satu** dengan perintahnya sendiri, memakai output
preprocessing, window, split, kalibrasi interval, dan metrik yang sama dengan model usulan. Arsitektur dan
hiperparameter mengikuti paper atau kode resmi masing-masing.

| `--model` | Paper | Kode | Input | Output | Parameter* |
|---|---|---|---|---|---|
| `patchtst` | Nie dkk., ICLR 2023 | resmi `yuqinie98/PatchTST` @ `204c21e` | target | titik | 466.843 |
| `timexer` | Wang dkk., NeurIPS 2024 | resmi `thuml/TimeXer` @ `7601190` | target + past + waktu | titik | 8.087.576 |
| `timemosaic` | Ding dkk., AAAI 2026 | resmi `BenchCouncil/TimeMosaic` @ `214423b` | target | titik | 9.835.293 |
| `entrope` | Abeywickrama dkk., 2025 | resmi `Sachithx/EntroPE` @ `6c2e578` | target | titik | 230.826 (+ model entropi 13.008) |
| `wavelet` | Alsree dkk., 2026 | **implementasi ulang dari paper** (repo resmi belum berisi kode) | target | titik | 14.856.762 |
| `lstm` | Hochreiter & Schmidhuber, 1997 | implementasi sendiri (`adapters/rnn.py`) | sama dengan usulan | kuantil | 423.811 + 16/sistem |
| `gru` | Cho dkk., 2014 | implementasi sendiri (`adapters/rnn.py`) | sama dengan usulan | kuantil | 314.883 + 16/sistem |
| `tft` | Lim dkk., IJF 2021 | blok Time-Series-Library, input sesuai paper | sama dengan usulan | kuantil | 7.012.428 + 160/sistem |

\* L = 168, T = 24. TFT tersedia di kode tetapi tidak dipakai di hasil di atas.

### Cara menjalankan

```powershell
python main.py baselines-setup              # sekali: clone kode resmi ke third_party/ pada commit terkunci

python main.py train     --model gru        # satu model per perintah
python main.py evaluate  --model gru
python main.py visualize --model gru

# TimeMosaic: setelah train selesai
python main.py bn-recal  --model timemosaic # membuat run timemosaic_bnrecal dari checkpoint yang sama
python main.py evaluate  --run-name timemosaic_bnrecal

python main.py compare                      # tabel semua run yang sudah dievaluasi
```

Kode resmi tidak disalin ke repository karena beberapa repo tidak mencantumkan lisensi. `baselines-setup`
meng-clone repo ke `third_party/` (di-.gitignore) pada commit terkunci, dan adapter meng-import kelas
modelnya apa adanya. Setup memberi peringatan bila folder itu diubah.

### Protokol perbandingan

**Sama untuk semua model:** data, window (L = 168, T = 24, origin 00 UTC), split; anggaran training (batch
512, 250 ribu window acak per epoch, maksimum 40 epoch, early stopping patience 6 pada subset validasi yang
sama); output × mask siang dan dipotong ≥ 0; interval 95% dikalibrasi pada `calib` (CQR untuk model
kuantil, split conformal untuk model titik); metrik dan persistence.

**Mengikuti paper/kode resmi:** arsitektur, hiperparameter, loss, optimizer, lr, jadwal lr, gradient
clipping (rincian di `config.py` bagian `BASELINES`). Target distandarkan global seperti `StandardScaler`
di pipeline resmi.

**Penyesuaian yang tidak bisa dihindari** (dilaporkan di paper):
- Batch 512 (paper memakai 4–64; pada model channel-independent batch efektif paper = batch × kanal).
- TimeMosaic dan TFT memakai akumulasi gradien (micro-batch 256 dan 128) agar muat di VRAM 8 GB.
- TimeMosaic: `patch_len_list` [8, 12, 24] karena L = 168 tidak habis dibagi 32.
- EntroPE: model entropi dilatih ulang pada target UK PV dengan prosedur resmi; rentang kuantisasi dari
  `find_quant_range` resmi; `local_attention_window_len` = 168.
- TimeXer: hanya past exogenous, sesuai paper; ramalan GFS tidak masuk.
- LSTM/GRU: seq2seq standar; atribut statis + embedding ID → state awal encoder; encoder per jam look-back
  (target + past + waktu); decoder non-autoregresif per jam horizon (GFS + waktu); 2 layer, hidden 128,
  dropout 0,1, Adam 10⁻³.
- Wavelet-Energy (implementasi ulang): ekstensi batas sirkular pada DWT db8 (J = 3), urutan token skala
  kasar → halus untuk mask kausal, proyeksi per pita, positional embedding dipelajari, RevIN affine. Ganti
  adapter ini begitu kode resmi dirilis.

<a id="timemosaic-dua-baris"></a>
### TimeMosaic: dua baris

Dengan kode dan evaluasi resmi, error validasi TimeMosaic jauh lebih besar daripada error training-nya.
Diagnosis pada checkpoint yang sama menunjukkan penyebabnya adalah **variance shift dropout–BatchNorm**
(Li dkk., CVPR 2019): encoder diakhiri BatchNorm yang menerima fitur setelah dropout, sehingga running
statistics dari training tidak cocok saat evaluasi.

| Mode pada checkpoint yang sama (uji kecil) | MAE validasi siang (cf) |
|---|---|
| evaluasi resmi (`model.eval()`) | 0,186 |
| mode train, dropout dimatikan | 0,087 |
| `eval()` + running statistics BatchNorm diestimasi ulang | 0,087 |

Karena itu TimeMosaic dilaporkan dua kali: **`timemosaic`** (resmi, tanpa perubahan) dan
**`timemosaic_bnrecal`** (bobot sama; running mean/var BatchNorm dihitung ulang pada 100 ribu window train
dengan dropout mati, lalu dikalibrasi conformal ulang, tanpa training tambahan).

### Waktu per epoch (RTX 3050, 250 ribu window, data di GPU)

| Model | Detik per epoch | Epoch sampai berhenti (terbaik) |
|---|---|---|
| Model usulan | ±17 | 8 (2) |
| LSTM / GRU | ±12 | 9–10 (3–4) |
| PatchTST | ±11 | 11 (5) |
| TimeXer | ±36 | 7 (1) |
| EntroPE | ±85 (+ tahap 1 model entropi) | 7 (1) |
| Wavelet-Energy | ±103 | 7 (1) |
| TimeMosaic | ±336 | 12 (6) |

---

## Pipeline paper: EDA, benchmark bersama, uji DM

Jalankan setelah semua run di-`train` dan di-`evaluate`, satu job GPU per waktu:

```powershell
python main.py eda                                   # 1. EDA dataset (CPU, ±2 menit)
foreach ($r in "adaptive_patchtst","gru","lstm","timexer","patchtst","entrope","wavelet",
               "timemosaic","timemosaic_bnrecal","abl_uniform","abl_no_future","abl_no_past",
               "abl_no_id","abl_target_only","abl_pr4_adaptive","abl_pr4_uniform") {
    python main.py benchmark --run-name $r           # 2. per run (±0,5 menit; TimeMosaic ±6 menit)
}
python main.py significance                          # 3. uji Diebold-Mariano (CPU, detik)
python main.py paper-figures                         # 4. grafik + tabel LaTeX (CPU, ±15 detik)
```

1. **`eda`** → `outputs/eda/`: peta dan atribut sistem, struktur diurnal/musiman target, hubungan iradiansi
   ECMWF (past) dan GFS (future) dengan output, dan `roughness.json` (profil kekasaran look-back dan rasio
   gain alokasi resolusi optimal vs seragam).
2. **`benchmark`** → `outputs/comparison/benchmark/<run>.npz`: semua model pada **window test yang sama**
   (seluruh test_holdout + sampel tetap 500.000 window test_seen). Berisi loss per hari, per jam horizon,
   per kelas langit (mendung/campuran/cerah dari indeks kecerahan teramati), per sistem, dan empat window
   contoh. Persistence ikut dihitung.
3. **`significance`** → `outputs/comparison/significance/`: uji Diebold–Mariano pada **loss harian**
   (rata-rata semua sistem per hari, n = 259), karena error antar-sistem pada hari yang sama sangat
   berkorelasi. Varians Newey–West (Bartlett, lag ⌊4(n/100)^(2/9)⌋), koreksi Harvey–Leybourne–Newbold,
   distribusi t(n−1), koreksi Holm. Loss: MAE, MSE, pinball, Winkler.
4. **`paper-figures`** → `outputs/comparison/figures/` (PDF + PNG) dan `outputs/comparison/tables/`: MAE per
   jam horizon, skill per kelas langit, MAE bulanan, interval, distribusi per sistem, heatmap DM, analisis
   batas patch, dinamika training, ablasi, parameter vs akurasi, dan baris tabel LaTeX.

Naskah paper (folder lokal `paper/`) memuat grafik dan tabel ini langsung; setelah hasil berubah, salin
ulang file dari `outputs/comparison/` dan `outputs/eda/` lalu kompilasi ulang.

---

## Keterbatasan

- **Satu seed per model.** Selisih antara model usulan, GRU, dan LSTM tidak signifikan; beberapa seed
  diperlukan untuk menyatakan peringkat yang stabil.
- **Batas patch hampir seragam** pada data ini. Std panjang patch tercatat di `history.csv` dan
  `06_resolution_density.png`.
- **Asumsi CQR.** Kalibrasi memakai Januari–Juni 2024, test Juli 2024–April 2025. Cakupan rata-rata model
  usulan 0,94, tetapi Desember hanya 0,79: saat matahari sangat rendah outputnya kecil dan sering terganggu
  salju atau embun beku, kondisi yang jarang ada di periode kalibrasi. Perbaikan yang bisa dicoba: CQR
  bersyarat (Mondrian) per kelompok elevasi matahari atau GHI clear-sky.
- **Exogen berupa produk model, bukan pengukuran lokal:** analisis ECMWF 9 km dan ramalan GFS 25 km (tanpa
  awan rendah); koordinat UK PV dibulatkan ±1 km.
- **Data sumber:** Desember 2022 hampir kosong, April 2025 parsial.
- **Perbedaan dengan kajian teoretis:** output head berupa kuantil dengan pinball loss (bukan titik dengan
  Huber), dan weight decay tidak diterapkan pada boundary head.
- **Satu origin per hari (00 UTC).** Untuk origin lain ubah `WINDOW.origin_hour_utc` lalu ulangi
  preprocessing; aturan run GFS menyesuaikan otomatis.

---

## Troubleshooting

| Masalah | Solusi |
|---|---|
| `torch.cuda.is_available()` = False | Perbarui driver NVIDIA (harus mendukung CUDA 13.0); pastikan `pip show torch` menunjukkan `+cu130` |
| `... was blocked by your organization's Device Guard policy` | Panggil lewat `python.exe -m <modul>`; jangan naikkan versi paket yang dikunci |
| GPU kehabisan memori | `--set TRAIN.batch_size=256`, atau data di RAM: `--set TRAIN.data_device=cpu` |
| Log training menulis "data di cpu" padahal GPU cukup | `--set TRAIN.gpu_data_budget_gb=6` |
| Training terputus | `python main.py train --resume` (jadwal lr ikut dilanjutkan) |
| Mengulang satu langkah preprocessing | `python main.py preprocess --only windows diagnostics --overwrite` |
| `forecast` gagal: ss_id tidak ada | Sistem tidak lolos seleksi; pilih ID dari `outputs/preprocessing/data/systems.parquet` |
| `Kode resmi ... belum ada di third_party` | `python main.py baselines-setup` (butuh `git` dan internet) |
| `Modul 'layers' dari repo lain sudah ter-import` | Jalankan satu model pembanding per proses |
| Training tiba-tiba 5–10 kali lebih lambat | VRAM penuh dan meluber ke RAM, biasanya karena dua job GPU bersamaan |
| Model pembanding kehabisan memori GPU | Perkecil micro-batch, mis. `--set BASELINES.timemosaic.micro_batch=128` |
| Karakter `°` tampil aneh di konsol | Hanya tampilan konsol cp1252; file log tetap UTF-8 |

---

## Atribusi, sitasi, dan lisensi

**Data.** Wajib dicantumkan saat memakai data ini: "Contains UK PV data from Open Climate Fix / Sheffield
Solar (CC BY 4.0); weather data by Open-Meteo.com, ECMWF IFS (CC BY 4.0); NOAA GFS forecasts processed by
dynamical.org (CC BY 4.0)."

**Kode pihak ketiga.** Kode resmi model pembanding tidak didistribusikan di repository ini; ia di-clone ke
`third_party/` dan tunduk pada lisensi masing-masing repo.

**Sitasi.** Naskah sedang disiapkan:

```bibtex
@unpublished{fpadl2026,
  title  = {Learnable Patch Boundaries for Day-Ahead Photovoltaic Forecasting:
            An Exogenous-Aware Transformer and a Large-Scale Empirical Evaluation},
  author = {<Penulis>},
  note   = {Manuscript in preparation},
  year   = {2026}
}
```

**Lisensi.** Belum ditentukan. Tambahkan file `LICENSE` sebelum repository dibuat publik.
