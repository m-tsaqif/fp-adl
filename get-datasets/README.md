# get-datasets: UK PV + past & future-known exogenous

Pengunduh data mentah untuk pipeline model di root repository. Pipeline ini mengambil dataset **UK PV**
(puluhan ribu sistem PV atap di Britania Raya) beserta cuaca **past** (analisis) dan **future-known**
(ramalan asli) untuk setiap sistem berdasarkan koordinatnya, lalu menyimpannya di `../datasets/uk_pv/`.

Hasilnya **mentah tetapi tertata**: struktur folder, kunci join, dan kartu data sudah siap dibaca model,
sedangkan normalisasi, imputasi, dan pembuangan outlier dikerjakan oleh
[pipeline preprocessing](../README.md#pipeline-preprocessing).

- **Gratis dan terbuka:** semua sumber berlisensi CC BY 4.0, tanpa kuota.
- **Tanpa kebocoran:** future-known adalah ramalan yang benar-benar terbit sebelum waktu prediksi.
- **Bisa dilanjutkan:** setiap bulan adalah satu unit kerja; proses yang terputus cukup dijalankan ulang.
- **Hemat:** exogen dibaca sebagian lewat HTTP Range dan disimpan per titik grid, bukan per sistem.

## Daftar isi

- [Mulai cepat](#mulai-cepat)
- [Dataset dan sumbernya](#dataset-dan-sumbernya)
- [Persiapan](#persiapan)
- [Mengunduh data](#mengunduh-data)
- [Struktur hasil](#struktur-hasil)
- [Menggabungkan data untuk model](#menggabungkan-data-untuk-model)
- [Struktur kode](#struktur-kode)
- [Troubleshooting](#troubleshooting)
- [Atribusi](#atribusi)

## Mulai cepat

```powershell
# dari root repository, setelah pip install -r requirements.txt dan login Hugging Face (lihat Persiapan)
cd get-datasets
..\.venv\Scripts\python.exe main.py all      # ±3,5–4,5 jam, ±2,6 GB
..\.venv\Scripts\python.exe main.py status   # progres kapan saja
```

## Dataset dan sumbernya

| Komponen | Isi | Sumber | Akses / lisensi |
|---|---|---|---|
| **Target** | energi PV per 30 menit per sistem (Wh) + metadata (koordinat ±1 km, kWp, tilt, orientasi) | [UK PV, Open Climate Fix / Sheffield Solar](https://huggingface.co/datasets/openclimatefix/uk_pv) (Hugging Face) | CC BY 4.0, **gated**: perlu akun gratis dan persetujuan sekali |
| **Past exogenous** | cuaca analisis per jam: GHI, radiasi langsung, awan total & rendah, suhu, titik embun, hujan, angin u/v 10 m | ECMWF IFS 9 km dari [Open-Meteo Open Data di AWS](https://registry.opendata.aws/open-meteo/) | CC BY 4.0, tanpa akun |
| **Future-known** | ramalan: radiasi (DSWRF), awan total, suhu, RH, angin u/v 10 m, hujan; 4 run/hari, lead 0–48 jam | NOAA GFS 0,25° dari [dynamical.org](https://dynamical.org) (Zarr) | CC BY 4.0, tanpa akun |

**Periode: 2021-05-01 s.d. 2025-04-30 (UTC)**, irisan ketiga sumber: arsip GFS dynamical.org mulai
2021-05-01 dan UK PV berakhir April 2025 (bulan terakhir hanya beberapa hari).

Validasi yang sudah dilakukan:
- Past exogenous yang dibaca sebagian dari file global Open-Meteo (±360 GB per variabel) **identik** dengan
  Open-Meteo API.
- Future-known **identik** dengan Zarr sumber.
- Untuk sistem di pesisir, titik grid ECMWF yang dipilih adalah **titik darat terdekat** (≤ 15 km), sama
  seperti perilaku bawaan Open-Meteo API.

## Persiapan

### 1. Lingkungan Python

`requirements.txt` hanya ada satu, di root repository:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Beberapa versi paket dikunci karena versi yang lebih baru diblokir oleh Windows Application Control
(alasannya tercatat di `requirements.txt`).

### 2. Akses UK PV di Hugging Face

1. Buat akun gratis di https://huggingface.co.
2. Buka https://huggingface.co/datasets/openclimatefix/uk_pv dan klik **"Agree and access repository"**.
   Username dan email Anda dibagikan ke Open Climate Fix.
3. Buat token tipe **Read** di https://huggingface.co/settings/tokens.
4. Login dari root repository, lalu tempel token (tidak tampil saat diketik) dan jawab `n` untuk git
   credential:

   ```powershell
   .venv\Scripts\python.exe -c "from huggingface_hub import login; login()"
   ```

   Token disimpan di profil pengguna, bukan di repository. Alternatifnya, set variabel lingkungan
   `HF_TOKEN` untuk sesi terminal itu saja.

> Jangan pakai `hf.exe` pada mesin dengan Device Guard / Application Control: file `.exe` di dalam
> `.venv` diblokir. **Jangan pernah menulis token di file project.**

## Mengunduh data

Dari folder `get-datasets/`:

```powershell
python main.py all        # kelima langkah berurutan
python main.py status     # progres
```

Atau per langkah:

| Perintah | Langkah | Keluaran di `datasets/uk_pv/` |
|---|---|---|
| `python main.py pv` | 1. target UK PV + metadata asli | `target/pv_30min/`, `metadata/source/` |
| `python main.py metadata` | 2. pilih sistem, petakan ke titik grid cuaca | `metadata/systems.parquet`, `past_grid_points.parquet`, `future_grid_cells.parquet` |
| `python main.py past` | 3. past exogenous ECMWF IFS | `exogenous/past_ecmwf_ifs/` |
| `python main.py future` | 4. future-known GFS | `exogenous/future_gfs/` |
| `python main.py finalize` | 5. laporan cakupan, `MANIFEST.json`, kartu data | `reports/`, `MANIFEST.json`, `README.md` |

Langkah 3 dan 4 tidak saling bergantung, jadi bisa dijalankan bersamaan di dua terminal.

**Bisa dilanjutkan.** File ditulis secara atomik, sehingga file yang ada selalu lengkap. Jika proses
terhenti, jalankan ulang perintah yang sama: bulan yang sudah selesai dilewati. `--overwrite` memproses
ulang.

### Durasi dan ukuran

Durasi diukur dengan 20.000 sistem sintetis dan bergantung pada koneksi; ukuran adalah hasil unduhan penuh
yang sebenarnya.

| Langkah | Durasi | Ukuran hasil |
|---|---|---|
| pv | ±10–30 menit | 1,6 GB |
| metadata | ±3–5 menit | < 10 MB |
| past | ±2–2,5 jam (±160 detik per bulan × 48 bulan) | 0,29 GB |
| future | ±1–1,5 jam (±90 detik per bulan × 48 bulan) | 0,82 GB |
| finalize | ±2–5 menit | < 5 MB |
| **Total** | **±3,5–4,5 jam** | **±2,6 GB** |

### Opsi

| Opsi | Fungsi |
|---|---|
| `--start YYYY-MM-DD --end YYYY-MM-DD` | menimpa periode di `config.py` |
| `--overwrite` | memproses ulang walau file sudah ada |

Uji cepat tanpa menyentuh dataset utama:

```powershell
$env:UKPV_DATASET_DIR = "C:\temp\uk_pv_test"
python main.py all --start 2023-06-01 --end 2023-06-07
Remove-Item Env:UKPV_DATASET_DIR
```

## Struktur hasil

```
datasets/uk_pv/
├── README.md                     kartu data lengkap (otomatis): kolom, satuan, konvensi waktu
├── MANIFEST.json                 daftar file, ukuran, jumlah baris, versi sumber, file yang belum ada
├── metadata/
│   ├── systems.parquet (+ .csv)  satu baris per sistem: atribut statis + kunci ke grid cuaca
│   ├── past_grid_points.parquet  titik ECMWF IFS yang dipakai (lat, lon, elevasi, darat/laut)
│   ├── future_grid_cells.parquet sel GFS yang dipakai
│   └── source/                   metadata.csv, bad_data.csv, README.md asli UK PV
├── target/pv_30min/year=YYYY/month=MM/data.parquet
├── exogenous/
│   ├── past_ecmwf_ifs/year=YYYY/month=MM/data.parquet
│   └── future_gfs/init_year=YYYY/init_month=MM/data.parquet
└── reports/                      cakupan per bulan dan per sistem
```

## Menggabungkan data untuk model

```
target (ss_id, datetime_GMT, generation_Wh)
  └─ metadata/systems.parquet : ss_id → past_point_id, future_cell_id, atribut statis
       ├─ exogenous/past_ecmwf_ifs : (past_point_id, time)            → past exogenous
       └─ exogenous/future_gfs     : (future_cell_id, init_time, lead) → future-known
```

```python
import pandas as pd

root = "../datasets/uk_pv"
systems = pd.read_parquet(f"{root}/metadata/systems.parquet")
s = systems.iloc[0]
y = pd.read_parquet(f"{root}/target/pv_30min", filters=[("ss_id", "==", s.ss_id)])
past = pd.read_parquet(f"{root}/exogenous/past_ecmwf_ifs", filters=[("past_point_id", "==", s.past_point_id)])
fut = pd.read_parquet(f"{root}/exogenous/future_gfs", filters=[("future_cell_id", "==", s.future_cell_id)])
```

Exogen disimpan **per titik/sel grid**, bukan per sistem, karena banyak sistem berbagi titik grid yang
sama. Gabungkan lewat kunci di `systems.parquet`.

### Konvensi waktu

Ringkasan; detail lengkap ada di kartu data `datasets/uk_pv/README.md`.

- **Target:** `generation_Wh` = energi selama 30 menit **sebelum** `datetime_GMT` (UTC).
- **Past:** radiasi = rata-rata `(t−1 jam, t]`; hujan = jumlah `(t−1 jam, t]`; lainnya sesaat di `t`.
- **Future:** `valid_time = init_time + lead_hours`. Radiasi dan awan GFS adalah rata-rata sejak reset
  6-jaman terakhir (belum di-de-average); rumus konversinya di kartu data. Lead 0 bernilai NaN untuk
  variabel rata-rata.
- **Mencegah kebocoran:** untuk origin prediksi `t0`, pakai hanya run GFS dengan `init_time ≤ t0 − 5 jam`
  dan past exogenous hanya sampai `t0`.

### Yang sengaja tidak dilakukan di sini

Dikerjakan oleh [pipeline preprocessing](../README.md#pipeline-preprocessing):
- normalisasi target dengan kWp, agregasi 30 menit → per jam, imputasi celah;
- membuang periode di `bad_data.csv` dan outlier;
- de-averaging GFS, konversi u/v → kecepatan angin;
- fitur waktu (elevasi matahari, clear-sky).

## Struktur kode

```
get-datasets/
├── README.md                 dokumen ini
├── config.py                 semua pengaturan: periode, variabel, sumber, jaringan
├── main.py                   CLI: all | pv | metadata | past | future | finalize | status
├── ukpv/
│   ├── common/
│   │   ├── layout.py         struktur folder dataset (satu-satunya tempat path didefinisikan)
│   │   ├── grids.py          pemetaan koordinat → grid ECMWF O1280 dan GFS 0,25°
│   │   ├── http.py           HTTP dengan retry, pembaca HTTP Range, listing S3
│   │   └── log.py            logging ke konsol dan logs/
│   ├── sources/              klien per sumber data
│   │   ├── ukpv_hf.py        Hugging Face (UK PV)
│   │   ├── openmeteo_ifs.py  arsip ECMWF IFS Open-Meteo (.om)
│   │   └── dynamical_gfs.py  GFS forecast dynamical.org (Zarr)
│   └── steps/                langkah pipeline
│       ├── s1_pv.py  s2_metadata.py  s3_past.py  s4_future.py  s5_finalize.py
│       └── datacard.py       teks kartu data datasets/uk_pv/README.md
├── cache/                    unduhan mentah Hugging Face (otomatis, tidak di-commit)
└── logs/                     log setiap langkah (otomatis, tidak di-commit)
```

**Menambah variabel:** ubah `PAST["variables"]` atau `FUTURE["variables"]` di `config.py`, lalu jalankan
langkah terkait dengan `--overwrite`. Nama variabel yang tersedia ada di
`https://openmeteo.s3.amazonaws.com/index.html#data/ecmwf_ifs/` (past) dan di `zarr.json` dataset GFS
dynamical.org (future).

File target di `datasets/` adalah *hardlink* ke file di `cache/`; jika `cache/` dihapus, dataset tetap utuh.

## Troubleshooting

| Gejala | Penyebab dan solusi |
|---|---|
| `Akses ke UK PV ditolak ... GatedRepoError` | Syarat dataset belum disetujui atau token belum ada; ikuti [Persiapan](#2-akses-uk-pv-di-hugging-face). |
| `DLL load failed ... Application Control policy has blocked this file` | Paket versi baru diblokir Windows; pasang ulang sesuai `requirements.txt`. |
| `GET gagal ... ulang dalam ...` | Gangguan jaringan; pipeline mengulang otomatis. Jika tetap gagal, jalankan ulang perintahnya. |
| `chunk_N.om ... tidak ada di bucket` | Open-Meteo menata ulang arsip. Jalankan ulang; bila tetap, periksa log di `logs/`. |
| NaN di future untuk lead 0 | Normal: variabel rata-rata GFS tidak punya nilai pada lead 0. |

## Atribusi

Wajib dicantumkan saat memakai data ini:

> Contains UK PV data from Open Climate Fix / Sheffield Solar (CC BY 4.0); weather data by
> Open-Meteo.com, ECMWF IFS (CC BY 4.0); NOAA GFS forecasts processed by dynamical.org (CC BY 4.0).
