# get-datasets: UK PV + exogenous (past & future-known)

Pipeline ini mengunduh dataset **UK PV** (puluhan ribu sistem PV atap di Britania Raya) beserta
variabel cuaca **past** dan **future-known** untuk setiap sistem. Variabel cuaca diambil
berdasarkan koordinat sistem. Hasilnya disimpan di `../datasets/uk_pv/` dalam struktur yang siap
dibaca model, tetapi **masih mentah**: tanpa normalisasi, tanpa imputasi, tanpa pembuangan outlier.

## 1. Dataset dan sumbernya

| Komponen | Isi | Sumber | Akses / lisensi |
|---|---|---|---|
| **Target** | energi PV per 30 menit per sistem (Wh), + metadata sistem (koordinat ±1 km, kWp, tilt, orientasi) | [UK PV, Open Climate Fix / Sheffield Solar](https://huggingface.co/datasets/openclimatefix/uk_pv) di Hugging Face | gratis, CC BY 4.0, **gated** (perlu akun dan persetujuan sekali, lihat langkah 2.2) |
| **Past exogenous** | cuaca analisis per jam: GHI, radiasi langsung, awan total & rendah, suhu, titik embun, hujan, angin u/v 10 m | ECMWF IFS 9 km, dari [Open-Meteo Open Data di AWS](https://registry.opendata.aws/open-meteo/) | gratis, CC BY 4.0, tanpa akun, tanpa kuota |
| **Future-known** | ramalan cuaca asli: radiasi (DSWRF), awan total, suhu, RH, angin u/v 10 m, hujan; 4 run per hari, lead 0–48 jam | NOAA GFS 0.25°, dari [dynamical.org](https://dynamical.org) (Zarr) | gratis, CC BY 4.0, tanpa akun, tanpa kuota |

**Periode: 2021-05-01 s.d. 2025-04-30 (UTC).** Ini adalah irisan ketiga sumber: arsip GFS
dynamical.org mulai 2021-05-01, dan UK PV berakhir April 2025 (bulan April 2025 hanya berisi
beberapa hari).

Mengapa sumber-sumber ini:
- Past exogenous dibaca **sebagian** dari file global Open-Meteo (±360 GB per variabel) lewat
  HTTP Range, hanya titik grid di dekat sistem PV. Nilainya sudah dicek **identik** dengan
  Open-Meteo API.
- Future-known adalah **ramalan yang benar-benar terbit sebelum waktunya** (bukan cuaca aktual),
  sehingga tidak ada kebocoran informasi. Nilainya sudah dicek identik dengan Zarr sumber.
- Untuk sistem di pesisir, titik grid ECMWF yang dipilih adalah **titik darat terdekat** (≤ 15 km),
  sama seperti perilaku bawaan Open-Meteo API.

## 2. Persiapan (sekali saja)

### 2.1 Lingkungan Python
Dari **root project** (`fp-adl/`), di PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` hanya satu, di root project. Beberapa versi dipin karena versi terbaru
diblokir oleh Windows Application Control di laptop ini (penjelasan di file itu).

### 2.2 Akses UK PV di Hugging Face
1. Buat akun gratis di https://huggingface.co.
2. Buka https://huggingface.co/datasets/openclimatefix/uk_pv, lalu klik
   **"Agree and access repository"**. Username dan email Anda dibagikan ke Open Climate Fix.
3. Buat token tipe **Read** di https://huggingface.co/settings/tokens.
4. Di terminal (dari root project):
   `.venv\Scripts\python.exe -c "from huggingface_hub import login; login()"`,
   lalu tempel token (tidak tampil saat diketik) dan jawab `n` untuk git credential. Token disimpan di komputer Anda.
   Jangan pakai `hf.exe`: di laptop dengan Device Guard / Application Control, file `.exe` di dalam `.venv` diblokir.
   Alternatifnya, set variabel lingkungan `HF_TOKEN`.

Jangan menulis token di file project.

## 3. Mengunduh semua data

Dari folder `get-datasets/` (venv aktif):

```powershell
cd get-datasets
python main.py all        # menjalankan kelima langkah berurutan
python main.py status     # melihat progres kapan saja
```

Atau per langkah:

| Perintah | Langkah | Keluaran di `datasets/uk_pv/` |
|---|---|---|
| `python main.py pv` | 1. unduh target UK PV + metadata asli | `target/pv_30min/`, `metadata/source/` |
| `python main.py metadata` | 2. pilih sistem, petakan ke titik grid cuaca | `metadata/systems.parquet`, `past_grid_points.parquet`, `future_grid_cells.parquet` |
| `python main.py past` | 3. past exogenous ECMWF IFS | `exogenous/past_ecmwf_ifs/` |
| `python main.py future` | 4. future-known GFS | `exogenous/future_gfs/` |
| `python main.py finalize` | 5. laporan cakupan, `MANIFEST.json`, kartu data `README.md` | `reports/`, `MANIFEST.json`, `README.md` |

Langkah 3 dan 4 tidak saling bergantung, jadi bisa dijalankan bersamaan di dua terminal.

**Bisa dilanjutkan.** Setiap bulan adalah satu unit pekerjaan. File ditulis secara atomik,
sehingga file yang ada selalu lengkap. Jika proses terhenti (koneksi putus, laptop mati),
jalankan ulang perintah yang sama: bulan yang sudah selesai dilewati. Gunakan `--overwrite`
untuk memproses ulang.

**Perkiraan durasi dan ukuran.** Durasi diukur dengan 20.000 sistem sintetis tersebar di Britania Raya,
jadi angka sebenarnya bergantung pada koneksi. Ukuran adalah hasil unduhan penuh yang sebenarnya
(periode 2021-05 s.d. 2025-04):

| Langkah | Durasi | Ukuran hasil |
|---|---|---|
| pv | ±10–30 menit (1,61 GB) | 1,6 GB |
| metadata | ±3–5 menit | < 10 MB |
| past | ±2–2,5 jam (±160 s per bulan × 48 bulan) | 0,29 GB |
| future | ±1–1,5 jam (±90 s per bulan × 48 bulan) | 0,82 GB |
| finalize | ±2–5 menit | < 5 MB |
| **Total** | **±3,5–4,5 jam** | **±2,6 GB** di `datasets/uk_pv/` |

### Opsi

| Opsi | Fungsi |
|---|---|
| `--start YYYY-MM-DD --end YYYY-MM-DD` | menimpa periode di `config.py` (misalnya untuk uji cepat) |
| `--overwrite` | memproses ulang walau file sudah ada |

Uji cepat tanpa mengganggu dataset utama: arahkan output ke folder lain lewat variabel lingkungan.

```powershell
$env:UKPV_DATASET_DIR = "C:\temp\uk_pv_test"
python main.py all --start 2023-06-01 --end 2023-06-07
Remove-Item Env:UKPV_DATASET_DIR
```

## 4. Hasil: `datasets/uk_pv/`

```
datasets/uk_pv/
├── README.md                     kartu data lengkap (dibuat otomatis): kolom, satuan, konvensi waktu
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
└── reports/                      cakupan per bulan dan per sistem (informasi, bukan preprocessing)
```

### Cara menggabungkan untuk model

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

Exogenous disimpan **per titik/sel grid**, bukan per sistem. Banyak sistem berbagi titik grid
yang sama, jadi cara ini jauh lebih hemat. Gabungkan lewat kunci di `systems.parquet`.

### Konvensi waktu (ringkas; detail di kartu data)
- **Target:** `generation_Wh` = energi selama 30 menit **sebelum** `datetime_GMT` (UTC).
- **Past:** radiasi = rata-rata `(t−1 jam, t]`; hujan = jumlah `(t−1 jam, t]`; lainnya sesaat di `t`.
- **Future:** `valid_time = init_time + lead_hours`. Radiasi dan awan GFS adalah rata-rata sejak
  reset 6-jaman terakhir (belum di-de-average). Rumus konversinya ada di kartu data.
- **Mencegah kebocoran:** untuk origin prediksi `t0`, pakai hanya run GFS dengan
  `init_time ≤ t0 − 5 jam` (jeda ketersediaan), dan past exogenous hanya sampai `t0`.

### Yang sengaja **tidak** dilakukan (dikerjakan oleh pipeline preprocessing di root, lihat `../README.md`)
- Normalisasi target dengan kWp, agregasi 30 menit → per jam, imputasi celah.
- Membuang periode di `metadata/source/bad_data.csv` atau outlier.
- De-averaging variabel GFS, konversi u/v → kecepatan angin, titik embun → RH.
- Fitur waktu (elevasi matahari, clear-sky): dihitung dari `systems.parquet` saat preprocessing.

## 5. Struktur kode

```
get-datasets/
├── README.md                 dokumen ini
├── config.py                 semua pengaturan: periode, variabel, sumber, jaringan
├── main.py                   CLI: all | pv | metadata | past | future | finalize | status
├── ukpv/
│   ├── common/
│   │   ├── layout.py         struktur folder dataset (satu-satunya tempat path didefinisikan)
│   │   ├── grids.py          pemetaan koordinat → grid ECMWF O1280 dan GFS 0.25°
│   │   ├── http.py           HTTP dengan retry, pembaca HTTP Range, listing S3
│   │   └── log.py            logging ke konsol dan logs/
│   ├── sources/              klien per sumber data
│   │   ├── ukpv_hf.py        Hugging Face (UK PV)
│   │   ├── openmeteo_ifs.py  arsip ECMWF IFS Open-Meteo (.om)
│   │   └── dynamical_gfs.py  GFS forecast dynamical.org (Zarr)
│   └── steps/                langkah pipeline
│       ├── s1_pv.py  s2_metadata.py  s3_past.py  s4_future.py  s5_finalize.py
│       └── datacard.py       teks kartu data datasets/uk_pv/README.md
├── cache/                    unduhan mentah Hugging Face (dibuat otomatis, boleh dihapus setelah selesai)
└── logs/                     log setiap langkah (dibuat otomatis)
```

Untuk menambah variabel, ubah daftar `PAST["variables"]` atau `FUTURE["variables"]` di
`config.py`, lalu jalankan langkah terkait dengan `--overwrite`. Nama variabel yang tersedia:
folder di `https://openmeteo.s3.amazonaws.com/index.html#data/ecmwf_ifs/` (past) dan
`zarr.json` dataset GFS dynamical.org (future).

File target di `datasets/` adalah *hardlink* ke file di `cache/`. Jika `cache/` dihapus, dataset
tetap utuh dan ruang disk dipakai satu kali saja.

## 6. Pemecahan masalah

| Gejala | Penyebab dan solusi |
|---|---|
| `Akses ke UK PV ditolak ... GatedRepoError` | Syarat dataset belum disetujui atau token belum ada; ikuti langkah 2.2. |
| `DLL load failed ... Application Control policy has blocked this file` | Paket versi baru diblokir Windows; pastikan versi sesuai `requirements.txt` (`pip install -r requirements.txt`). |
| `GET gagal ... ulang dalam ...` | Gangguan jaringan; pipeline mengulang otomatis. Jika tetap gagal, jalankan ulang perintahnya (dilanjutkan dari bulan terakhir). |
| `chunk_N.om ... tidak ada di bucket` | Open-Meteo menata ulang arsip. Jalankan ulang; bila tetap, laporkan dengan isi log. |
| NaN di future untuk lead 0 | Normal: variabel rata-rata GFS tidak punya nilai pada lead 0. |

## 7. Atribusi

Wajib dicantumkan saat memakai data ini:
"Contains UK PV data from Open Climate Fix / Sheffield Solar (CC BY 4.0); weather data by
Open-Meteo.com, ECMWF IFS (CC BY 4.0); NOAA GFS forecasts processed by dynamical.org (CC BY 4.0)."
