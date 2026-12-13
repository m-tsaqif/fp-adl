"""Teks kartu data datasets/uk_pv/README.md (dibuat ulang setiap `finalize`)."""
from __future__ import annotations

import config as C

PAST_DESC = {
    "shortwave_radiation": ("W/m²", "GHI, rata-rata selama (t−1 jam, t]"),
    "direct_radiation": ("W/m²", "radiasi langsung pada bidang horizontal, rata-rata (t−1 jam, t]"),
    "cloud_cover": ("%", "tutupan awan total, sesaat pada t"),
    "cloud_cover_low": ("%", "tutupan awan rendah, sesaat pada t"),
    "temperature_2m": ("°C", "suhu udara 2 m, sesaat pada t"),
    "dew_point_2m": ("°C", "titik embun 2 m, sesaat pada t"),
    "precipitation": ("mm", "jumlah presipitasi selama (t−1 jam, t]"),
    "wind_u_component_10m": ("m/s", "komponen angin timur-barat 10 m, sesaat pada t"),
    "wind_v_component_10m": ("m/s", "komponen angin utara-selatan 10 m, sesaat pada t"),
}
FUTURE_DESC = {
    "downward_short_wave_radiation_flux_surface": ("W/m²", "radiasi gelombang pendek ke bawah (≈ GHI), "
                                                   "**rata-rata sejak reset 6-jaman terakhir** (lihat catatan)"),
    "total_cloud_cover_atmosphere": ("%", "tutupan awan total, **rata-rata sejak reset 6-jaman terakhir**"),
    "temperature_2m": ("°C", "suhu udara 2 m, sesaat pada valid_time"),
    "relative_humidity_2m": ("%", "kelembapan relatif 2 m, sesaat pada valid_time"),
    "wind_u_10m": ("m/s", "komponen angin timur-barat 10 m, sesaat"),
    "wind_v_10m": ("m/s", "komponen angin utara-selatan 10 m, sesaat"),
    "precipitation_surface": ("kg m⁻² s⁻¹ (= mm/s)", "laju presipitasi rata-rata sejak lead sebelumnya "
                                                    "(1 jam untuk lead ≤ 120)"),
}


def _table(rows: list[tuple[str, ...]], header: tuple[str, ...]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _schema_block(schemas: dict, name: str) -> str:
    if name not in schemas:
        return "_(belum dibuat)_"
    return _table([(f"`{c}`", t) for c, t in schemas[name]], ("kolom", "tipe"))


def render_datacard(man: dict, stats: dict, schemas: dict) -> str:
    k = C.UKPV
    size = {}
    for f in man["files"]:
        parts = f["path"].split("/")
        if len(parts) == 1:
            continue
        top = "/".join(parts[:2]) if len(parts) > 2 and parts[0] in ("target", "exogenous") else parts[0]
        size[top] = size.get(top, 0) + f["bytes"]
    size_rows = [(f"`{p}/`", f"{b / 1e9:.2f} GB" if b > 1e8 else f"{b / 1e6:.1f} MB")
                 for p, b in sorted(size.items())]
    missing = {kk: len(v) for kk, v in man["missing_files"].items()}
    past_rows = [(f"`{v}`",) + PAST_DESC.get(v, ("?", "")) for v in C.PAST["variables"]]
    fut_rows = [(f"`{v}`",) + FUTURE_DESC.get(v, ("?", "")) for v in C.FUTURE["variables"]]
    return f"""# UK PV + exogenous (past & future-known)

Dataset mentah (tanpa preprocessing) yang siap dipakai sebagai input model peramalan PV global:
satu target series per sistem PV, ditambah variabel cuaca **past** (analisis ECMWF IFS) dan
**future-known** (ramalan GFS asli) yang dipetakan dari koordinat setiap sistem.

Dibuat oleh `get-datasets/main.py` pada {man['created_utc']}. Jangan diedit manual; jalankan ulang
`python main.py finalize` untuk memperbarui file ini dan `MANIFEST.json`.

## Ringkasan

| | |
|---|---|
| Periode | {man['period']['start']} s.d. {man['period']['end_inclusive']} (UTC) |
| Sistem PV | {stats.get('systems', '?')} (dengan data di periode: {stats.get('systems_with_data', '?')}) |
| Observasi target (non-null) | {stats.get('target_obs', '?')} |
| Bulan past / future tersedia | {stats.get('past_months_present', '?')} / {stats.get('future_months_present', '?')} |
| Total ukuran | {man['total_bytes'] / 1e9:.2f} GB |
| File yang belum ada | {missing} |

{_table(size_rows, ("folder", "ukuran"))}

## Struktur folder

```
uk_pv/
├── README.md, MANIFEST.json
├── metadata/
│   ├── systems.parquet (+ .csv)     satu baris per sistem: atribut statis + pemetaan grid cuaca
│   ├── past_grid_points.parquet     titik ECMWF IFS O1280 yang dipakai
│   ├── future_grid_cells.parquet    sel GFS 0.25° yang dipakai
│   └── source/                      metadata.csv, bad_data.csv, README.md asli UK PV
├── target/pv_30min/year=YYYY/month=MM/data.parquet
├── exogenous/
│   ├── past_ecmwf_ifs/year=YYYY/month=MM/data.parquet
│   └── future_gfs/init_year=YYYY/init_month=MM/data.parquet
└── reports/                         cakupan per bulan (informasi saja)
```

## Cara menggabungkan

```
target (ss_id, datetime_GMT)
   └── metadata/systems.parquet: ss_id -> past_point_id, future_cell_id
          ├── exogenous/past_ecmwf_ifs   (past_point_id, time)
          └── exogenous/future_gfs       (future_cell_id, init_time, lead_hours, valid_time)
```

```python
import pandas as pd
root = "datasets/uk_pv"
sys_ = pd.read_parquet(f"{{root}}/metadata/systems.parquet")
s = sys_.iloc[0]
y = pd.read_parquet(f"{{root}}/target/pv_30min", filters=[("{k['data_id']}", "==", s["{k['data_id']}"])])
past = pd.read_parquet(f"{{root}}/exogenous/past_ecmwf_ifs",
                       filters=[("past_point_id", "==", s.past_point_id)])
fut = pd.read_parquet(f"{{root}}/exogenous/future_gfs",
                      filters=[("future_cell_id", "==", s.future_cell_id)])
```

## Tabel dan kolom

### `metadata/systems.parquet`
Kolom asli `metadata.csv` UK PV (`{k['meta_lat']}`/`{k['meta_lon']}` dibulatkan ±1 km oleh
penyedia; `kWp` kapasitas; `tilt`, `orientation` dalam derajat), ditambah:
`past_point_id`, `past_grid_lat/lon`, `past_dist_km` (titik ECMWF IFS terdekat),
`future_cell_id`, `future_grid_lat/lon`, `future_dist_km` (sel GFS terdekat), dan
`target_n_rows`, `target_n_obs`, `target_first_obs`, `target_last_obs` (cakupan target di periode).

{_schema_block(schemas, 'systems')}

### Target: `target/pv_30min/`
File parquet asli UK PV, tidak diubah. `{k['data_value']}` = energi (Wh) yang dihasilkan selama
30 menit **sebelum** `{k['data_time']}` (contoh: 12:00 = energi 11:30–12:00), waktu GMT/UTC.
Periode yang diketahui bermasalah tercantum di `metadata/source/bad_data.csv` (belum dibuang).

{_schema_block(schemas, 'target')}

### Past exogenous: `exogenous/past_ecmwf_ifs/`
ECMWF IFS 9 km (grid O1280) dari arsip Open-Meteo, per jam, satuan asli. `time` dalam UTC.

{_table(past_rows, ("variabel", "satuan", "definisi"))}

{_schema_block(schemas, 'past')}

### Future-known: `exogenous/future_gfs/`
Ramalan NOAA GFS 0.25° asli, run {C.FUTURE['init_hours']} UTC setiap hari, lead 0–{C.FUTURE['max_lead_hours']} jam.
`valid_time = init_time + lead_hours`. Nilai tidak diolah (tanpa de-averaging).

{_table(fut_rows, ("variabel", "satuan", "definisi"))}

{_schema_block(schemas, 'future')}

**Catatan variabel rata-rata 6-jaman (GFS).** Untuk lead `h` (1..), jendela rata-rata dimulai
pada `h0 = 6·floor((h−1)/6)`, yaitu rata-rata selama `(init+h0, init+h]`. Nilai per jam
untuk `(h−1, h]` bisa diperoleh saat preprocessing: `x_1jam(h) = (h−h0)·avg(h) − (h−1−h0)·avg(h−1)`
(dengan `avg(h0) = 0`). Lead 0 biasanya kosong untuk variabel rata-rata.

**Mencegah kebocoran informasi.** Untuk origin prediksi `t0`, gunakan hanya run dengan
`init_time ≤ t0 − jeda_ketersediaan` (GFS biasanya tersedia ±4–5 jam setelah `init_time`),
lalu ambil baris dengan `valid_time` di horizon. Jangan gunakan past exogenous setelah `t0`.

## Sumber dan lisensi

| Komponen | Sumber | Lisensi |
|---|---|---|
| Target PV | [UK PV, Open Climate Fix / Sheffield Solar]({man['sources']['uk_pv']['repo']}), revisi `{man['sources']['uk_pv']['revision'][:10]}` | CC BY 4.0 |
| Past | ECMWF IFS via [Open-Meteo Open Data](https://registry.opendata.aws/open-meteo/) | CC BY 4.0 |
| Future-known | NOAA GFS via [dynamical.org]({C.FUTURE['zarr_url']}), versi `{man['sources']['future'].get('dataset_version', '?')}` | CC BY 4.0 |

Atribusi wajib: "Contains UK PV data from Open Climate Fix / Sheffield Solar; weather data by
Open-Meteo.com (ECMWF IFS) and NOAA GFS processed by dynamical.org."
"""
