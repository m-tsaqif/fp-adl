"""Satu-satunya tempat yang mendefinisikan struktur folder dataset akhir dan cache.

datasets/uk_pv/
├── README.md                     kartu data (dibuat oleh langkah finalize)
├── MANIFEST.json                 daftar file, ukuran, jumlah baris, versi sumber
├── metadata/
│   ├── systems.parquet           atribut statis per sistem PV + pemetaan ke titik grid cuaca
│   ├── past_grid_points.parquet  titik grid ECMWF IFS yang dipakai
│   ├── future_grid_cells.parquet sel grid GFS yang dipakai
│   └── source/                   file asli dari UK PV (metadata.csv, bad_data.csv, README.md)
├── target/pv_30min/year=YYYY/month=MM/data.parquet
├── exogenous/
│   ├── past_ecmwf_ifs/year=YYYY/month=MM/data.parquet
│   └── future_gfs/init_year=YYYY/init_month=MM/data.parquet
└── reports/                      ringkasan cakupan data (informasi, bukan preprocessing)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config as C

RES_DIR = {"30_minutely": "pv_30min", "5_minutely": "pv_5min"}


@dataclass(frozen=True)
class Month:
    year: int
    month: int
    start: pd.Timestamp      # inklusif (UTC)
    end: pd.Timestamp        # eksklusif (UTC)

    @property
    def tag(self) -> str:
        return f"{self.year}-{self.month:02d}"


def period() -> tuple[pd.Timestamp, pd.Timestamp]:
    """(awal inklusif, akhir eksklusif) dalam UTC."""
    start = pd.Timestamp(C.PERIOD_START, tz="UTC")
    end = pd.Timestamp(C.PERIOD_END, tz="UTC") + pd.Timedelta(days=1)
    return start, end


def months(start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> list[Month]:
    """Bulan-bulan yang beririsan dengan periode, dipotong ke batas periode."""
    p0, p1 = period()
    start, end = start or p0, end or p1
    out, cur = [], start.normalize().replace(day=1)
    while cur < end:
        nxt = cur + pd.offsets.MonthBegin(1)
        out.append(Month(cur.year, cur.month, max(cur, start), min(nxt, end)))
        cur = nxt
    return out


# ---------------------------------------------------------------- dataset akhir
ROOT = C.DATASET_DIR
METADATA = ROOT / "metadata"
SOURCE = METADATA / "source"
SYSTEMS = METADATA / "systems.parquet"
PAST_POINTS = METADATA / "past_grid_points.parquet"
FUTURE_CELLS = METADATA / "future_grid_cells.parquet"
REPORTS = ROOT / "reports"
MANIFEST = ROOT / "MANIFEST.json"
README = ROOT / "README.md"


def target_file(resolution: str, m: Month) -> Path:
    return ROOT / "target" / RES_DIR[resolution] / f"year={m.year}" / f"month={m.month:02d}" / "data.parquet"


def past_file(m: Month) -> Path:
    return ROOT / "exogenous" / f"past_{C.PAST['name']}" / f"year={m.year}" / f"month={m.month:02d}" / "data.parquet"


def future_file(m: Month) -> Path:
    return (ROOT / "exogenous" / f"future_{C.FUTURE['name']}" / f"init_year={m.year}"
            / f"init_month={m.month:02d}" / "data.parquet")


# ---------------------------------------------------------------- cache
HF_CACHE = C.CACHE_DIR / "huggingface" / "uk_pv"


# ---------------------------------------------------------------- penulisan atomik
def write_parquet(df: pd.DataFrame, path: Path, **kw) -> None:
    """Tulis ke file sementara lalu rename, sehingga file yang ada selalu lengkap.
    Keberadaan file = unit pekerjaan selesai (dipakai untuk melanjutkan unduhan)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp, compression=C.PARQUET_COMPRESSION, **kw)
    os.replace(tmp, path)


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink (hemat ruang, satu drive) dengan cadangan salin biasa."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)
