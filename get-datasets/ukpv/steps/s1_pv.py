"""Langkah 1 (pv): unduh target UK PV dan file metadata aslinya.

File parquet bulanan dari Hugging Face disimpan apa adanya (tanpa diubah) ke
datasets/uk_pv/target/pv_30min/year=YYYY/month=MM/data.parquet.
"""
from __future__ import annotations

import pyarrow.parquet as pq

import config as C
from ..common import layout as L
from ..common.log import log
from ..sources import ukpv_hf as hf


def run(overwrite: bool = False) -> None:
    hf.check_access()

    L.SOURCE.mkdir(parents=True, exist_ok=True)
    for name in C.UKPV["extra_files"]:
        L.link_or_copy(hf.download(name), L.SOURCE / name)
        log.info("Metadata sumber: %s", L.SOURCE / name)

    for res in C.UKPV["resolutions"]:
        sizes = hf.list_remote_sizes(res)
        todo, total = [], 0
        for m in L.months():
            rp = hf.remote_path(res, m)
            if rp not in sizes:
                log.warning("%s: %s tidak ada di repo (dilewati)", res, rp)
                continue
            dst = L.target_file(res, m)
            if dst.exists() and dst.stat().st_size == sizes[rp] and not overwrite:
                continue
            todo.append((m, rp, dst))
            total += sizes[rp]
        log.info("%s: %d file perlu diunduh (%.2f GB)", res, len(todo), total / 1e9)
        for k, (m, rp, dst) in enumerate(todo, 1):
            src = hf.download(rp)
            if src.stat().st_size != sizes[rp]:
                raise RuntimeError(f"Ukuran {rp} tidak cocok: {src.stat().st_size} != {sizes[rp]}")
            L.link_or_copy(src, dst)
            log.info("  [%d/%d] %s %s (%.0f MB)", k, len(todo), res, m.tag, sizes[rp] / 1e6)
        check_schema(res)
    log.info("Selesai: target di %s", L.ROOT / "target")


def check_schema(res: str) -> None:
    """Pastikan nama kolom data sesuai config.UKPV (dipakai langkah finalize dan kartu data)."""
    f = next((L.target_file(res, m) for m in L.months() if L.target_file(res, m).exists()), None)
    if f is None:
        return
    cols = pq.read_schema(f).names
    need = [C.UKPV["data_id"], C.UKPV["data_time"], C.UKPV["data_value"]]
    log.info("Kolom data %s: %s", res, cols)
    missing = [c for c in need if c not in cols]
    if missing:
        log.warning("Kolom %s tidak ada di data UK PV. Sesuaikan data_id/data_time/data_value di "
                    "config.py sebelum menjalankan finalize. Kolom tersedia: %s", missing, cols)
