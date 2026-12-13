"""CLI pipeline dataset UK PV + exogenous.

Contoh (dari folder get-datasets, venv root aktif):
  python main.py all                      jalankan semua langkah berurutan
  python main.py pv                       1. unduh target UK PV + metadata asli
  python main.py metadata                 2. tabel sistem + pemetaan grid cuaca
  python main.py past                     3. past exogenous (ECMWF IFS)
  python main.py future                   4. future-known (GFS)
  python main.py finalize                 5. laporan cakupan, MANIFEST.json, README dataset
  python main.py status                   progres setiap langkah
Opsi: --start/--end YYYY-MM-DD (menimpa periode di config.py), --overwrite.
"""
from __future__ import annotations

import argparse
import sys
import time

import config as C

STEPS = ["pv", "metadata", "past", "future", "finalize"]


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=STEPS + ["all", "status"])
    p.add_argument("--start", help="awal periode YYYY-MM-DD (bawaan: config.PERIOD_START)")
    p.add_argument("--end", help="akhir periode inklusif YYYY-MM-DD (bawaan: config.PERIOD_END)")
    p.add_argument("--overwrite", action="store_true", help="proses ulang walau file sudah ada")
    a = p.parse_args()
    if a.start:
        C.PERIOD_START = a.start
    if a.end:
        C.PERIOD_END = a.end
    return a


def status() -> None:
    from ukpv.common import layout as L

    ms = L.months()

    def count(fn):
        files = [fn(m) for m in ms]
        have = [f for f in files if f.exists()]
        return len(have), len(files), sum(f.stat().st_size for f in have)

    print(f"Dataset : {L.ROOT}")
    print(f"Periode : {C.PERIOD_START} s.d. {C.PERIOD_END} ({len(ms)} bulan)\n")
    for name, path in [("metadata asli (source/metadata.csv)", L.SOURCE / "metadata.csv"),
                       ("systems.parquet", L.SYSTEMS), ("past_grid_points.parquet", L.PAST_POINTS),
                       ("future_grid_cells.parquet", L.FUTURE_CELLS), ("MANIFEST.json", L.MANIFEST)]:
        print(f"  [{'x' if path.exists() else ' '}] {name}")
    print()
    rows = [(f"target {r}", lambda m, r=r: L.target_file(r, m)) for r in C.UKPV["resolutions"]]
    rows += [("past (ECMWF IFS)", L.past_file), ("future (GFS)", L.future_file)]
    for name, fn in rows:
        n, tot, b = count(fn)
        print(f"  {name:22s} {n:3d}/{tot} bulan  {b / 1e9:6.2f} GB")


def main() -> None:
    a = parse()
    if a.step == "status":
        status()
        return
    from ukpv.common.log import log, setup_logging
    from ukpv.steps import s1_pv, s2_metadata, s3_past, s4_future, s5_finalize

    run = {
        "pv": lambda: s1_pv.run(a.overwrite),
        "metadata": s2_metadata.run,
        "past": lambda: s3_past.run(a.overwrite),
        "future": lambda: s4_future.run(a.overwrite),
        "finalize": s5_finalize.run,
    }
    for step in (STEPS if a.step == "all" else [a.step]):
        setup_logging(step)
        log.info("=== Langkah %s | periode %s s.d. %s | output %s", step, C.PERIOD_START, C.PERIOD_END,
                 C.DATASET_DIR)
        t = time.time()
        run[step]()
        log.info("=== Langkah %s selesai dalam %.1f menit", step, (time.time() - t) / 60)


if __name__ == "__main__":
    sys.exit(main())
