"""Orkestrasi pipeline preprocessing.

Setiap langkah dilewati jika semua output-nya sudah ada, kecuali --overwrite. Jika sebuah langkah
dijalankan ulang, semua langkah sesudahnya ikut dijalankan ulang (karena bergantung padanya).
"""
from __future__ import annotations

import time

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import save_json
from pipelines.preprocessing import (s1_systems, s2_calendar, s3_target, s4_past, s5_future, s6_windows,
                                     s7_diagnostics)

STEPS = [
    ("systems", s1_systems, P.pre_data),
    ("calendar", s2_calendar, P.pre_data),
    ("target", s3_target, P.pre_data),
    ("past", s4_past, P.pre_data),
    ("future", s5_future, P.pre_data),
    ("windows", s6_windows, P.pre_data),
    ("diagnostics", s7_diagnostics, P.pre_reports),
]


def _done(mod, folder) -> bool:
    return all((folder() / f).exists() for f in mod.OUTPUTS)


def run(overwrite: bool = False, only: list[str] | None = None) -> None:
    setup_logging(P.pre_logs(), "preprocessing")
    P.pre_data().mkdir(parents=True, exist_ok=True)
    P.pre_reports().mkdir(parents=True, exist_ok=True)
    save_json(C.snapshot(), P.pre_reports() / "config_snapshot.json")
    force = overwrite
    t_all = time.time()
    for name, mod, folder in STEPS:
        if only and name not in only:
            continue
        if not force and _done(mod, folder):
            log.info("== %s: sudah ada, dilewati", name)
            continue
        log.info("== %s", name)
        t = time.time()
        mod.run()
        log.info("== %s selesai dalam %.1f menit", name, (time.time() - t) / 60)
        force = True                       # langkah berikutnya harus dihitung ulang
    log.info("Preprocessing selesai dalam %.1f menit. Output: %s", (time.time() - t_all) / 60, P.pre_dir())
