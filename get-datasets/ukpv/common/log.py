"""Logging ke konsol dan ke file get-datasets/logs/<langkah>_<waktu>.log."""
from __future__ import annotations

import logging
import time
import warnings

import config as C

log = logging.getLogger("ukpv")

# pandas 2.x + numpy >= 2.3: peringatan tidak berbahaya pada aritmetika Timestamp
warnings.filterwarnings("ignore", message=".*'generic' unit for NumPy timedelta.*")


def setup_logging(step: str) -> None:
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.LOG_DIR / f"{step}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False
    log.info("Log: %s", path)
