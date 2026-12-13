"""Logging ke konsol dan ke file per pipeline/run."""
from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger("fpadl")

_FMT = "%(asctime)s %(levelname)-7s %(message)s"


def setup_logging(log_dir: Path, name: str) -> Path:
    """Arahkan logger 'fpadl' ke konsol dan ke <log_dir>/<name>_<timestamp>.log."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter(_FMT)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(sh)
    log.addHandler(fh)
    log.info("Log: %s", path)
    return path


@contextmanager
def timed(label: str):
    t = time.time()
    log.info("%s ...", label)
    yield
    log.info("%s selesai (%.1f s)", label, time.time() - t)
