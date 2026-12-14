"""Kode resmi model pembanding: clone pada commit yang dikunci, lalu import apa adanya.

Kode tidak disalin ke project (beberapa repo tidak mencantumkan lisensi); `python main.py baselines-setup`
meng-clone repo ke folder `third_party/` (di-.gitignore). Saat training, root repo yang dibutuhkan
ditambahkan ke `sys.path` sehingga modul resminya (`models/...`, `layers/...`) di-import tanpa perubahan.
Setiap proses hanya memakai satu repo (model dijalankan satu per satu), jadi nama paket umum seperti
`layers`/`models`/`utils` di repo yang berbeda tidak bertabrakan.
"""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import config as C
from pipelines.common.logging_utils import log

REPOS = {
    "PatchTST": {"url": "https://github.com/yuqinie98/PatchTST",
                 "commit": "204c21efe0b39603ad6e2ca640ef5896646ab1a9", "root": "PatchTST_supervised",
                 "license": "Apache-2.0"},
    "TimeXer": {"url": "https://github.com/thuml/TimeXer",
                "commit": "76011909357972bd55a27adba2e1be994d81b327", "root": ".",
                "license": "tidak tercantum di repo (berbasis Time-Series-Library, MIT)"},
    "TimeMosaic": {"url": "https://github.com/BenchCouncil/TimeMosaic",
                   "commit": "214423b7f0b4653d04620814380a9301580285cc", "root": ".",
                   "license": "Apache-2.0 (badge README; tidak ada file LICENSE)"},
    "EntroPE": {"url": "https://github.com/Sachithx/EntroPE",
                "commit": "6c2e578af301da1eedd23dbe3331ff9a86db4d40", "root": ".",
                "license": "tidak tercantum di repo"},
}

# model pembanding -> repo kode resmi yang dipakai (None = implementasi di project ini)
MODEL_REPO = {"patchtst": "PatchTST", "timexer": "TimeXer", "timemosaic": "TimeMosaic",
              "entrope": "EntroPE", "tft": "TimeXer", "wavelet": None,
              "lstm": None, "gru": None}

_GENERIC = ("layers", "models", "utils", "exp", "data_provider")


def repo_dir(name: str) -> Path:
    return Path(C.BASELINE_TRAIN["third_party_dir"]) / name


def setup(names: list[str] | None = None) -> None:
    """Clone setiap repo lalu checkout commit yang dikunci (idempoten)."""
    for name in names or REPOS:
        spec = REPOS[name]
        d = repo_dir(name)
        if not (d / ".git").exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            log.info("clone %s -> %s", spec["url"], d)
            subprocess.run(["git", "clone", "-q", spec["url"], str(d)], check=True)
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        if head != spec["commit"]:
            subprocess.run(["git", "-C", str(d), "fetch", "-q", "origin", spec["commit"]], check=False)
            subprocess.run(["git", "-C", str(d), "checkout", "-q", spec["commit"]], check=True)
        status = subprocess.run(["git", "-C", str(d), "status", "--porcelain"], check=True,
                                capture_output=True, text=True).stdout.strip()
        log.info("%-10s commit %s | lisensi: %s%s", name, spec["commit"][:10], spec["license"],
                 " | PERINGATAN: ada perubahan lokal" if status else "")


def activate(name: str) -> Path:
    """Tambahkan root repo ke sys.path (sekali per proses) dan kembalikan path-nya."""
    root = (repo_dir(name) / REPOS[name]["root"]).resolve()
    if not root.exists():
        raise SystemExit(f"Kode resmi {name} belum ada di {root}. Jalankan dulu: python main.py baselines-setup")
    for mod in list(sys.modules):
        top = mod.split(".")[0]
        if top in _GENERIC:
            f = getattr(sys.modules[mod], "__file__", None) or ""
            if f and not Path(f).resolve().is_relative_to(root):
                raise RuntimeError(f"Modul '{mod}' dari repo lain sudah ter-import ({f}); "
                                   f"jalankan satu model pembanding per proses.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    return root


def load(name: str, module: str):
    """Import modul resmi, mis. load('TimeXer', 'models.TimeXer')."""
    activate(name)
    return importlib.import_module(module)
