"""Klien dataset UK PV (Open Climate Fix / Sheffield Solar) di Hugging Face.

Dataset ini *gated*: perlu akun Hugging Face, menyetujui syarat di halaman dataset, dan
token yang tersimpan lokal (`huggingface_hub.login()`) atau variabel lingkungan HF_TOKEN.
"""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

import config as C
from ..common.layout import HF_CACHE, Month
from ..common.log import log

DATASET_URL = f"https://huggingface.co/datasets/{C.UKPV['repo_id']}"

AUTH_HELP = f"""
Akses ke UK PV ditolak. Dataset ini gated (gratis, tetapi perlu persetujuan):
  1. Login di huggingface.co, buka {DATASET_URL}
     lalu klik "Agree and access repository".
  2. Buat token tipe Read di https://huggingface.co/settings/tokens
  3. Di terminal (dari root project):  .venv\\Scripts\\python.exe -c "from huggingface_hub import login; login()"
     (atau set variabel lingkungan HF_TOKEN=<token>)
Lalu jalankan ulang langkah ini.
"""


def remote_path(resolution: str, m: Month) -> str:
    return f"{resolution}/year={m.year}/month={m.month:02d}/data.parquet"


def list_remote_sizes(resolution: str) -> dict[str, int]:
    """Ukuran setiap file parquet di repo (listing tidak butuh token)."""
    api = HfApi()
    items = api.list_repo_tree(C.UKPV["repo_id"], path_in_repo=resolution, recursive=True,
                               repo_type=C.UKPV["repo_type"], revision=C.UKPV["revision"])
    return {it.path: it.size for it in items if getattr(it, "size", None) is not None
            and it.path.endswith(".parquet")}


def download(path_in_repo: str) -> Path:
    """Unduh satu file ke cache (dilanjutkan otomatis jika sudah ada)."""
    try:
        p = hf_hub_download(C.UKPV["repo_id"], path_in_repo, repo_type=C.UKPV["repo_type"],
                            revision=C.UKPV["revision"], local_dir=HF_CACHE)
        return Path(p)
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise SystemExit(AUTH_HELP + f"\nDetail: {type(e).__name__}") from None
    except HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            raise SystemExit(AUTH_HELP + f"\nDetail: HTTP {status}") from None
        raise


def check_access() -> None:
    """Gagal cepat dengan pesan jelas jika token belum ada atau syarat belum disetujui."""
    log.info("Cek akses UK PV di Hugging Face (%s, revisi %s)", C.UKPV["repo_id"], C.UKPV["revision"][:10])
    download("README.md")
