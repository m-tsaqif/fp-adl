"""HTTP dengan retry, dan pembaca HTTP Range yang dipakai omfiles untuk membaca file .om sebagian."""
from __future__ import annotations

import threading
import time
import xml.etree.ElementTree as ET

import requests

import config as C
from .log import log

_local = threading.local()
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def session() -> requests.Session:
    """Satu requests.Session per thread (Session tidak dijamin thread-safe)."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "ukpv-dataset-pipeline/1.0 (research)"
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
        s.mount("https://", adapter)
        _local.session = s
    return s


def get(url: str, headers: dict | None = None, params: dict | None = None) -> requests.Response:
    """GET dengan retry + backoff eksponensial untuk error jaringan, 429 dan 5xx."""
    last = None
    for attempt in range(C.HTTP["retries"]):
        try:
            r = session().get(url, headers=headers, params=params, timeout=C.HTTP["timeout_s"])
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            last = e
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code is not None and code < 500 and code != 429:
                raise
            wait = C.HTTP["backoff_s"] * 2 ** attempt
            log.warning("GET gagal (%s), ulang dalam %.0fs: %s", e, wait, url)
            time.sleep(wait)
    raise RuntimeError(f"GET gagal setelah {C.HTTP['retries']} percobaan: {url}") from last


class HttpRangeFS:
    """Objek mirip fsspec minimal (`size`, `cat_file`) untuk omfiles.OmFileReader.from_fsspec.

    Menghitung jumlah request dan byte agar progres unduhan bisa dilaporkan.
    """

    def __init__(self):
        self._sizes: dict[str, int] = {}
        self._lock = threading.Lock()
        self.requests = 0
        self.bytes = 0

    def size(self, path: str) -> int:
        if path not in self._sizes:
            for attempt in range(C.HTTP["retries"]):
                try:
                    r = session().head(path, timeout=C.HTTP["timeout_s"])
                    r.raise_for_status()
                    self._sizes[path] = int(r.headers["Content-Length"])
                    break
                except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
                    if attempt == C.HTTP["retries"] - 1:
                        raise
                    time.sleep(C.HTTP["backoff_s"] * 2 ** attempt)
                    log.warning("HEAD gagal (%s), ulang: %s", e, path)
        return self._sizes[path]

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **_) -> bytes:
        headers = {"Range": f"bytes={start}-{end - 1}"} if start is not None else None
        data = get(path, headers=headers).content
        with self._lock:
            self.requests += 1
            self.bytes += len(data)
        return data


def s3_list(bucket_url: str, prefix: str) -> list[tuple[str, int]]:
    """Daftar (key, size) di bucket S3 publik (dengan paginasi)."""
    out, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        root = ET.fromstring(get(bucket_url, params=params).content)
        for c in root.iter(f"{_S3_NS}Contents"):
            out.append((c.find(f"{_S3_NS}Key").text, int(c.find(f"{_S3_NS}Size").text)))
        token_el = root.find(f"{_S3_NS}NextContinuationToken")
        if token_el is None:
            return out
        token = token_el.text
