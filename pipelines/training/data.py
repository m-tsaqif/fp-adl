"""Pemuat data window untuk training/inferensi.

Semua array preprocessing dimuat sekali (distandarkan sesuai stats.json, disimpan float16) di GPU
bila muat (TRAIN.data_device = "auto"), lalu setiap batch dibentuk dengan indexing langsung:
window (sistem s, hari d) -> look-back [t0-L+1, t0] dan horizon [t0+1, t0+T], t0 = 24 d + h0 - 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log
from pipelines.common.utils import human_bytes, load_json


class WindowData:
    def __init__(self, device: torch.device, data_device: str | None = None):
        out = P.pre_data()
        self.grid = load_json(out / P.GRID)
        self.stats = load_json(out / P.STATS)
        self.systems = pd.read_parquet(out / P.SYSTEMS)
        self.L, self.T = int(self.grid["lookback"]), int(self.grid["horizon"])
        self.h0 = int(self.grid["origin_hour"])
        self.base = pd.Timestamp(self.grid["base"])
        self.device = device
        self.past_names = list(C.PREPROCESS["past_vars"])
        self.future_names = list(C.PREPROCESS["future_vars"])
        self.n_past, self.n_future = len(self.past_names), len(self.future_names)
        self.n_time = 6                                  # 4 kalender + 2 matahari
        self.n_series = int(self.systems["series_id"].max()) + 1

        arrays = self._load_numpy(out)
        nbytes = sum(a.nbytes for a in arrays.values())
        want = data_device or C.TRAIN["data_device"]
        if want == "auto":
            want = "cuda" if (device.type == "cuda" and nbytes / 1e9 <= C.TRAIN["gpu_data_budget_gb"]) else "cpu"
        self.store = torch.device(want if want != "cuda" or device.type == "cuda" else "cpu")
        log.info("Data window: %s dimuat ke %s", human_bytes(nbytes), self.store)
        t = {k: torch.from_numpy(v).to(self.store) for k, v in arrays.items()}
        self.target, self.missing = t["target"], t["missing"]
        self.past, self.solar, self.daylight = t["past"], t["solar"], t["daylight"]
        self.calendar, self.future = t["calendar"], t["future"]
        s = self.systems
        self.point_of = torch.as_tensor(s["point_idx"].to_numpy(np.int64), device=self.store)
        self.cell_of = torch.as_tensor(s["cell_idx"].to_numpy(np.int64), device=self.store)
        self.series_id = torch.as_tensor(s["series_id"].to_numpy(np.int64), device=self.store)
        self.kwp = torch.as_tensor(s["kWp"].to_numpy(np.float32), device=self.store)
        self.static = torch.from_numpy(arrays_static(out, self.stats)).to(self.store)
        self.n_static = int(self.static.shape[1])
        self.offs = torch.arange(-self.L + 1, self.T + 1, device=self.store)

    # ------------------------------------------------------------------ loading
    def _load_numpy(self, out) -> dict:
        def std(x, name, section):
            st = self.stats[section][name]
            if st.get("log1p"):
                x = np.log1p(np.clip(x, 0, None))
            return (x - st["mean"]) / st["std"]

        past = np.load(out / P.PAST, mmap_mode="r")
        past_s = np.empty(past.shape, dtype=np.float16)
        for j, n in enumerate(self.past_names):
            past_s[:, :, j] = std(np.asarray(past[:, :, j], dtype=np.float32), n, "past")
        fut = np.load(out / P.FUTURE, mmap_mode="r")
        fut_s = np.empty(fut.shape, dtype=np.float16)
        for j, n in enumerate(self.future_names):
            fut_s[..., j] = np.nan_to_num(std(np.asarray(fut[..., j], dtype=np.float32), n, "future"))
        return {
            "target": np.load(out / P.TARGET_FILLED, mmap_mode="r").astype(np.float16),
            "missing": np.load(out / P.TARGET_MISSING, mmap_mode="r").astype(np.bool_),
            "past": past_s,
            "solar": np.load(out / P.SOLAR, mmap_mode="r").astype(np.float16),
            "daylight": np.load(out / P.DAYLIGHT, mmap_mode="r").astype(np.bool_),
            "calendar": np.load(out / P.CALENDAR).astype(np.float32),
            "future": fut_s,
        }

    # ------------------------------------------------------------------ windows
    def windows(self, split: str) -> np.ndarray:
        return np.load(P.pre_file(P.WINDOWS.format(split=split)))

    def t0_index(self, day: torch.Tensor) -> torch.Tensor:
        return 24 * day + self.h0 - 1

    def origin_times(self, day: np.ndarray) -> pd.DatetimeIndex:
        return self.base + pd.to_timedelta(24 * np.asarray(day) + self.h0, unit="h")

    def batch(self, w: np.ndarray, train: bool = False, id_dropout: float = 0.0) -> dict:
        """w: [B, 2] int (sys_idx, day) -> dict tensor di self.device (float32)."""
        wt = torch.as_tensor(np.ascontiguousarray(w), dtype=torch.long, device=self.store)
        s, day = wt[:, 0], wt[:, 1]
        t0 = self.t0_index(day)
        idx = t0[:, None] + self.offs                                   # [B, L+T]
        L = self.L
        p, c = self.point_of[s], self.cell_of[s]
        tgt = self.target[s[:, None], idx]
        mis = self.missing[s[:, None], idx[:, L:]]
        sol = self.solar[p[:, None], idx]
        cal = self.calendar[idx]
        cf = torch.cat([cal.to(sol.dtype), sol], dim=-1)
        sid = self.series_id[s]
        if train and id_dropout > 0:
            drop = torch.rand(sid.shape, device=sid.device) < id_dropout
            sid = torch.where(drop, torch.zeros_like(sid), sid)
        out = {
            "x_y": tgt[:, :L], "y": tgt[:, L:], "y_valid": ~mis,
            "x_e": self.past[p[:, None], idx[:, :L]],
            "x_f": self.future[c, day],
            "c_past": cf[:, :L], "c_fut": cf[:, L:],
            "m": self.daylight[p[:, None], idx[:, L:]],
            "sid": sid, "psi": self.static[s], "kwp": self.kwp[s],
            "chi": torch.remainder(t0 - L + 1, 24).float(),
        }
        res = {}
        for k, v in out.items():
            v = v.to(self.device, non_blocking=True)
            if v.dtype in (torch.float16, torch.bfloat16, torch.float64):
                v = v.float()
            elif v.dtype == torch.bool and k == "m":
                v = v.float()
            res[k] = v
        return res


def arrays_static(out, stats) -> np.ndarray:
    from pipelines.preprocessing.s1_systems import STATIC_NAMES
    x = np.load(out / P.STATIC).astype(np.float32)
    for j, n in enumerate(STATIC_NAMES):
        st = stats["static"][n]
        x[:, j] = (x[:, j] - st["mean"]) / st["std"]
    return x
