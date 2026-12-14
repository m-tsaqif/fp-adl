"""Daftar model pembanding: membangun model baru (training) atau dari kwargs checkpoint (evaluasi)."""
from __future__ import annotations

import importlib

import numpy as np
import torch

import config as C
from pipelines.common.logging_utils import log

# nama -> (modul adapter, kelas, deskripsi untuk model card)
ADAPTERS = {
    "patchtst": ("pipelines.baselines.adapters.patchtst", "PatchTSTAdapter",
                 "PatchTST (Nie et al., ICLR 2023), kode resmi"),
    "timexer": ("pipelines.baselines.adapters.timexer", "TimeXerAdapter",
                "TimeXer (Wang et al., NeurIPS 2024), kode resmi"),
    "timemosaic": ("pipelines.baselines.adapters.timemosaic", "TimeMosaicAdapter",
                   "TimeMosaic (Ding et al., AAAI 2026), kode resmi"),
    "entrope": ("pipelines.baselines.adapters.entrope", "EntroPEAdapter",
                "EntroPE (Abeywickrama et al., 2025), kode resmi"),
    "tft": ("pipelines.baselines.adapters.tft", "TFTAdapter",
            "Temporal Fusion Transformer (Lim et al., 2021), blok resmi Time-Series-Library, input sesuai paper"),
    "wavelet": ("pipelines.baselines.adapters.wavelet", "WaveletEnergyAdapter",
                "Wavelet-Energy-Driven dynamic patching (Alsree et al., 2026), implementasi ulang dari paper"),
    "lstm": ("pipelines.baselines.adapters.rnn", "LSTMAdapter",
             "LSTM encoder-decoder (Hochreiter & Schmidhuber, 1997) dengan exogenous, output kuantil"),
    "gru": ("pipelines.baselines.adapters.rnn", "GRUAdapter",
            "GRU encoder-decoder (Cho et al., 2014) dengan exogenous, output kuantil"),
}
NAMES = tuple(ADAPTERS)
SHORT = {"patchtst": "PatchTST", "timexer": "TimeXer", "timemosaic": "TimeMosaic", "entrope": "EntroPE",
         "tft": "TFT", "wavelet": "Wavelet-Energy", "lstm": "LSTM", "gru": "GRU"}


def construct(name: str, kwargs: dict):
    mod, cls, _ = ADAPTERS[name]
    model = getattr(importlib.import_module(mod), cls)(**kwargs)
    model.eval_batch_size = kwargs.get("eval_batch_size")          # None = FORECAST.batch_size
    return model


def target_scaler(data, n_windows: int = 50_000, seed: int = 0) -> tuple[float, float]:
    """Mean/std capacity factor dari look-back window train (setara StandardScaler pada data train)."""
    w = data.windows("train")
    rng = np.random.default_rng(seed)
    if len(w) > n_windows:
        w = w[rng.choice(len(w), n_windows, replace=False)]
    tot, tot2, n = 0.0, 0.0, 0
    for i in range(0, len(w), 4096):
        x = data.batch(w[i:i + 4096])["x_y"].double()
        tot += float(x.sum()); tot2 += float((x * x).sum()); n += x.numel()
    mu = tot / n
    sd = max((tot2 / n - mu * mu) ** 0.5, 1e-6)
    return mu, sd


def build(name: str, data, run: str):
    """Model baru + kwargs (disimpan di checkpoint agar model dapat dibangun ulang)."""
    cfg = C.BASELINES[name]
    seed = C.TRAIN["seed"]
    mu, sd = target_scaler(data, seed=seed)
    log.info("Skala target (train): mean %.4f cf, std %.4f cf", mu, sd)
    kwargs = dict(L=data.L, T=data.T, arch=dict(cfg["arch"]), y_mu=mu, y_sd=sd, n_past=data.n_past,
                  n_future=data.n_future, n_time=data.n_time, n_static=data.n_static, n_series=data.n_series,
                  eval_batch_size=cfg.get("eval_batch_size"))
    if name == "entrope":
        from pipelines.baselines.adapters.entrope import prepare
        kwargs.update(prepare(data, run, cfg, mu, sd, seed))
        kwargs.update(batch_size=C.TRAIN["batch_size"], seed=seed)
    torch.manual_seed(seed)
    return construct(name, kwargs), kwargs
