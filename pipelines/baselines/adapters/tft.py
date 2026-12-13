"""Temporal Fusion Transformer (Lim et al., IJF 2021), setia pada paper, disusun dari blok resmi
Time-Series-Library (`models/TemporalFusionTransformer.py` di repo TimeXer): GRN, VariableSelectionNetwork,
StaticCovariateEncoder, InterpretableMultiHeadAttention, TemporalFusionDecoder (LSTM encoder-decoder,
static enrichment, attention, gated skip). Blok-blok itu dipakai tanpa perubahan.

Yang mengikuti paper (bukan versi TSLib):
    * kovariat statis   : 7 atribut sistem (transformasi linear) + ID sistem (entity embedding)
    * input historis    : target + past exogenous (observed) + fitur waktu (known)
    * input masa depan  : fitur waktu + ramalan GFS (known future)
    * output            : kuantil (pinball loss), bukan titik; tanpa instance normalization
    * dropout di setiap GRN, gradient clipping 0,01 (tabel hiperparameter Electricity)
Ramalan GFS hanya tersedia untuk horizon; di look-back perannya diisi cuaca terukur (past exogenous).
Kuantil = 0,025 / 0,5 / 0,975 (bukan 0,1 / 0,5 / 0,9) agar langsung membentuk interval 95%.
"""
from __future__ import annotations

import torch
import torch.nn as nn

import config as C
from pipelines.baselines import third_party
from pipelines.baselines.common import BaselineModel, ns


class TFTAdapter(BaselineModel):
    point = False

    def __init__(self, L: int, T: int, arch: dict, y_mu: float, y_sd: float, n_past: int, n_future: int,
                 n_time: int, n_static: int, n_series: int, **_):
        super().__init__(y_mu, y_sd)
        tft = third_party.load("TimeXer", "models.TemporalFusionTransformer")
        d, drop = int(arch["d_model"]), float(arch["dropout"])
        nq = len(C.MODEL["quantiles"])
        cfg = ns(d_model=d, n_heads=int(arch["n_heads"]), dropout=drop, seq_len=L, pred_len=T, c_out=nq)
        self.n_past, self.n_future, self.n_time = n_past, n_future, n_time
        lin = lambda n: nn.ModuleList([nn.Linear(1, d) for _ in range(n)])
        self.static_real = lin(n_static)
        self.static_id = nn.Embedding(n_series, d)
        self.observed = lin(1 + n_past)                 # target + past exogenous
        self.known_time = lin(n_time)                   # dipakai bersama look-back dan horizon
        self.known_future = lin(n_future)               # ramalan GFS
        self.static_encoder = tft.StaticCovariateEncoder(d, n_static + 1, dropout=drop)
        self.history_vsn = tft.VariableSelectionNetwork(d, 1 + n_past + n_time, dropout=drop)
        self.future_vsn = tft.VariableSelectionNetwork(d, n_time + n_future, dropout=drop)
        self.decoder = tft.TemporalFusionDecoder(cfg)

    @staticmethod
    def _embed(mods, x):
        return [m(x[..., i:i + 1]) for i, m in enumerate(mods)]

    def raw(self, b):
        static = torch.stack(self._embed(self.static_real, b["psi"]) + [self.static_id(b["sid"])], dim=-2)
        c_s, c_c, c_h, c_e = self.static_encoder(static)                      # [B, d] masing-masing
        obs = torch.cat([self.scale(b["x_y"]).unsqueeze(-1), b["x_e"]], dim=-1)
        hist = torch.stack(self._embed(self.observed, obs) + self._embed(self.known_time, b["c_past"]), dim=-2)
        fut = torch.stack(self._embed(self.known_time, b["c_fut"]) + self._embed(self.known_future, b["x_f"]), dim=-2)
        h = self.history_vsn(hist, c_s)                                        # [B, L, d]
        f = self.future_vsn(fut, c_s)                                          # [B, T, d]
        out = self.decoder(h, f, c_c, c_h, c_e)                                # [B, T, Q]
        return self.unscale(out), None
