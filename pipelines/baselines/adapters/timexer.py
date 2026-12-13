"""TimeXer (Wang et al., NeurIPS 2024), kode resmi `models/TimeXer.py` tanpa perubahan.

Mode 'MS' seperti eksperimen EPF di paper: kolom terakhir x_enc = target (endogen, di-patch),
kolom lain = past exogenous (token variat "inverted"), x_mark = fitur waktu yang diketahui
(sin/cos jam dan hari, elevasi matahari, GHI clear-sky) yang ikut menjadi token eksogen.
TimeXer hanya memakai exogenous masa lalu; ramalan GFS masa depan tidak masuk (sesuai paper).
"""
from __future__ import annotations

import torch

from pipelines.baselines import third_party
from pipelines.baselines.common import BaselineModel, ns


class TimeXerAdapter(BaselineModel):
    point = True

    def __init__(self, L: int, T: int, arch: dict, y_mu: float, y_sd: float, n_past: int, **_):
        super().__init__(y_mu, y_sd)
        mod = third_party.load("TimeXer", "models.TimeXer")
        self.net = mod.Model(ns(task_name="long_term_forecast", features="MS", seq_len=L, pred_len=T,
                                enc_in=n_past + 1, embed="timeF", freq="h", **arch))

    def raw(self, b):
        x_enc = torch.cat([b["x_e"], self.scale(b["x_y"]).unsqueeze(-1)], dim=-1)   # [B, L, E+1]
        out = self.net(x_enc, b["c_past"], None, None)                            # [B, T, 1]
        return self.unscale(out[..., -1]), None
