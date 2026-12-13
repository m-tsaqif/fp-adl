"""PatchTST (Nie et al., ICLR 2023), kode resmi `PatchTST_supervised/models/PatchTST.py` tanpa perubahan.

Input: target saja (channel-independent, satu kanal per sistem). Output: prediksi titik T langkah.
"""
from __future__ import annotations

from pipelines.baselines import third_party
from pipelines.baselines.common import BaselineModel, ns


class PatchTSTAdapter(BaselineModel):
    point = True

    def __init__(self, L: int, T: int, arch: dict, y_mu: float, y_sd: float, **_):
        super().__init__(y_mu, y_sd)
        mod = third_party.load("PatchTST", "models.PatchTST")
        self.net = mod.Model(ns(enc_in=1, seq_len=L, pred_len=T, **arch))

    def raw(self, b):
        x = self.scale(b["x_y"]).unsqueeze(-1)              # [B, L, 1]
        return self.unscale(self.net(x)[..., 0]), None      # [B, T]
