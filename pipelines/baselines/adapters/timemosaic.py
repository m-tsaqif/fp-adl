"""TimeMosaic (Ding et al., AAAI 2026), kode resmi `models/TimeMosaic.py` tanpa perubahan.

Input: target saja (satu kanal per sistem). Loss mengikuti `exp/exp_TimeMosaic.py`: MAE ditambah
regularisasi anggaran lambda * L1(rata-rata pilihan granularitas, uniform) dari
`patch_embedding.latest_cls_soft`.

Penyesuaian yang diperlukan L = 168: patch_len_list [8, 12, 24] (default [8, 16, 32] mensyaratkan
L habis dibagi 32, dan head resmi mengandaikan granularitas terkecil 8, lihat config.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from pipelines.baselines import third_party
from pipelines.baselines.common import BaselineModel, ns


class TimeMosaicAdapter(BaselineModel):
    point = True

    def __init__(self, L: int, T: int, arch: dict, y_mu: float, y_sd: float, **_):
        super().__init__(y_mu, y_sd)
        a = dict(arch)
        self.lambda_budget = float(a.pop("lambda_budget"))
        seg = int(a.pop("seg_len"))
        n_lat = int(a.pop("num_latent_token"))
        mod = third_party.load("TimeMosaic", "models.TimeMosaic")
        self.net = mod.Model(ns(task_name="long_term_forecast", is_training=1, seq_len=L, pred_len=T,
                                enc_in=1, embed="timeF", freq="h", pre96=seg, pre192=seg, pre336=seg,
                                pre720=seg, pre12=seg, num_latent_token=n_lat, mask_ratio=0.0,
                                mask_ratio_patch=0.0, **a))

    def raw(self, b):
        x = self.scale(b["x_y"]).unsqueeze(-1)                 # [B, L, 1]
        out = self.net(x, None, None, None)                    # (pred, cls_pred[, dec_mask])
        pred = self.unscale(out[0][..., 0])
        aux = None
        if self.training:
            ratio = self.net.patch_embedding.latest_cls_soft.float().mean(dim=0)
            aux = self.lambda_budget * F.l1_loss(ratio, torch.full_like(ratio, 1.0 / ratio.numel()))
        return pred, aux
