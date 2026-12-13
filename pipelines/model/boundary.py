"""Stage 2: exogenous-aware boundary predictor.

H_y = GELU(Conv_{k,2}(GELU(Conv_{k,1}(x~_y))))           in R^{L x D_b}
H_e = GELU(Conv_{k,2}(GELU(Conv_{k,1}([X~_e || C_past]))))
Attn = softmax(Q K^T / sqrt(D_b) + B) V W_O,  B = band mask |t - t'| <= w   (multi-head)
G = sigmoid([H_y || H_e] W_g + b_g),   H_f = LN(H_y + G * Attn)
u = H_f w_u + b_u,  dengan w_u = 0, b_u = 0 saat inisialisasi (mulai dari partisi PatchTST)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pipelines.model.layers import MHA


class ConvEncoder(nn.Module):
    """Dua konvolusi 1-D same-padded (dilasi 1 dan 2), non-kausal."""

    def __init__(self, c_in: int, c_out: int, k: int):
        super().__init__()
        self.c1 = nn.Conv1d(c_in, c_out, k, padding=(k - 1) // 2, dilation=1)
        self.c2 = nn.Conv1d(c_out, c_out, k, padding=(k - 1), dilation=2)
        self.act = nn.GELU()

    def forward(self, x):                     # x: [B, L, c_in]
        h = self.act(self.c1(x.transpose(1, 2)))
        return self.act(self.c2(h)).transpose(1, 2)   # [B, L, c_out]


class BoundaryPredictor(nn.Module):
    def __init__(self, n_exo_in: int, d_b: int, k: int, heads: int, band: int, lookback: int):
        super().__init__()
        self.cnn_y = ConvEncoder(1, d_b, k)
        self.cnn_e = ConvEncoder(n_exo_in, d_b, k)
        self.attn = MHA(d_b, heads, dropout=0.0)
        self.gate = nn.Linear(2 * d_b, d_b)
        self.ln = nn.LayerNorm(d_b)
        self.head = nn.Linear(d_b, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        t = torch.arange(lookback)
        band_mask = (t[:, None] - t[None, :]).abs() <= band            # True = boleh attend
        self.register_buffer("band_mask", band_mask, persistent=False)

    def forward(self, xy_norm: torch.Tensor, exo: torch.Tensor) -> torch.Tensor:
        hy = self.cnn_y(xy_norm.unsqueeze(-1))
        he = self.cnn_e(exo)
        att = self.attn(hy, he, mask=self.band_mask)
        g = torch.sigmoid(self.gate(torch.cat([hy, he], dim=-1)))
        hf = self.ln(hy + g * att)
        return self.head(hf).squeeze(-1)       # u: [B, L]
