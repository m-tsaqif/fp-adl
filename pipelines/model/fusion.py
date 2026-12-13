"""Stage 4 (lanjutan): embedding patch, variable selection + gated fusion, encoding durasi/waktu.

h^y_n = W_y^T p^y_n + b_y,   h^e_{n,j} = W_j^T p^e_{n,j} + b_j
alpha_{n,j} = softmax_j( v^T tanh(W_a [h^y_n || h^e_{n,j}] + b_a) )
h_bar^e_n = sum_j alpha_{n,j} h^e_{n,j},  gamma_n = sigmoid(W_g [h^y_n || h_bar^e_n] + b_g)
z_n = h^y_n + gamma_n * h_bar^e_n                                              (eq:fusion)
phi_dur(l) = W_d2^T GELU(w_d1 log l + b_d1) + b_d2
PE(c)_{2i} = sin(w_i c), PE(c)_{2i+1} = cos(w_i c), w_i = 10000^{-2i/D}
phi_seas(c) = W_h^T (sin 2 pi eta / s0, cos 2 pi eta / s0) + b_h, eta = (chi + c) mod s0
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PatchFusion(nn.Module):
    def __init__(self, n_points: int, d: int, n_exo: int):
        super().__init__()
        self.n_exo = n_exo
        self.emb_y = nn.Linear(n_points, d)
        if n_exo > 0:
            self.w_e = nn.Parameter(torch.empty(n_exo, n_points, d))
            self.b_e = nn.Parameter(torch.zeros(n_exo, d))
            nn.init.xavier_uniform_(self.w_e.view(n_exo * n_points, d))
            self.sel = nn.Linear(2 * d, d)
            self.sel_v = nn.Linear(d, 1, bias=False)
            self.gate = nn.Linear(2 * d, d)

    def forward(self, p_y: torch.Tensor, p_e: torch.Tensor | None):
        """p_y: [B, N, P_r], p_e: [B, N, P_r, E] -> z [B, N, D], alpha [B, N, E] (atau None)."""
        hy = self.emb_y(p_y)
        if self.n_exo == 0 or p_e is None:
            return hy, None
        he = torch.einsum("bnpe,epd->bned", p_e, self.w_e) + self.b_e         # [B, N, E, D]
        hy_e = hy.unsqueeze(2).expand(-1, -1, self.n_exo, -1)
        score = self.sel_v(torch.tanh(self.sel(torch.cat([hy_e, he], dim=-1)))).squeeze(-1)
        alpha = torch.softmax(score, dim=-1)
        hbar = (alpha.unsqueeze(-1) * he).sum(dim=2)
        gamma = torch.sigmoid(self.gate(torch.cat([hy, hbar], dim=-1)))
        return hy + gamma * hbar, alpha


class TimeEncoding(nn.Module):
    """Encoding posisi berbasis waktu kontinu: durasi, sinusoidal pusat patch, fase musiman."""

    def __init__(self, d: int, dur_hidden: int, period: float):
        super().__init__()
        self.dur = nn.Sequential(nn.Linear(1, dur_hidden), nn.GELU(), nn.Linear(dur_hidden, d))
        self.seas = nn.Linear(2, d)
        self.period = period
        i = torch.arange(0, d, 2, dtype=torch.float32)
        self.register_buffer("omega", torch.exp(-math.log(10000.0) * i / d), persistent=False)
        self.d = d

    def forward(self, lengths: torch.Tensor, centers: torch.Tensor, chi: torch.Tensor) -> torch.Tensor:
        dur = self.dur(torch.log(lengths).unsqueeze(-1))
        ang = centers.unsqueeze(-1) * self.omega                               # [B, N, D/2]
        pe = torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)[..., : self.d]
        eta = torch.remainder(chi.unsqueeze(-1) + centers, self.period) * (2 * math.pi / self.period)
        seas = self.seas(torch.stack([torch.sin(eta), torch.cos(eta)], dim=-1))
        return dur + pe + seas
