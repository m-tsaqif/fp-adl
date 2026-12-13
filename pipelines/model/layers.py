"""Blok dasar: RevIN, multi-head attention (SDPA), FFN, lapisan encoder/decoder pre-LN.

Persamaan mengacu ke kajian-arsitektur/kajian_teoritis.tex (Stage 1, 5, 6).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible instance normalisation, persamaan (eq:revin)."""

    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        mu = x.mean(dim=-1, keepdim=True)
        sd = x.std(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mu) / (sd + self.eps) + self.beta, mu, sd

    def inverse(self, v: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
        # v: [B, T, Q]; mu, sd: [B, 1]
        return mu.unsqueeze(-1) + (sd.unsqueeze(-1) + self.eps) * (v - self.beta) / self.gamma


class MHA(nn.Module):
    """Multi-head attention dengan scaled_dot_product_attention (MHSA bila xq = xkv, MHCA bila tidak)."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert d % heads == 0, "d_model harus habis dibagi jumlah head"
        self.h, self.dh, self.p = heads, d // heads, dropout
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, xq: torch.Tensor, xkv: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, nq, d = xq.shape
        nk = xkv.shape[1]
        q = self.q(xq).view(B, nq, self.h, self.dh).transpose(1, 2)
        k = self.k(xkv).view(B, nk, self.h, self.dh).transpose(1, 2)
        v = self.v(xkv).view(B, nk, self.h, self.dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.p if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(B, nq, d))


class FFN(nn.Module):
    def __init__(self, d: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    """Z' = Z + MHSA(LN(Z)),  Z_next = Z' + FFN(LN(Z'))   (Stage 5)."""

    def __init__(self, d: int, heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHA(d, heads, dropout)
        self.ffn = FFN(d, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, z):
        h = self.ln1(z)
        z = z + self.drop(self.attn(h, h))
        return z + self.drop(self.ffn(self.ln2(z)))


class DecoderLayer(nn.Module):
    """Q' = Q + MHSA(LN Q); Q'' = Q' + MHCA(LN Q', Z); Q_next = Q'' + FFN(LN Q'')   (Stage 6)."""

    def __init__(self, d: int, heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = MHA(d, heads, dropout)
        self.cross_attn = MHA(d, heads, dropout)
        self.ffn = FFN(d, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, memory):
        h = self.ln1(q)
        q = q + self.drop(self.self_attn(h, h))
        q = q + self.drop(self.cross_attn(self.ln2(q), memory))
        return q + self.drop(self.ffn(self.ln3(q)))
