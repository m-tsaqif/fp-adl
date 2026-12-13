"""Exogenous-Aware Learnable-Boundary Adaptive PatchTST (model lengkap, Stage 1-6).

Input batch (dict tensor):
    x_y   [B, L]       target look-back (capacity factor)
    x_e   [B, L, E]    past exogenous (terstandar global)
    x_f   [B, T, Ef]   future-known (terstandar dengan konstanta yang sama)
    c_past[B, L, C], c_fut [B, T, C]  known time features
    m     [B, T]       known mask (1 = siang); output dikali mask ini
    sid   [B]          identitas sistem (0 = unknown), psi [B, A] atribut statis, chi [B] fase jam awal window
Output dict:
    q [B, T, Q] kuantil forecast (cf, non-negatif, terurut), u [B, L], pbar [B, L], d [B, L],
    e [B, N+1] batas patch, alpha [B, N, E] bobot variable selection
Keluaran kuantil (q2.5, q50, q97.5) memakai head W_o berdimensi P_out x Q; kuantil bawah/atas dibentuk
sebagai median -/+ softplus(offset) agar tidak saling silang (perluasan output head pada eq:output).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipelines.model.boundary import BoundaryPredictor
from pipelines.model.fusion import PatchFusion, TimeEncoding
from pipelines.model.layers import DecoderLayer, EncoderLayer, RevIN
from pipelines.model.partition import area_resample, boundaries


class AdaptivePatchTST(nn.Module):
    def __init__(self, cfg: dict, lookback: int, horizon: int, n_past: int, n_future: int, n_time: int,
                 n_static: int, n_series: int):
        super().__init__()
        self.cfg = dict(cfg)
        self.L, self.T = lookback, horizon
        self.N, self.Pr = cfg["n_patches"], cfg["resample_points"]
        self.a = float(cfg["density_floor"])
        self.Pout = cfg["out_patch"]
        assert horizon % self.Pout == 0, "horizon harus kelipatan out_patch"
        self.M = horizon // self.Pout
        self.quantiles = list(cfg["quantiles"])
        self.Q = len(self.quantiles)
        assert self.Q % 2 == 1 and abs(self.quantiles[self.Q // 2] - 0.5) < 1e-9, "kuantil harus simetris dengan median di tengah"
        self.use_past = bool(cfg["use_past_exog"]) and n_past > 0
        self.use_future = bool(cfg["use_future_exog"]) and n_future > 0
        self.use_sid = bool(cfg["use_series_id"])
        self.adaptive = bool(cfg["adaptive"])
        self.use_mask = bool(cfg["use_known_mask"])
        self.beta = float(cfg["softplus_beta"])
        E = n_past if self.use_past else 0
        Ef = n_future if self.use_future else 0
        D, dff, H, p = cfg["d_model"], cfg["d_ff"], cfg["n_heads"], cfg["dropout"]

        # Stage 1
        self.revin = RevIN(cfg["revin_eps"])
        # Stage 2
        self.boundary = BoundaryPredictor(E + n_time, cfg["d_boundary"], cfg["boundary_kernel"],
                                          cfg["boundary_heads"], cfg["band_width"], lookback) if self.adaptive else None
        # Stage 4
        self.fusion = PatchFusion(self.Pr, D, E)
        self.time_enc = TimeEncoding(D, cfg["dur_hidden"], cfg["seasonal_period"])
        self.static_proj = nn.Linear(n_static, D)
        if self.use_sid:
            self.series_emb = nn.Embedding(n_series, cfg["series_emb_dim"])
            self.series_proj = nn.Linear(cfg["series_emb_dim"], D, bias=False)
            nn.init.normal_(self.series_emb.weight, std=0.02)
        # Stage 5
        self.encoder = nn.ModuleList([EncoderLayer(D, H, dff, p) for _ in range(cfg["n_enc_layers"])])
        self.enc_ln = nn.LayerNorm(D)
        # Stage 6
        self.query_proj = nn.Linear(self.Pout * (Ef + n_time), D)
        self.query_pos = nn.Parameter(torch.zeros(self.M, D))
        nn.init.normal_(self.query_pos, std=0.02)
        self.decoder = nn.ModuleList([DecoderLayer(D, H, dff, p) for _ in range(cfg["n_dec_layers"])])
        self.out_ln = nn.LayerNorm(D)
        self.out = nn.Linear(D, self.Pout * self.Q)

    # ------------------------------------------------------------------ helpers
    def _ordered_quantiles(self, o: torch.Tensor) -> torch.Tensor:
        """o [B, T, Q] mentah -> kuantil terurut: median -/+ jumlah kumulatif softplus."""
        c = self.Q // 2
        med = o[..., c:c + 1]
        if self.Q == 1:
            return med
        lo = med - torch.cumsum(F.softplus(o[..., :c].flip(-1)), dim=-1).flip(-1)
        hi = med + torch.cumsum(F.softplus(o[..., c + 1:]), dim=-1)
        return torch.cat([lo, med, hi], dim=-1)

    def _softplus_beta(self, z: torch.Tensor) -> torch.Tensor:
        return F.softplus(z, beta=self.beta)

    # ------------------------------------------------------------------ forward
    def forward(self, b: dict) -> dict:
        x_y = b["x_y"]
        B = x_y.shape[0]
        # Stage 1
        xn, mu, sd = self.revin(x_y)
        exo = torch.cat([b["x_e"], b["c_past"]], dim=-1) if self.use_past else b["c_past"]
        # Stage 2
        if self.adaptive:
            u = self.boundary(xn, exo)
        else:
            u = xn.new_zeros(B, self.L)
        # Stage 3 + 4 (float32)
        with torch.autocast(device_type=x_y.device.type, enabled=False):
            e, lengths, centers, d, pbar = boundaries(u.float(), self.N, self.a)
            chans = torch.cat([xn.float().unsqueeze(-1), b["x_e"].float()], dim=-1) if self.use_past \
                else xn.float().unsqueeze(-1)
            p = area_resample(chans, e, self.Pr)                              # [B, N, P_r, 1+E]
        z, alpha = self.fusion(p[..., 0], p[..., 1:] if self.use_past else None)
        tokens = z + self.time_enc(lengths, centers, b["chi"])
        z0 = self.static_proj(b["psi"])
        if self.use_sid:
            z0 = z0 + self.series_proj(self.series_emb(b["sid"]))
        h = torch.cat([z0.unsqueeze(1), tokens], dim=1)                       # [B, N+1, D]
        # Stage 5
        for layer in self.encoder:
            h = layer(h)
        memory = self.enc_ln(h)
        # Stage 6
        U = torch.cat([b["x_f"], b["c_fut"]], dim=-1) if self.use_future else b["c_fut"]
        qd = self.query_proj(U.reshape(B, self.M, -1)) + self.query_pos
        for layer in self.decoder:
            qd = layer(qd, memory)
        o = self.out(self.out_ln(qd)).view(B, self.M, self.Pout, self.Q).reshape(B, self.T, self.Q)
        with torch.autocast(device_type=x_y.device.type, enabled=False):
            qn = self._ordered_quantiles(o.float())
            raw = self.revin.inverse(qn, mu.float(), sd.float())
            y = self._softplus_beta(raw)
            if self.use_mask:
                y = y * b["m"].unsqueeze(-1)
            y = torch.sort(y, dim=-1).values
        return {"q": y, "u": u, "pbar": pbar, "d": d, "e": e, "lengths": lengths, "alpha": alpha}


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if n.startswith("series_emb."))
    groups = {}
    for n, p in model.named_parameters():
        g = n.split(".")[0]
        groups[g] = groups.get(g, 0) + p.numel()
    return {"total": total, "series_embedding_table": emb, "total_excluding_embedding_table": total - emb,
            "by_module": groups}
