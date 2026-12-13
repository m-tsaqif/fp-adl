"""Wavelet-Energy-Driven dynamic patching (Alsree et al., 2026): IMPLEMENTASI ULANG dari paper.

Repo resmi (github.com/hafizalsree/dwt-dynamic-patching) belum berisi kode ("Code will be added shortly"),
sehingga model ini ditulis dari deskripsi paper, mode "Learned" (hasil utama paper):

1. RevIN, lalu DWT J level dengan filter (h, g) yang dapat dilatih, diinisialisasi db8 (16 tap),
   ikatan QMF dilepas. Rekonstruksi per pita r_s (panjang L) dengan sintesis memakai filter yang sama
   (adjoin / transposed convolution), s = d_1..d_J, a_J.
2. Batas patch: energi pita detail per window dasar b, E_w[s] = sum_t r_s(t)^2; pita dominan
   m_w = argmax_s E_w[s]; window bertetangga dengan pita dominan sama digabung menjadi satu patch.
   Batas dihitung dari filter inisialisasi yang dibekukan (deterministik), sesuai paper.
3. Embedding patch p_i = W_p[max; mean; min dari v_t = W_in x_t di dalam patch] + ScaleEmb[pita dominan]
   + PosEmb[i]; patch kosong (padding) di-mask.
4. Token skala u_s = W_s r_s (S = J + 1 token), C = LN(U + CrossAttn(Q = U, K = V = P)).
5. Encoder Transformer kausal atas S token skala, head flatten S x d -> H, de-normalisasi RevIN.

Pilihan implementasi yang tidak dirinci paper (dicatat di README): ekstensi batas sirkular, urutan token
skala kasar -> halus (a_J, d_J, ..., d_1) untuk mask kausal, proyeksi W_s terpisah per pita, positional
embedding dipelajari, RevIN affine, posisi dropout (fc_dropout setelah proyeksi patch/token skala).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipelines.baselines.common import BaselineModel

# Daubechies-8 (16 tap), filter low-pass dekomposisi (konvensi pywt `dec_lo`)
DB8_DEC_LO = [
    -0.00011747678400228192, 0.0006754494059985568, -0.0003917403729959771, -0.00487035299301066,
    0.008746094047015655, 0.013981027917015516, -0.04408825393106472, -0.01736930100202211,
    0.128747426620186, 0.00047248457399797254, -0.2840155429624281, -0.015829105256023893,
    0.5853546836548691, 0.6756307362980128, 0.3128715909144659, 0.05441584224308161,
]


def db8_filters() -> tuple[torch.Tensor, torch.Tensor]:
    """Bobot korelasi (h, g) untuk analisis: h = flip(dec_lo), g = QMF dari h. Ortonormal."""
    lo = torch.tensor(DB8_DEC_LO, dtype=torch.float64)
    h = lo.flip(0)
    k = torch.arange(h.numel())
    g = ((-1.0) ** k) * lo                    # g[k] = (-1)^k h[K-1-k]
    return h.float(), g.float()


def analysis(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [B, N] -> koefisien [B, N/2]: y[n] = sum_k w[k] x[(2n + k) mod N]."""
    K = w.numel()
    xp = torch.cat([x, x[:, :K - 2]], dim=1)
    return F.conv1d(xp.unsqueeze(1), w.view(1, 1, K).to(xp.dtype), stride=2).squeeze(1)


def synthesis(c: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Adjoin dari `analysis`: c [B, N/2] -> [B, N] (transposed conv lalu lipat sirkular)."""
    K = w.numel()
    n = 2 * c.shape[1]
    out = F.conv_transpose1d(c.unsqueeze(1), w.view(1, 1, K).to(c.dtype), stride=2).squeeze(1)
    head, tail = out[:, :n], out[:, n:]
    return torch.cat([head[:, :tail.shape[1]] + tail, head[:, tail.shape[1]:]], dim=1)


def band_reconstructions(x: torch.Tensor, h: torch.Tensor, g: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Kembalikan [r_d1, ..., r_dJ, r_aJ], masing-masing [B, L]; jumlahnya = x bila (h, g) ortonormal."""
    a, details = x, []
    for _ in range(levels):
        details.append(analysis(a, g))
        a = analysis(a, h)
    recs = []
    for j, d in enumerate(details, start=1):
        r = synthesis(d, g)
        for _ in range(j - 1):
            r = synthesis(r, h)
        recs.append(r)
    r = a
    for _ in range(levels):
        r = synthesis(r, h)
    recs.append(r)
    return recs


class RevIN(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(1))
        self.b = nn.Parameter(torch.zeros(1))

    def norm(self, x):
        self.mu = x.mean(dim=1, keepdim=True).detach()
        self.sd = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        return (x - self.mu) / self.sd * self.w + self.b

    def denorm(self, y):
        return (y - self.b) / (self.w + self.eps * self.eps) * self.sd + self.mu


class WaveletEnergyAdapter(BaselineModel):
    point = True

    def __init__(self, L: int, T: int, arch: dict, y_mu: float, y_sd: float, **_):
        super().__init__(y_mu, y_sd)
        J, b = int(arch["levels"]), int(arch["base_window"])
        if L % (2 ** J) or L % b:
            raise ValueError(f"L = {L} harus habis dibagi 2^J = {2 ** J} dan b = {b}")
        if arch.get("wavelet", "db8") != "db8" or arch.get("mode", "learned") != "learned":
            raise ValueError("Implementasi ini hanya mode 'learned' dengan inisialisasi db8")
        d, nh = int(arch["d_model"]), int(arch["n_heads"])
        self.L, self.T, self.J, self.b, self.nW, self.S = L, T, J, b, L // b, J + 1
        h, g = db8_filters()
        self.h = nn.Parameter(h.clone())
        self.g = nn.Parameter(g.clone())
        self.register_buffer("h0", h.clone())
        self.register_buffer("g0", g.clone())
        self.revin = RevIN()
        self.w_in = nn.Linear(1, d)
        self.w_p = nn.Linear(3 * d, d)
        self.scale_emb = nn.Embedding(J, d)
        self.pos_emb = nn.Embedding(self.nW, d)
        self.w_s = nn.ModuleList([nn.Linear(L, d) for _ in range(self.S)])
        self.fc_drop = nn.Dropout(float(arch["fc_dropout"]))
        self.cross = nn.MultiheadAttention(d, nh, dropout=float(arch["dropout"]), batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, nh, int(arch["d_ff"]), float(arch["dropout"]), activation="gelu",
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, int(arch["e_layers"]), enable_nested_tensor=False)
        self.register_buffer("causal", torch.triu(torch.full((self.S, self.S), float("-inf")), 1))
        self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(float(arch["head_dropout"])), nn.Linear(self.S * d, T))

    # ------------------------------------------------------------------ patching
    @torch.no_grad()
    def boundaries(self, xn: torch.Tensor):
        """Patch dari energi pita detail (filter inisialisasi beku). Kembalikan (id patch per window,
        pita dominan per patch, mask padding patch)."""
        B = xn.shape[0]
        with torch.autocast(device_type=xn.device.type, enabled=False):     # batas dihitung presisi penuh
            recs = band_reconstructions(xn.float(), self.h0, self.g0, self.J)[:self.J]
            energy = torch.stack([r.view(B, self.nW, self.b).square().sum(-1) for r in recs], dim=-1)
        dom = energy.argmax(dim=-1)                                            # [B, nW]
        new = torch.ones_like(dom)
        new[:, 1:] = (dom[:, 1:] != dom[:, :-1]).long()
        pid = new.cumsum(dim=1) - 1                                            # [B, nW]
        sigma = torch.zeros_like(dom).scatter_(1, pid, dom)
        pad = torch.arange(self.nW, device=xn.device)[None, :] > pid[:, -1:]
        return pid, sigma, pad

    def patch_tokens(self, xn, pid, sigma, pad):
        B, d = xn.shape[0], self.w_in.out_features
        v = self.w_in(xn.unsqueeze(-1))                                        # [B, L, d]
        idx = pid.repeat_interleave(self.b, dim=1).unsqueeze(-1).expand(-1, -1, d)
        base = v.new_zeros(B, self.nW, d)
        mx = base.scatter_reduce(1, idx, v, "amax", include_self=False)
        mean = base.scatter_reduce(1, idx, v, "mean", include_self=False)
        mn = base.scatter_reduce(1, idx, v, "amin", include_self=False)
        p = self.w_p(torch.cat([mx, mean, mn], dim=-1)) + self.scale_emb(sigma) + \
            self.pos_emb.weight[None].to(v.dtype)
        return self.fc_drop(p).masked_fill(pad.unsqueeze(-1), 0.0)

    def raw(self, b):
        xn = self.revin.norm(self.scale(b["x_y"]))                             # [B, L]
        pid, sigma, pad = self.boundaries(xn)
        p = self.patch_tokens(xn, pid, sigma, pad)                             # [B, nW, d]
        recs = band_reconstructions(xn, self.h, self.g, self.J)                # [d1..dJ, aJ]
        order = [recs[-1]] + recs[:-1][::-1]                                   # a_J, d_J, ..., d_1
        u = self.fc_drop(torch.stack([w(r) for w, r in zip(self.w_s, order)], dim=1))   # [B, S, d]
        att, _ = self.cross(u, p, p, key_padding_mask=pad, need_weights=False)
        c = self.cross_norm(u + att)
        z = self.encoder(c, mask=self.causal, is_causal=True)
        y = self.head(z)                                                       # [B, T]
        return self.unscale(self.revin.denorm(y)), None
