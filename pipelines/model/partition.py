"""Stage 3 (batas monoton terdiferensiasi) dan Stage 4 (resampling yang menjaga luas).

Boundaries (Definition: bounded density, CDF and boundaries):
    d_t = a + sigmoid(u_t),  S_k = sum_{t<=k} d_t,  Z = S_L
    e_n = F^{-1}(n / N) = (k_n - 1) + (q_n Z - S_{k_n - 1}) / d_{k_n},  k_n = min{k : S_k >= q_n Z}
Area-preserving resampling (eq:resample):
    X(xi) = integral_0^xi x,  p_{n,j} = [X(tau_{n,j}) - X(tau_{n,j-1})] / Delta_n,
    tau_{n,j} = e_{n-1} + j Delta_n,  Delta_n = l_n / P_r
Indeks k_n dan floor(tau) diperlakukan konstan (lokal) sehingga autograd menghasilkan Jacobian
bentuk tertutup (eq:jac) dan gradien batas resampling (eq:resgrad).
Selalu dijalankan dalam float32.
"""
from __future__ import annotations

import torch


def boundaries(u: torch.Tensor, n_patches: int, a: float):
    """u: [B, L] -> e [B, N+1], lengths [B, N], centers [B, N], d [B, L], pbar [B, L]."""
    B, L = u.shape
    d = a + torch.sigmoid(u)
    S = torch.cat([u.new_zeros(B, 1), d.cumsum(dim=-1)], dim=-1)          # S_0..S_L
    Z = S[:, -1:]
    q = torch.arange(n_patches + 1, device=u.device, dtype=u.dtype) / n_patches
    target = q.unsqueeze(0) * Z                                            # q_n Z
    k = torch.searchsorted(S.detach().contiguous(), target.detach().contiguous(), right=False)
    k = k.clamp(1, L)
    s_prev = S.gather(1, k - 1)
    d_k = d.gather(1, k - 1)
    e_mid = (k - 1).to(u.dtype) + (target - s_prev) / d_k
    e = torch.cat([u.new_zeros(B, 1), e_mid[:, 1:-1], u.new_full((B, 1), float(L))], dim=-1)
    lengths = e[:, 1:] - e[:, :-1]
    centers = 0.5 * (e[:, 1:] + e[:, :-1])
    return e, lengths, centers, d, d / Z


def area_resample(x: torch.Tensor, e: torch.Tensor, n_points: int) -> torch.Tensor:
    """x: [B, L, Ch] (konstan per langkah pada (t-1, t]), e: [B, N+1] -> [B, N, P_r, Ch]."""
    B, L, Ch = x.shape
    N = e.shape[1] - 1
    prefix = torch.cat([x.new_zeros(B, 1, Ch), x.cumsum(dim=1)], dim=1)   # X pada titik bulat
    lengths = e[:, 1:] - e[:, :-1]
    j = torch.arange(n_points + 1, device=x.device, dtype=x.dtype) / n_points
    tau = (e[:, :-1, None] + lengths[:, :, None] * j).reshape(B, -1).clamp(0.0, float(L))
    i = tau.detach().floor().long().clamp(0, L - 1)
    frac = (tau - i.to(x.dtype)).unsqueeze(-1)
    idx = i.unsqueeze(-1).expand(-1, -1, Ch)
    X = prefix.gather(1, idx) + frac * x.gather(1, idx)                   # integral kumulatif di tau
    X = X.view(B, N, n_points + 1, Ch)
    delta = (lengths / n_points)[:, :, None, None]
    return (X[:, :, 1:] - X[:, :, :-1]) / delta
