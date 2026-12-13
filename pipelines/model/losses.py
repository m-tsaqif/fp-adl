"""Fungsi loss (kajian_teoritis Section "Training Objective").

L = L_forecast + lambda_1 L_TV + lambda_2 L_prior
  L_forecast : rata-rata pinball loss kuantil, berbobot horizon varpi_h = m_h + eps (1 - m_h),
               hanya pada target yang teramati
  L_TV       : (1/(L-1)) sum_t sqrt((u_{t+1} - u_t)^2 + eps)
  L_prior    : KL(pbar || Uniform) = sum_t pbar_t log(L pbar_t)
"""
from __future__ import annotations

import torch


def pinball_loss(q: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor,
                 quantiles: torch.Tensor) -> torch.Tensor:
    """q [B, T, Q], y [B, T], valid [B, T] bool, weight [B, T], quantiles [Q]."""
    diff = torch.nan_to_num(y).unsqueeze(-1) - q
    loss = torch.maximum(quantiles * diff, (quantiles - 1) * diff).mean(dim=-1)   # [B, T]
    w = weight * valid.to(q.dtype)
    return (loss * w).sum() / w.sum().clamp_min(1.0)


def tv_loss(u: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt((u[:, 1:] - u[:, :-1]) ** 2 + eps).mean()


def kl_uniform(pbar: torch.Tensor) -> torch.Tensor:
    L = pbar.shape[-1]
    return (pbar * torch.log(pbar * L + 1e-12)).sum(dim=-1).mean()
