"""Uji properti matematis arsitektur (proposisi pada kajian_teoritis.tex) dan uji forward/backward.

Jalankan: python main.py selftest
"""
from __future__ import annotations

import torch

import config as C
from pipelines.model.adaptive_patchtst import AdaptivePatchTST, count_parameters
from pipelines.model.layers import DecoderLayer
from pipelines.model.partition import area_resample, boundaries


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'OK' if ok else 'GAGAL'}] {name}{(' - ' + detail) if detail else ''}")
    return ok


def run() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L, T = C.WINDOW["lookback"], C.WINDOW["horizon"]
    N, Pr, a = C.MODEL["n_patches"], C.MODEL["resample_points"], C.MODEL["density_floor"]
    B = 64
    results = []
    print(f"Perangkat: {dev}; L={L}, T={T}, N={N}, P_r={Pr}, a={a}")

    # Prop. nest: u konstan -> partisi seragam e_n = n L / N
    e, ln, _, _, _ = boundaries(torch.full((B, L), 0.7, dtype=torch.float64), N, a)
    ref = torch.arange(N + 1, dtype=torch.float64) * L / N
    results.append(_check("Prop. nest (u konstan -> PatchTST)", torch.allclose(e, ref.expand_as(e), atol=1e-9),
                          f"max |e - nL/N| = {(e - ref).abs().max():.2e}"))

    # Prop. mono + bounds untuk u ekstrem
    u = torch.randn(B, L, dtype=torch.float64) * 8
    e, ln, _, d, pbar = boundaries(u, N, a)
    pmin, pmax = a / (a + 1) * L / N, (a + 1) / a * L / N
    results.append(_check("Prop. mono (batas naik tegas, e0=0, eN=L)",
                          bool((ln > 0).all()) and float(e[:, 0].abs().max()) == 0 and torch.allclose(e[:, -1], torch.full((B,), float(L), dtype=torch.float64))))
    results.append(_check("Prop. bounds (P_min <= l_n <= P_max)",
                          bool((ln >= pmin - 1e-9).all() and (ln <= pmax + 1e-9).all()),
                          f"l in [{ln.min():.3f}, {ln.max():.3f}], batas [{pmin:.1f}, {pmax:.1f}]"))
    kl = (pbar * torch.log(pbar * L)).sum(-1)
    results.append(_check("Prop. KL (KL(pbar||U) <= log(1+1/a))", bool((kl <= torch.log(torch.tensor(1 + 1 / a)) + 1e-9).all()),
                          f"maks KL = {kl.max():.4f}"))

    # Prop. jac: Jacobian autograd = bentuk tertutup, invarian skala, batas 1/(4a)
    u = torch.randn(1, L, dtype=torch.float64, requires_grad=True)
    jac_u = torch.autograd.functional.jacobian(lambda v: boundaries(v, N, a)[0], u).squeeze()   # [N+1, L]
    d = (a + torch.sigmoid(u)).detach().squeeze()
    S = torch.cat([torch.zeros(1, dtype=torch.float64), d.cumsum(0)])
    Z = S[-1]
    worst, scale = 0.0, 0.0
    for n in range(1, N):
        qn = n / N
        k = int(torch.searchsorted(S, torch.tensor([qn * Z], dtype=torch.float64))[0].clamp(1, L))
        theta = (qn * Z - S[k - 1]) / d[k - 1]
        jd = torch.full((L,), qn, dtype=torch.float64)
        jd[: k - 1] = qn - 1
        jd[k - 1] = qn - theta
        jd = jd / d[k - 1]
        sig = torch.sigmoid(u.detach().squeeze())
        closed = jd * sig * (1 - sig)
        worst = max(worst, float((closed - jac_u[n]).abs().max()))
        scale = max(scale, float((d * jd).sum().abs()))
    results.append(_check("Prop. jac (autograd = bentuk tertutup)", worst < 1e-9, f"maks selisih {worst:.2e}"))
    results.append(_check("Prop. jac (invarian skala: sum_j d_j de/dd_j = 0)", scale < 1e-9, f"{scale:.2e}"))
    results.append(_check("Prop. jac (|de/du| <= 1/(4a))", float(jac_u.abs().max()) <= 1 / (4 * a) + 1e-12,
                          f"maks {float(jac_u.abs().max()):.4f} <= {1 / (4 * a):.4f}"))

    # Prop. resample: eksak pada partisi seragam (P_r = L/N), konservasi massa, stabilitas
    x = torch.randn(B, L, 3, dtype=torch.float64)
    e_u = (torch.arange(N + 1, dtype=torch.float64) * L / N).expand(B, -1)
    if L % N == 0:
        p = area_resample(x, e_u, L // N)
        results.append(_check("Prop. resample (eksak pada partisi seragam)",
                              torch.allclose(p.reshape(B, L, 3), x, atol=1e-10)))
    e, ln, _, _, _ = boundaries(torch.randn(B, L, dtype=torch.float64) * 3, N, a)
    p = area_resample(x, e, Pr)
    mass = (p * (ln / Pr)[:, :, None, None]).sum(dim=(1, 2))
    results.append(_check("Prop. resample (konservasi massa)", torch.allclose(mass, x.sum(1), atol=1e-9),
                          f"maks selisih {(mass - x.sum(1)).abs().max():.2e}"))
    results.append(_check("Prop. resample (min x <= p <= max x)",
                          bool((p.amin(dim=(1, 2)) >= x.amin(1) - 1e-9).all() and (p.amax(dim=(1, 2)) <= x.amax(1) + 1e-9).all())))

    # Prop. perm: decoder invarian terhadap permutasi token memori
    dec = DecoderLayer(32, 4, 64, 0.0).double().eval()
    q = torch.randn(4, 5, 32, dtype=torch.float64)
    mem = torch.randn(4, 9, 32, dtype=torch.float64)
    perm = torch.randperm(9)
    results.append(_check("Prop. perm (decoder invarian slot)", torch.allclose(dec(q, mem), dec(q, mem[:, perm]), atol=1e-10)))

    # Model lengkap: forward/backward, urutan kuantil, mask malam, inisialisasi = PatchTST
    E, Ef, Cn, A, S_ = len(C.PREPROCESS["past_vars"]), len(C.PREPROCESS["future_vars"]), 6, 7, 100
    model = AdaptivePatchTST(C.MODEL, L, T, E, Ef, Cn, A, S_).to(dev)
    b = {"x_y": torch.rand(B, L, device=dev), "x_e": torch.randn(B, L, E, device=dev),
         "x_f": torch.randn(B, T, Ef, device=dev), "c_past": torch.randn(B, L, Cn, device=dev),
         "c_fut": torch.randn(B, T, Cn, device=dev), "m": (torch.rand(B, T, device=dev) > 0.4).float(),
         "sid": torch.randint(0, S_, (B,), device=dev), "psi": torch.randn(B, A, device=dev),
         "chi": torch.zeros(B, device=dev)}
    out = model(b)
    qv = out["q"]
    results.append(_check("Model: bentuk output", tuple(qv.shape) == (B, T, len(C.MODEL["quantiles"]))))
    results.append(_check("Model: kuantil terurut & non-negatif", bool((qv[..., 1:] >= qv[..., :-1]).all() and (qv >= 0).all())))
    results.append(_check("Model: output 0 saat mask malam", bool((qv[b["m"] == 0] == 0).all())))
    ref = (torch.arange(N + 1, device=dev, dtype=torch.float32) * L / N)
    results.append(_check("Model: inisialisasi = partisi PatchTST", torch.allclose(out["e"], ref.expand_as(out["e"]), atol=1e-4)))
    loss = qv.mean() + out["u"].pow(2).mean()
    loss.backward()
    g_head = model.boundary.head.weight.grad
    finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    results.append(_check("Model: gradien terhingga", bool(finite)))
    results.append(_check("Model: gradien loss forecast mencapai boundary head",
                          g_head is not None and float(g_head.abs().sum()) > 0,
                          f"|grad w_u| = {float(g_head.abs().sum()) if g_head is not None else 0:.2e}"))
    pc = count_parameters(model)
    print(f"  Parameter: total {pc['total']:,} (tanpa tabel embedding {pc['total_excluding_embedding_table']:,})")
    print(f"  Per modul: {pc['by_module']}")
    m2 = AdaptivePatchTST(dict(C.MODEL, adaptive=False), L, T, E, Ef, Cn, A, S_).to(dev)
    results.append(_check("Ablasi adaptive=False (partisi seragam) berjalan", tuple(m2(b)["q"].shape) == (B, T, 3)))
    print(f"\n{sum(results)}/{len(results)} uji lolos")
    if not all(results):
        raise SystemExit(1)
