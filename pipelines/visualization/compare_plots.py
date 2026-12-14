"""Grafik perbandingan model untuk paper (selain tabel metrik).

    python main.py paper-figures

Membaca: outputs/comparison/benchmark/*.npz (subset window test bersama), outputs/comparison/significance,
outputs/forecasting/<run>/ (metrik penuh, interpretabilitas), outputs/training/<run>/history.csv,
outputs/eda/roughness.json. Menulis: outputs/comparison/figures/fig_*.pdf/.png dan paper_tables.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import load_json, save_json
from pipelines.forecasting.benchmark import SPLITS, bench_dir
from pipelines.forecasting.significance import holm
from pipelines.visualization import paper_style as PS

MAIN = ["adaptive_patchtst", "gru", "lstm", "timexer", "patchtst", "entrope", "wavelet", "timemosaic_bnrecal"]
ABLATIONS = [("adaptive_patchtst", "Full model"), ("abl_uniform", "Uniform patches"),
             ("abl_no_future", "No future-known covariates"), ("abl_no_past", "No past covariates"),
             ("abl_no_id", "No series identity"), ("abl_target_only", "Target only (no covariates)")]
SPLIT_LABEL = {"test_seen": "Seen systems", "test_holdout": "Hold-out systems (cold start)"}


def fig_dir():
    return C.OUTPUT_DIR / "comparison" / "figures"


def _bench(run):
    p = bench_dir() / f"{run}.npz"
    return np.load(p) if p.exists() else None


def _ratio(z, group, key, si=None):
    a, n = z[f"{group}_{key}"], z[f"{group}_n"]
    if si is not None:
        a, n = a[si], n[si]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, a / n, np.nan)


def _avail(runs):
    return [r for r in runs if (bench_dir() / f"{r}.npz").exists()]


# ------------------------------------------------------------------ horizon
def fig_horizon(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(PS.DOUBLE, 2.5), sharey=True)
    for si, split in enumerate(SPLITS):
        ax = axes[si]
        for r in runs + ["persistence"]:
            z = _bench(r)
            if z is None:
                continue
            mae = _ratio(z, "hour", "ae", si)
            n = z["hour_n"][si]
            h = np.arange(1, len(mae) + 1)
            ok = n > 0.002 * n.max()
            st = PS.style(r)
            ax.plot(h[ok], mae[ok], color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                    markersize=2.4, lw=0.9 if r != "adaptive_patchtst" else 1.5, label=st["label"],
                    zorder=3 if r == "adaptive_patchtst" else 2)
        ax.set_xlabel("Lead time (h); equals the UTC hour of the target")
        ax.set_xlim(3, 22)
        ax.set_xticks(range(4, 23, 2))
        ax.set_title(SPLIT_LABEL[split], loc="left")
        PS.panel(ax, "(a)" if si == 0 else "(b)")
    axes[0].set_ylabel("MAE (capacity factor)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    PS.save(fig, path)


# ------------------------------------------------------------------ sky condition
def fig_sky(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(PS.DOUBLE, 2.35), sharey=True)
    cls = ["Overcast", "Mixed", "Clear"]
    width = 0.8 / len(runs)
    table = {}
    for si, split in enumerate(SPLITS):
        ax = axes[si]
        pz = _bench("persistence")
        pers = _ratio(pz, "sky", "ae", si)
        for k, r in enumerate(runs):
            z = _bench(r)
            mae = _ratio(z, "sky", "ae", si)
            skill = 1 - mae / pers
            table.setdefault(r, {})[split] = {c: float(v) for c, v in zip(cls, mae)}
            st = PS.style(r)
            x = np.arange(3) + (k - (len(runs) - 1) / 2) * width
            ax.bar(x, skill, width=width * 0.92, color=st["color"], label=st["label"], edgecolor="white", lw=0.3)
        ax.set_xticks(range(3)); ax.set_xticklabels(cls)
        ax.axhline(0, color=PS.INK2, lw=0.5)
        ax.set_title(SPLIT_LABEL[split], loc="left")
        PS.panel(ax, "(a)" if si == 0 else "(b)")
    axes[0].set_ylabel("MAE skill vs. 24-h persistence")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    PS.save(fig, path)
    return table


# ------------------------------------------------------------------ intervals
def fig_intervals(runs, path):
    fig, axes = plt.subplots(1, 3, figsize=(PS.DOUBLE, 2.3), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    for r in runs:
        z = _bench(r)
        cov = _ratio(z, "hour", "cov", 0)
        n = z["hour_n"][0]
        h = np.arange(1, len(cov) + 1)
        ok = n > 0.01 * n.max()
        st = PS.style(r)
        ax.plot(h[ok], cov[ok], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], markersize=2.2,
                lw=0.8 if r != "adaptive_patchtst" else 1.4, label=st["label"])
    ax.axhline(0.95, color=PS.INK, lw=0.6, ls="--")
    ax.set_xlabel("Lead time (h)"); ax.set_ylabel("PICP (seen systems)")
    ax.set_ylim(0.80, 1.0)
    PS.panel(ax, "(a)")
    rows = []
    for r in runs:
        z = _bench(r)
        for si, split in enumerate(SPLITS):
            n = z["day_n"][si].sum()
            rows.append({"run": r, "split": split, "PICP": z["day_cov"][si].sum() / n,
                         "MPIW": z["day_wid"][si].sum() / n, "Winkler": z["day_wink"][si].sum() / n})
    df = pd.DataFrame(rows)
    ax = axes[1]
    for r in runs:
        d = df[(df.run == r) & (df.split == "test_seen")].iloc[0]
        dh = df[(df.run == r) & (df.split == "test_holdout")].iloc[0]
        st = PS.style(r)
        ax.scatter(d.MPIW, d.PICP, color=st["color"], marker=st["marker"] or "o", s=22, zorder=3, edgecolors="white",
                   linewidths=0.4)
        ax.scatter(dh.MPIW, dh.PICP, facecolors="none", edgecolors=st["color"], marker=st["marker"] or "o", s=22,
                   linewidths=0.8, zorder=3)
    ax.axhline(0.95, color=PS.INK, lw=0.6, ls="--")
    ax.set_xlabel("MPIW (capacity factor)"); ax.set_ylabel("PICP")
    ax.text(0.98, 0.04, "filled: seen\nhollow: hold-out", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.3, color=PS.INK2)
    PS.panel(ax, "(b)")
    ax = axes[2]
    d = df[df.split == "test_seen"].set_index("run").loc[runs]
    dh = df[df.split == "test_holdout"].set_index("run").loc[runs]
    y = np.arange(len(runs))
    ax.barh(y + 0.2, d.Winkler, height=0.38, color=[PS.style(r)["color"] for r in runs])
    ax.barh(y - 0.2, dh.Winkler, height=0.38, color="white", edgecolor=[PS.style(r)["color"] for r in runs], lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([PS.label(r) for r in runs], fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("Winkler score, 95% (lower is better)")
    ax.set_xlim(left=0)
    PS.panel(ax, "(c)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.45, -0.2))
    fig.tight_layout(w_pad=1.0)
    PS.save(fig, path)
    return df


# ------------------------------------------------------------------ examples
def fig_examples(path, show=("adaptive_patchtst", "gru", "timexer", "patchtst")):
    meta = load_json(bench_dir() / "meta.json")
    zs = {r: _bench(r) for r in show}
    base = zs[show[0]]
    L, T = base["ex_x"].shape[1], base["ex_y"].shape[1]
    fig, axes = plt.subplots(2, 2, figsize=(PS.DOUBLE, 3.9), sharey=False)
    hist = 48
    for i, ax in enumerate(axes.flat):
        x = base["ex_x"][i]
        y = base["ex_y"][i].astype(float)
        y[~base["ex_valid"][i].astype(bool)] = np.nan
        th = np.arange(-hist + 1, 1)
        tf = np.arange(1, T + 1)
        ax.plot(th, x[-hist:], color=PS.INK, lw=0.9)
        ax.plot(tf, y, color=PS.INK, lw=0.9, label="Observed")
        st = PS.style(show[0])
        ax.fill_between(tf, base["ex_lo"][i], base["ex_hi"][i], color=PS.BAND, lw=0, label="Proposed 95% interval")
        for r in show:
            z = zs[r]
            s = PS.style(r)
            ax.plot(tf, z["ex_med"][i], color=s["color"], linestyle=s["linestyle"], lw=1.4 if r == show[0] else 0.9,
                    label=s["label"])
        ax.axvline(0.5, color=PS.INK2, lw=0.5, ls=":")
        ax.set_xlim(-hist + 1, T)
        lab = meta["example_labels"][i].replace("holdout", "hold-out")
        ax.set_title(f"{lab.capitalize()}: system {meta['example_ss_id'][i]}, {meta['example_origin'][i][:10]}",
                     loc="left", fontsize=7)
        if i >= 2:
            ax.set_xlabel("Hours relative to forecast origin (00 UTC)")
        if i % 2 == 0:
            ax.set_ylabel("Capacity factor")
        PS.panel(ax, f"({'abcd'[i]})")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    PS.save(fig, path)


# ------------------------------------------------------------------ monthly
def fig_monthly(runs, path):
    meta = load_json(bench_dir() / "meta.json")
    base = pd.Timestamp(load_json(P.pre_file(P.GRID))["base"])
    fig, axes = plt.subplots(1, 2, figsize=(PS.DOUBLE, 2.35), sharey=True)
    for si, split in enumerate(SPLITS):
        ax = axes[si]
        for r in runs + ["persistence"]:
            z = _bench(r)
            nd = z["day_n"].shape[1]
            days = base + pd.to_timedelta(meta["test_day_min"] + np.arange(nd), unit="D")
            df = pd.DataFrame({"ae": z["day_ae"][si], "n": z["day_n"][si]}, index=days)
            df["d"] = (df.n > 0).astype(int)
            m = df.resample("MS").sum()
            m = m[m.d >= 7]                                        # bulan dengan < 7 hari uji tidak ditampilkan
            mae = m.ae / m.n
            st = PS.style(r)
            ax.plot(m.index, mae, color=st["color"], marker=st["marker"], linestyle=st["linestyle"], markersize=2.4,
                    lw=1.4 if r == "adaptive_patchtst" else 0.8, label=st["label"])
        ax.set_title(SPLIT_LABEL[split], loc="left")
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(7, 9, 11, 1, 3)))
        PS.panel(ax, "(a)" if si == 0 else "(b)")
    axes[0].set_ylabel("Monthly MAE (capacity factor)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    PS.save(fig, path)


# ------------------------------------------------------------------ per system
def fig_systems(path, others=("gru", "lstm", "timexer", "patchtst")):
    sysdf = pd.read_parquet(P.pre_file(P.SYSTEMS))
    zp = _bench("adaptive_patchtst")
    fig, axes = plt.subplots(1, 2, figsize=(PS.DOUBLE, 2.35), sharey=True)
    out = {}
    for si, (split, grp) in enumerate((("test_seen", "train"), ("test_holdout", "holdout"))):
        ax = axes[si]
        mask = (sysdf["group"] == grp).to_numpy() & (zp["sys_n"] >= 200)
        mp = zp["sys_ae"][mask] / zp["sys_n"][mask]
        for r in others:
            z = _bench(r)
            if z is None:
                continue
            mo = z["sys_ae"][mask] / z["sys_n"][mask]
            rel = 100 * (mp - mo) / mo                                   # < 0: usulan lebih baik
            xs = np.sort(rel)
            ys = np.arange(1, len(xs) + 1) / len(xs)
            st = PS.style(r)
            win = float((rel < 0).mean())
            out.setdefault(r, {})[split] = {"win_rate": win, "median_rel_pct": float(np.median(rel)), "n": int(mask.sum())}
            ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"], lw=1.0,
                    label=f"{st['label']} ({100 * win:.0f}%)")
        ax.axvline(0, color=PS.INK2, lw=0.5)
        ax.set_xlim(-60, 52)
        ax.set_xlabel("Per-system MAE change of the proposed model (%)")
        ax.set_title(SPLIT_LABEL[split], loc="left")
        ax.legend(loc="lower right", fontsize=5.6, handlelength=1.6, borderaxespad=0.3,
                  title="Baseline (systems where\nproposed is better)", title_fontsize=5.6)
        PS.panel(ax, "(a)" if si == 0 else "(b)")
    axes[0].set_ylabel("Cumulative share of systems")
    fig.tight_layout()
    PS.save(fig, path)
    return out


# ------------------------------------------------------------------ DM heatmap
def fig_dm(runs, path):
    sdir = C.OUTPUT_DIR / "comparison" / "significance"
    fig, axes = plt.subplots(1, 2, figsize=(PS.DOUBLE, 3.0))
    for si, split in enumerate(SPLITS):
        f = sdir / f"dm_{split}_MAE.csv"
        if not f.exists():
            continue
        mat = pd.read_csv(f, header=[0, 1], index_col=0)
        dm = mat["DM"].loc[runs, runs].to_numpy(float)
        ax = axes[si]
        lim = np.nanmax(np.abs(dm))
        lim = min(lim, 12)
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#b3282a"])
        im = ax.imshow(np.clip(dm, -lim, lim), cmap=cmap, vmin=-lim, vmax=lim)
        pv = mat["p"].loc[runs, runs].to_numpy(float)
        iu = np.triu_indices(len(runs), 1)                      # Holm atas semua pasangan yang ditampilkan
        ph = np.full_like(pv, np.nan)
        ph[iu] = holm(pv[iu])
        ph.T[iu] = ph[iu]
        for i in range(len(runs)):
            for j in range(len(runs)):
                if i == j:
                    continue
                star = "***" if ph[i, j] < 0.001 else "**" if ph[i, j] < 0.01 else "*" if ph[i, j] < 0.05 else ""
                ax.text(j, i, f"{dm[i, j]:.1f}\n{star}" if star else f"{dm[i, j]:.1f}", ha="center", va="center",
                        fontsize=4.8, linespacing=0.9, color="white" if abs(dm[i, j]) > 0.6 * lim else PS.INK)
        labs = [PS.label(r).replace(" (BN re-est.)", "\n(BN re-est.)") for r in runs]
        ax.set_xticks(range(len(runs))); ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=5.6)
        ax.set_yticks(range(len(runs))); ax.set_yticklabels(labs if si == 0 else [], fontsize=5.6)
        ax.grid(False)
        ax.set_title(SPLIT_LABEL[split], loc="left")
        PS.panel(ax, "(a)" if si == 0 else "(b)")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("DM statistic, row vs. column (< 0: row more accurate)"); cb.outline.set_visible(False)
    PS.save(fig, path)


# ------------------------------------------------------------------ params vs accuracy
def fig_params(table: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(PS.SINGLE, 2.4))
    for _, r in table.iterrows():
        st = PS.style(r.run)
        ax.scatter(r.params, r.MAE_seen, color=st["color"], marker=st["marker"] or "o", s=26, zorder=3,
                   edgecolors="white", linewidths=0.4)
        off = {"gru": (2, 6), "lstm": (4, -9), "adaptive_patchtst": (-8, 6), "timexer": (-10, -10),
               "wavelet": (-30, 6), "timemosaic_bnrecal": (-70, -3)}.get(r.run, (4, 2))
        ax.annotate(st["label"], (r.params, r.MAE_seen), xytext=off, textcoords="offset points", fontsize=5.8,
                    color=PS.INK)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters"); ax.set_ylabel("MAE, seen systems (cf)")
    PS.save(fig, path)


# ------------------------------------------------------------------ ablation
def fig_ablation(path):
    rows = []
    for run, lab in ABLATIONS + [("abl_pr4_uniform", "Uniform, $P_r$=4"), ("abl_pr4_adaptive", "Adaptive, $P_r$=4")]:
        f = P.forecast_dir(run) / "metrics_summary.json"
        if not f.exists():
            continue
        m = load_json(f)["metrics_daytime"]
        rows.append({"run": run, "label": lab, **{f"MAE_{s}": m[s]["MAE_cf"] for s in SPLITS},
                     **{f"Winkler_{s}": m[s]["Winkler_cf"] for s in SPLITS}, **{f"PICP_{s}": m[s]["PICP"] for s in SPLITS}})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    fig, ax = plt.subplots(figsize=(PS.SINGLE, 2.5))
    sub = df[df.run.isin([r for r, _ in ABLATIONS])]
    y = np.arange(len(sub))
    full = sub[sub.run == "adaptive_patchtst"].iloc[0]
    for k, (split, fill) in enumerate((("test_seen", True), ("test_holdout", False))):
        vals = sub[f"MAE_{split}"].to_numpy()
        col = PS.C["proposed"]
        ax.barh(y + (0.2 if k == 0 else -0.2), vals, height=0.38, color=col if fill else "white", edgecolor=col, lw=0.8,
                label=SPLIT_LABEL[split])
        for yi, v in zip(y, vals):
            d = 100 * (v - full[f"MAE_{split}"]) / full[f"MAE_{split}"]
            if abs(d) > 0.05:
                ax.text(v + 0.0006, yi + (0.2 if k == 0 else -0.2), f"{d:+.1f}%", va="center", fontsize=5.6, color=PS.INK2)
    ax.set_yticks(y); ax.set_yticklabels(sub.label, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("MAE (capacity factor)")
    lo = sub[[f"MAE_{s}" for s in SPLITS]].to_numpy().min()
    hi = sub[[f"MAE_{s}" for s in SPLITS]].to_numpy().max()
    ax.set_xlim(0.9 * lo, hi * 1.08)
    ax.legend(loc="upper right", fontsize=6)
    PS.save(fig, path)
    return df


# ------------------------------------------------------------------ boundary analysis
def _clipped_cuberoot(gbar: np.ndarray, L: int, a: float) -> np.ndarray:
    """Optimum r* = clip(lambda g^(1/3), r_min, r_max) dinormalisasi ke densitas per jam (jumlah 1)."""
    g3 = np.cbrt(np.maximum(gbar, 0.0))
    g3 = np.concatenate([g3, g3[-1:]])                      # 167 selisih -> 168 langkah
    lo, hi = a / (a + 1) / L, (a + 1) / a / L
    lam_lo, lam_hi = 0.0, 1e6
    for _ in range(200):                                     # bisection pada lambda agar sum = 1
        lam = 0.5 * (lam_lo + lam_hi)
        tot = np.clip(lam * g3, lo, hi).sum()
        lam_lo, lam_hi = (lam, lam_hi) if tot < 1 else (lam_lo, lam)
    return np.clip(lam * g3, lo, hi)


def fig_boundaries(path):
    rough_p = C.OUTPUT_DIR / "eda" / "roughness.json"
    rough = load_json(rough_p) if rough_p.exists() else None
    fig, axes = plt.subplots(1, 3, figsize=(PS.DOUBLE, 2.35), gridspec_kw={"width_ratios": [1.55, 1, 1]})
    ax = axes[0]
    L = 168
    a = float(C.MODEL["density_floor"])
    out = {}
    if rough is not None:
        opt = _clipped_cuberoot(np.asarray(rough["gbar"]), L, a)
        ax.plot(np.arange(1, L + 1), opt * L, color=PS.INK2, lw=0.8, ls=":",
                label=rf"Clipped cube-root optimum ($a={a:g}$)")
        out["clipped_optimum"] = {"max_over_uniform": float(opt.max() * L), "min_over_uniform": float(opt.min() * L)}
    for run, lab, col in (("adaptive_patchtst", r"Learned, $P_r=12$ (lossless)", PS.C["proposed"]),
                          ("abl_pr4_adaptive", r"Learned, $P_r=4$ (compressive)", PS.C["gru"])):
        f = P.forecast_dir(run) / "interpretability.json"
        if not f.exists():
            continue
        it = load_json(f)
        d = np.asarray(it["mean_resolution_density_by_lookback_step"])
        ax.plot(np.arange(1, L + 1), d * L, color=col, lw=1.1, label=lab)
        out[run] = {"density_max_over_uniform": float(d.max() * L), "density_min_over_uniform": float(d.min() * L),
                    "kl_to_uniform": float(np.sum(d * np.log(np.maximum(d * L, 1e-12))))}
        h = it["patch_length_hist"]
        b = np.asarray(h["bins"]); c = np.asarray(h["counts"])
        mid = 0.5 * (b[1:] + b[:-1])
        mean = float((mid * c).sum() / c.sum())
        std = float(np.sqrt(((mid - mean) ** 2 * c).sum() / c.sum()))
        out[run].update({"patch_len_mean": mean, "patch_len_std_hist": std,
                         "share_outside_11.5_12.5": float(c[(mid < 11.5) | (mid > 12.5)].sum() / c.sum())})
        off = -0.09 if run == "adaptive_patchtst" else 0.09
        axes[1].bar(mid + off, c / c.sum(), width=0.17, color=col, label=lab.split(",")[1].split("(")[0].strip())
    ax.axhline(1.0, color=PS.INK, lw=0.5, ls="--")
    for k in range(1, 7):                                    # tengah malam UTC
        ax.axvline(24 * k, color=PS.GRID if hasattr(PS, "GRID") else "#dddddd", lw=0.4, zorder=0)
    ax.set_xlabel("Look-back step (h); origin at 168 = 00 UTC")
    ax.set_ylabel("Resolution density / uniform")
    ax.set_xlim(1, L)
    ax.set_ylim(0, 2.25)
    ax.legend(loc="upper left", fontsize=5.6, ncol=1)
    PS.panel(ax, "(a)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Patch length (h)"); axes[1].set_ylabel("Share of patches (log)")
    axes[1].set_xlim(10.5, 15.5)
    axes[1].yaxis.set_minor_locator(plt.NullLocator())
    axes[1].legend(loc="upper right", fontsize=5.6)
    PS.panel(axes[1], "(b)")
    ax = axes[2]
    if rough is not None:
        hst = np.asarray(rough["rho_hist"]); edges = np.linspace(0, 1, len(hst) + 1)
        ax.bar(0.5 * (edges[1:] + edges[:-1]), hst / hst.sum(), width=edges[1] - edges[0], color=PS.PALETTE[6],
               edgecolor="white", lw=0.3)
        ax.axvline(rough["rho_median"], color=PS.INK, lw=0.7, ls="--")
        ax.text(rough["rho_median"] + 0.03, ax.get_ylim()[1] * 0.88, f"median {rough['rho_median']:.2f}", fontsize=6)
        ax.set_xlim(0, 0.6)
        ax.set_xlabel(r"Gain ratio $\varrho$ per window")
        ax.set_ylabel("Share of windows")
    PS.panel(ax, "(c)")
    fig.tight_layout(w_pad=1.0)
    PS.save(fig, path)
    return out


# ------------------------------------------------------------------ training curves
def fig_training(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(PS.DOUBLE, 2.3), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for r in runs:
        f = P.train_dir(r) / "history.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        st = PS.style(r)
        # riwayat timemosaic_bnrecal = training TimeMosaic resmi (re-estimasi BN dilakukan setelah training)
        lab = "TimeMosaic" if r == "timemosaic_bnrecal" else st["label"]
        ax.plot(h.epoch, h.val_mae_day_cf, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                markersize=2.2, lw=0.9 if r != "adaptive_patchtst" else 1.4, label=lab)
        b = h.loc[h.val_loss.idxmin()]
        ax.scatter([b.epoch], [b.val_mae_day_cf], s=26, facecolors="none", edgecolors=st["color"], lw=0.8, zorder=4)
        top = 0.1
        if (h.val_mae_day_cf > top).any():                    # titik di luar skala: diberi anotasi
            e0 = h.loc[h.val_mae_day_cf > top].iloc[0]
            ax.text(e0.epoch + 1.3, top - 0.0026, f"epoch {int(e0.epoch)}: {e0.val_mae_day_cf:.3f} (off scale)",
                    fontsize=5.4, color=st["color"])
    ax.set_ylim(0.05, 0.1)
    ax.set_xlabel("Epoch (250k windows each)"); ax.set_ylabel("Validation MAE, daytime (cf)")
    ax.legend(fontsize=5.4, ncol=3, loc="center right", bbox_to_anchor=(1.0, 0.36))
    PS.panel(ax, "(a)")
    ax = axes[1]
    for run, lab, col in (("adaptive_patchtst", r"$P_r=12$ (lossless)", PS.C["proposed"]),
                          ("abl_pr4_adaptive", r"$P_r=4$ (compressive)", PS.C["gru"])):
        f = P.train_dir(run) / "history.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        ax.plot(h.epoch, 60 * h.patch_length_std, color=col, marker="o", markersize=2.4, lw=1.1, label=lab)
        b = h.loc[h.val_loss.idxmin()]
        ax.scatter([b.epoch], [60 * b.patch_length_std], s=26, facecolors="none", edgecolors=col, lw=0.8, zorder=4)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Std. of patch length (min)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=5.8, loc="lower right")
    PS.panel(ax, "(b)")
    fig.tight_layout(w_pad=1.2)
    PS.save(fig, path)


def _main_table(runs):
    rows = []
    for r in runs + ["timemosaic"]:
        f = P.forecast_dir(r) / "metrics_summary.json"
        card_p = P.model_dir(r) / "model_card.json"
        if not f.exists():
            continue
        m = load_json(f)["metrics_daytime"]
        card = load_json(card_p) if card_p.exists() else {}
        params = card.get("parameters", {}).get("total")
        if params is None:
            params = load_json(P.train_dir(r) / "summary.json")["parameters"]["total"]
        rows.append({"run": r, "params": params, "MAE_seen": m["test_seen"]["MAE_cf"],
                     **{f"{k}_{s}": m[s][k] for s in SPLITS for k in ("MAE_cf", "RMSE_cf", "MAE_kW", "MBE_cf",
                                                                          "skill_MAE_vs_persistence", "PICP", "MPIW_cf",
                                                                          "Winkler_cf", "MAE_persistence_cf")}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ LaTeX tables (paper)
def _fmt(v, nd=4):
    return f"{v:.{nd}f}".replace("-", "$-$")


def latex_main_table(tab: pd.DataFrame, path) -> None:
    """Tabel hasil utama (dua split) dengan nilai terbaik dicetak tebal."""
    order = MAIN + ["timemosaic"]
    tab = tab.set_index("run").loc[[r for r in order if r in set(tab.run)]]
    label = {r: PS.label(r) for r in order}
    label["timemosaic"] = "TimeMosaic (official)"
    label["timemosaic_bnrecal"] = "TimeMosaic-BN"
    cols = [("MAE_cf", 4, min), ("RMSE_cf",4, min), ("MAE_kW",3, min), ("skill_MAE_vs_persistence", 3, max),
            ("PICP", 3, None), ("MPIW_cf", 3, min), ("Winkler_cf", 3, min)]
    lines = []
    for s in SPLITS:
        best = {}
        for c, nd, f in cols:
            if f is not None:
                best[c] = f(tab[f"{c}_{s}"])
        lines.append(f"\\midrule\n\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{SPLIT_LABEL[s]}}}}}\\\\")
        for r, row in tab.iterrows():
            cells = []
            for c, nd, f in cols:
                v = row[f"{c}_{s}"]
                txt = _fmt(v, nd)
                if f is not None and abs(v - best[c]) < 10 ** (-nd) / 2:
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
            lines.append(f"{label[r]} & " + " & ".join(cells) + " \\\\")
        pm = tab[f"MAE_persistence_cf_{s}"].iloc[0]
        lines.append(f"Persistence (24 h) & {_fmt(pm)} & -- & -- & 0.000 & -- & -- & -- \\\\")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _star(dm: pd.DataFrame | None, run: str, split: str, loss: str) -> str:
    """Bintang signifikansi DM (Holm) terhadap model usulan."""
    if dm is None or run == "adaptive_patchtst":
        return ""
    q = dm[(dm.versus == run) & (dm.split == split) & (dm.loss == loss)]
    if not len(q):
        return ""
    p = float(q.p_holm.iloc[0])
    return "$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""


def latex_ablation_table(abl: pd.DataFrame, dm: pd.DataFrame | None, path) -> None:
    labels = {"adaptive_patchtst": "Full model ($P_r=12$, adaptive)", "abl_uniform": "Uniform patches ($P_r=12$)",
              "abl_no_future": "No future-known covariates", "abl_no_past": "No past covariates",
              "abl_no_id": "No series identity", "abl_target_only": "No weather covariates",
              "abl_pr4_adaptive": "Adaptive, $P_r=4$ (compressive)", "abl_pr4_uniform": "Uniform, $P_r=4$ (compressive)"}
    full = abl.set_index("run").loc["adaptive_patchtst"]
    lines = []
    for _, row in abl.iterrows():
        cells = [labels.get(row.run, row.run)]
        for s in SPLITS:
            v = row[f"MAE_{s}"]
            d = 100 * (v - full[f"MAE_{s}"]) / full[f"MAE_{s}"]
            dtxt = "--" if row.run == "adaptive_patchtst" else f"{d:+.1f}\\%".replace("-", "$-$")
            star = _star(dm, row.run, s, "MAE")
            wstar = _star(dm, row.run, s, "Winkler")
            cells += [_fmt(v), dtxt + star, _fmt(row[f"Winkler_{s}"], 3) + wstar]
        lines.append(" & ".join(cells) + " \\\\")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> None:
    out = fig_dir()
    setup_logging(out / "logs", "paper_figures")
    runs = _avail(MAIN)
    tables = {}
    log.info("Run dengan benchmark: %s", runs)
    main_tab = _main_table(MAIN)
    main_tab.to_csv(out / "main_table.csv", index=False)
    tables["main"] = main_tab.to_dict(orient="records")
    fig_params(main_tab[main_tab.run.isin(MAIN)], out / "fig_params")
    fig_training(MAIN, out / "fig_training")
    abl = fig_ablation(out / "fig_ablation")
    tables["ablation"] = abl.to_dict(orient="records") if len(abl) else []
    tables["boundaries"] = fig_boundaries(out / "fig_boundaries")
    if runs and (bench_dir() / "persistence.npz").exists():
        fig_horizon(runs, out / "fig_horizon")
        tables["sky"] = fig_sky(runs, out / "fig_sky")
        tables["intervals_bench"] = fig_intervals(runs, out / "fig_intervals").to_dict(orient="records")
        fig_examples(out / "fig_examples")
        fig_monthly(runs, out / "fig_monthly")
        tables["systems"] = fig_systems(out / "fig_systems")
        fig_dm(runs, out / "fig_dm")
    tex = out.parent / "tables"
    tex.mkdir(parents=True, exist_ok=True)
    latex_main_table(main_tab, tex / "main_results_rows.tex")
    dmf = C.OUTPUT_DIR / "comparison" / "significance" / "dm_vs_proposed.csv"
    if len(abl):
        latex_ablation_table(abl, pd.read_csv(dmf) if dmf.exists() else None, tex / "ablation_rows.tex")
    save_json(tables, out / "paper_tables.json")
    log.info("Selesai: %s", out)
