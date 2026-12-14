"""Exploratory data analysis (EDA) untuk paper: dataset, struktur diurnal/musiman, hubungan dengan NWP, dan
analisis kekasaran (roughness) look-back yang menghubungkan data dengan teori adaptive patching.

    python main.py eda

Output (outputs/eda/): fig_*.png/.pdf dan eda_summary.json. Hanya membaca array hasil preprocessing (CPU).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import load_json, save_json
from pipelines.visualization import paper_style as PS

SPLIT_SPANS = [("train", "2021-05-01", "2023-12-31"), ("val/calib", "2024-01-01", "2024-06-30"),
               ("test", "2024-07-01", "2025-04-30")]


def eda_dir():
    return C.OUTPUT_DIR / "eda"


def _hourly_mean_cf(chunk: int = 1500):
    """Rata-rata capacity factor semua sistem per jam (NaN diabaikan) -> [K] dan jumlah sistem teramati."""
    tgt = np.load(P.pre_file(P.TARGET_RAW), mmap_mode="r")
    S, K = tgt.shape
    s = np.zeros(K)
    n = np.zeros(K)
    for i in range(0, S, chunk):
        a = np.asarray(tgt[i:i + chunk], dtype=np.float32)
        ok = np.isfinite(a)
        s += np.where(ok, a, 0).sum(0)
        n += ok.sum(0)
        log.info("  rata-rata per jam: sistem %d/%d", min(i + chunk, S), S)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), n


def fig_dataset(systems: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 3, figsize=(PS.DOUBLE, 2.45), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    ax = axes[0]
    for grp, col, lab in (("train", PS.C["proposed"], "Train"), ("holdout", PS.C["gru"], "Hold-out")):
        d = systems[systems["group"] == grp]
        ax.scatter(d["lon"], d["lat"], s=1.2, color=col, alpha=0.55, linewidths=0, label=f"{lab} ({len(d):,})",
                   rasterized=True)
    ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    ax.set_aspect(1.6)
    ax.legend(loc="upper left", markerscale=6, handletextpad=0.2, borderaxespad=0.1)
    PS.panel(ax, "(a)")
    ax = axes[1]
    ax.hist(systems["kWp"], bins=np.arange(0.5, 5.25, 0.125), color=PS.C["proposed"], edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Installed capacity (kWp)"); ax.set_ylabel("Systems")
    ax.set_xlim(0.5, 5)
    PS.panel(ax, "(b)")
    ax = axes[2]
    ori = systems["orientation"].to_numpy()
    tilt = systems["tilt"].to_numpy()
    h = ax.hexbin(ori, tilt, gridsize=(36, 18), extent=(0, 360, 0, 90), mincnt=1, cmap=PS.SEQ, bins="log",
                  linewidths=0.1)
    ax.set_xlabel("Orientation (° from north)"); ax.set_ylabel("Tilt (°)")
    ax.set_xticks([0, 90, 180, 270, 360])
    cb = fig.colorbar(h, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Systems (log)"); cb.outline.set_visible(False)
    PS.panel(ax, "(c)")
    fig.tight_layout(w_pad=1.2)
    PS.save(fig, path)


def fig_temporal(hourly: np.ndarray, n_obs: np.ndarray, base: pd.Timestamp, path):
    K = len(hourly)
    t = base + pd.to_timedelta(np.arange(K) + 1, unit="h")            # hour-ending
    s = pd.Series(hourly, index=t - pd.Timedelta(minutes=30))        # hour-ending -> calendar day of the hour
    daily = s.resample("D").mean()
    fig = plt.figure(figsize=(PS.DOUBLE, 2.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    shade = {"train": "#f2f2f2", "val/calib": "#e3eefb", "test": "#fde8dc"}
    for lab, a, b in SPLIT_SPANS:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color=shade[lab], lw=0, zorder=0)
        ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, 0.262, lab, ha="center", va="bottom",
                fontsize=7, color=PS.INK2)
    ax.plot(daily.index, daily.values, color=PS.C["proposed"], lw=0.7)
    ax.set_ylabel("Daily mean capacity factor"); ax.set_ylim(0, 0.285)
    ax.set_xlim(daily.index[0], daily.index[-1])
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    PS.panel(ax, "(a)")
    ax = fig.add_subplot(gs[1])
    df = pd.DataFrame({"cf": hourly, "hour": (t - pd.Timedelta(minutes=30)).hour, "month": (t - pd.Timedelta(minutes=30)).month})
    piv = df.pivot_table(index="hour", columns="month", values="cf", aggfunc="mean")
    im = ax.imshow(piv.values, aspect="auto", origin="lower", cmap=PS.SEQ, extent=(0.5, 12.5, -0.5, 23.5))
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_yticks([0, 6, 12, 18, 23]); ax.set_ylabel("Hour of day (UTC)"); ax.set_xlabel("Month")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    cb.set_label("Mean capacity factor"); cb.outline.set_visible(False)
    PS.panel(ax, "(b)")
    PS.save(fig, path)
    return {"daily_mean_cf_max": float(daily.max()), "daily_mean_cf_min": float(daily.min()),
            "peak_hour_utc_june": int(piv[6].idxmax()), "peak_cf_june": float(piv[6].max()),
            "peak_cf_december": float(piv[12].max())}


def _sample_pairs(systems, n_sys: int, rng):
    """Pasangan (cf, GHI ECMWF, GHI GFS) per jam siang untuk sampel sistem pada periode train."""
    tgt = np.load(P.pre_file(P.TARGET_RAW), mmap_mode="r")
    past = np.load(P.pre_file(P.PAST), mmap_mode="r")
    fut = np.load(P.pre_file(P.FUTURE), mmap_mode="r")
    day = np.load(P.pre_file(P.DAYLIGHT), mmap_mode="r")
    grid = load_json(P.pre_file(P.GRID))
    h0 = int(grid["origin_hour"])
    idx = rng.choice(len(systems), n_sys, replace=False)
    cf_l, e_l, g_l = [], [], []
    n_days = fut.shape[1]
    for s in idx:
        p, c = int(systems["point_idx"].iloc[s]), int(systems["cell_idx"].iloc[s])
        y = np.asarray(tgt[s], dtype=np.float32)
        ghi = np.asarray(past[p, :, 0], dtype=np.float32)
        g = np.asarray(fut[c, :, :, 0], dtype=np.float32).reshape(-1)          # hari d, jam 1..24 setelah origin
        gg = np.full_like(y, np.nan)
        start = h0                                                            # indeks t0 + 1 = 24 d + h0
        gg[start:start + n_days * 24] = g[: len(gg) - start]
        m = (np.asarray(day[p]) > 0) & np.isfinite(y) & np.isfinite(ghi) & np.isfinite(gg)
        cf_l.append(y[m]); e_l.append(ghi[m]); g_l.append(gg[m])
    return np.concatenate(cf_l), np.concatenate(e_l), np.concatenate(g_l)


def fig_nwp(cf, ghi_e, ghi_g, path):
    fig, axes = plt.subplots(1, 2, figsize=(PS.DOUBLE * 0.82, 2.45), gridspec_kw={"wspace": 0.45})
    ax = axes[0]
    bins = np.arange(0, 1001, 50)
    out = {}
    for x, run, lab in ((ghi_e, "adaptive_patchtst", "ECMWF IFS (past)"),
                        (ghi_g, "gru", "GFS (day-ahead forecast)")):
        k = np.digitize(x, bins) - 1
        ok = (k >= 0) & (k < len(bins) - 1)
        c = 0.5 * (bins[1:] + bins[:-1])
        med = np.array([np.median(cf[ok & (k == i)]) if (ok & (k == i)).sum() > 200 else np.nan for i in range(len(c))])
        q1 = np.array([np.quantile(cf[ok & (k == i)], 0.1) if (ok & (k == i)).sum() > 200 else np.nan for i in range(len(c))])
        q9 = np.array([np.quantile(cf[ok & (k == i)], 0.9) if (ok & (k == i)).sum() > 200 else np.nan for i in range(len(c))])
        r = float(np.corrcoef(x, cf)[0, 1])
        st = PS.style(run)
        ax.fill_between(c, q1, q9, color=st["color"], alpha=0.15, lw=0)
        ax.plot(c, med, color=st["color"], marker=st["marker"], markersize=2.5, label=f"{lab}, r = {r:.3f}")
        out[run] = r
    ax.set_xlabel("Global horizontal irradiance (W m$^{-2}$)"); ax.set_ylabel("Capacity factor")
    ax.set_xlim(0, 1000); ax.set_ylim(0, 0.95)
    ax.legend(loc="upper left", handlelength=1.6, title="GHI source", title_fontsize=6.6)
    PS.panel(ax, "(a)")
    ax = axes[1]
    h = ax.hexbin(ghi_e, ghi_g, gridsize=40, extent=(0, 1000, 0, 1000), mincnt=1, bins="log", cmap=PS.SEQ,
                  linewidths=0.1, rasterized=True)
    ax.plot([0, 1000], [0, 1000], color=PS.INK2, lw=0.6, ls="--")
    rr = float(np.corrcoef(ghi_e, ghi_g)[0, 1])
    ax.text(0.04, 0.95, f"r = {rr:.3f}", transform=ax.transAxes, va="top", fontsize=7, color=PS.INK)
    ax.set_xlabel("ECMWF IFS GHI (W m$^{-2}$)"); ax.set_ylabel("GFS GHI forecast (W m$^{-2}$)")
    ax.set_aspect("equal")
    cb = fig.colorbar(h, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Hours (log)"); cb.outline.set_visible(False)
    PS.panel(ax, "(b)")
    PS.save(fig, path)
    return {"corr_cf_ecmwf_ghi": out["adaptive_patchtst"], "corr_cf_gfs_ghi": out["gru"], "corr_ecmwf_gfs_ghi": rr,
            "n_pairs": int(len(cf))}


def roughness_stats(n_windows: int, rng) -> dict:
    """Kekasaran lokal g_t = (x_{t+1} - x_t)^2 pada look-back window train (cf terisi).

    rho_w = (mean g^{1/3})^3 / mean g per window (Proposisi optimal density, versi diskret): batas bawah rasio
    galat representasi adaptif/seragam pada tokenisasi kompresif. Juga profil rata-rata g per posisi look-back.
    """
    tgt = np.load(P.pre_file(P.TARGET_FILLED), mmap_mode="r")
    grid = load_json(P.pre_file(P.GRID))
    L, h0 = int(grid["lookback"]), int(grid["origin_hour"])
    w = np.load(P.pre_file(P.WINDOWS.format(split="train")))
    w = w[np.sort(rng.choice(len(w), n_windows, replace=False))]
    order = np.argsort(w[:, 0], kind="stable")
    X = np.empty((len(w), L), dtype=np.float32)
    for s in np.unique(w[order, 0]):
        sel = order[w[order, 0] == s]
        row = np.asarray(tgt[s], dtype=np.float32)
        t0 = 24 * w[sel, 1] + h0 - 1
        X[sel] = row[t0[:, None] + np.arange(-L + 1, 1)[None, :]]
    X = np.nan_to_num(X)
    g = np.diff(X, axis=1) ** 2                                              # [n, L-1]
    mg = g.mean(1)
    ok = mg > 0
    rho = (np.cbrt(g[ok]).mean(1) ** 3) / mg[ok]
    gbar = g.mean(0)
    rho_static = float((np.cbrt(gbar).mean() ** 3) / gbar.mean())
    dens_opt = np.cbrt(gbar) / np.cbrt(gbar).sum()
    return {"n_windows": int(len(w)), "rho_median": float(np.median(rho)), "rho_mean": float(rho.mean()),
            "rho_q10": float(np.quantile(rho, 0.1)), "rho_q90": float(np.quantile(rho, 0.9)),
            "rho_static_profile": rho_static, "gbar": gbar.tolist(), "density_opt": dens_opt.tolist(),
            "rho_hist": np.histogram(rho, bins=np.linspace(0, 1, 41))[0].tolist()}


def run() -> None:
    out = eda_dir()
    setup_logging(out / "logs", "eda")
    rng = np.random.default_rng(C.TRAIN["seed"] + 11)
    systems = pd.read_parquet(P.pre_file(P.SYSTEMS))
    grid = load_json(P.pre_file(P.GRID))
    summary = {"n_systems": int(len(systems)), "n_train_systems": int((systems.group == "train").sum()),
               "n_holdout_systems": int((systems.group == "holdout").sum()),
               "kwp_median": float(systems.kWp.median()), "kwp_q05": float(systems.kWp.quantile(0.05)),
               "kwp_q95": float(systems.kWp.quantile(0.95)), "tilt_median": float(systems.tilt.median()),
               "orientation_median": float(systems.orientation.median()),
               "lat_range": [float(systems.lat.min()), float(systems.lat.max())],
               "lon_range": [float(systems.lon.min()), float(systems.lon.max())],
               "past_dist_km_median": float(systems.past_dist_km.median()),
               "future_dist_km_median": float(systems.future_dist_km.median()),
               "n_past_points": int(systems.point_idx.nunique()), "n_future_cells": int(systems.cell_idx.nunique())}
    log.info("Gambar dataset")
    fig_dataset(systems, out / "fig_eda_dataset")
    log.info("Rata-rata per jam semua sistem (membaca target, beberapa menit)")
    hourly, n_obs = _hourly_mean_cf()
    np.save(out / "hourly_mean_cf.npy", hourly)
    summary.update(fig_temporal(hourly, n_obs, pd.Timestamp(grid["base"]), out / "fig_eda_temporal"))
    log.info("Hubungan cf dengan GHI ECMWF dan GFS")
    cf, ge, gg = _sample_pairs(systems, 400, rng)
    summary.update(fig_nwp(cf, ge, gg, out / "fig_eda_nwp"))
    log.info("Statistik kekasaran look-back")
    rough = roughness_stats(100_000, rng)
    save_json(rough, out / "roughness.json")
    summary["roughness"] = {k: v for k, v in rough.items() if not isinstance(v, list)}
    save_json(summary, out / "eda_summary.json")
    log.info("Selesai: %s", out)
