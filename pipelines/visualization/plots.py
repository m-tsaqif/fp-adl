"""Fungsi-fungsi grafik. Setiap fungsi menerima data yang sudah dimuat dan menyimpan satu file PNG."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pipelines.visualization import style as S
from pipelines.visualization.style import AQUA, BAND, BLUE, INK, INK2, ORANGE

S.apply()


def title(ax, main: str, sub: str | None = None) -> None:
    ax.set_title(main, loc="left", pad=18 if sub else 6)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


# ------------------------------------------------------------------ data & preprocessing
def plot_data_overview(path, systems: pd.DataFrame, availability: pd.DataFrame | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    for grp, col, lab in [("train", BLUE, "Sistem train"), ("holdout", ORANGE, "Holdout spasial (cold-start)")]:
        d = systems[systems["group"] == grp]
        ax.scatter(d["lon"], d["lat"], s=4, color=col, alpha=0.6, linewidths=0, label=f"{lab} ({len(d):,})")
    ax.set_xlabel("Bujur"); ax.set_ylabel("Lintang")
    ax.set_aspect(1.6)
    ax.legend(loc="upper left", markerscale=3)
    title(ax, "Lokasi sistem PV", "Blok 0,5° utuh dimasukkan ke holdout")
    ax = axes[1]
    if availability is not None and len(availability):
        x = pd.to_datetime(availability["month"])
        ax.plot(x, availability["target_available_fraction"] * 100, color=BLUE)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Jam target terisi (%)")
    title(ax, "Ketersediaan data target per bulan", "Setelah QC (outage, bad_data, nilai tidak wajar)")
    S.save(fig, path)


def plot_preprocessing_checks(path, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    al = summary.get("alignment", {}).get("median_corr_by_lag_hours", {})
    ax = axes[0]
    if al:
        lags = sorted(int(k) for k in al)
        vals = [al[str(k)] for k in lags]
        ax.bar(lags, vals, color=BLUE, width=0.6)
        best = lags[int(np.argmax(vals))]
        ax.annotate(f"maks pada lag {best} jam\nr = {max(vals):.3f}", (best, max(vals)), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_xticks(lags); ax.set_xlabel("Lag radiasi ECMWF terhadap target (jam)")
        ax.set_ylabel("Median korelasi"); ax.set_ylim(0, 1.05)
    title(ax, "Keselarasan waktu target", "Korelasi cf vs GHI ECMWF (jam siang)")
    ax = axes[1]
    g = summary.get("gfs_deaveraging", {})
    if g:
        labels = ["Rata-rata 6 jam\n(mentah)", "Per jam\n(de-averaged)"]
        vals = [g["corr_raw_6h_average"], g["corr_deaveraged_hourly"]]
        ax.bar(labels, vals, color=BLUE, width=0.5)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
        ax.set_ylim(0, 1.05); ax.set_ylabel("Korelasi dengan GHI ECMWF")
    title(ax, "Radiasi GFS sebelum vs sesudah de-averaging", "Satu bulan arsip, lead 1-48 jam")
    S.save(fig, path)


# ------------------------------------------------------------------ training
LOSS_LABEL = {"pinball": ("Pinball loss (terstandar)", "Rata-rata pinball q2,5 / q50 / q97,5"),
              "mse": ("MSE (terstandar)", "Loss resmi paper: MSE pada target terstandar"),
              "mae": ("MAE (terstandar)", "Loss resmi paper: MAE pada target terstandar")}


def plot_training_curves(path, hist: pd.DataFrame, loss: str = "pinball", model_label: str | None = None) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    ylab, sub = LOSS_LABEL.get(loss, LOSS_LABEL["pinball"])
    if loss == "pinball" and model_label is None:
        ylab = "Pinball loss (cf)"
    e = hist["epoch"]
    best = hist.loc[hist["val_loss"].idxmin()]
    ax = axes[0, 0]
    ax.plot(e, hist["train_forecast_loss"], color=BLUE, label="Train")
    ax.plot(e, hist["val_loss"], color=ORANGE, label="Validasi")
    ax.scatter([best["epoch"]], [best["val_loss"]], s=40, color=ORANGE, zorder=3, edgecolors="white", linewidths=1.5)
    ax.annotate(f"terbaik: epoch {int(best['epoch'])}", (best["epoch"], best["val_loss"]), xytext=(6, 8),
                textcoords="offset points", fontsize=8, color=INK)
    ax.set_ylabel(ylab); ax.legend()
    title(ax, "Loss forecast" + (f" - {model_label}" if model_label else ""), sub)
    ax = axes[0, 1]
    ax.plot(e, hist["val_mae_day_cf"] * 100, color=BLUE)
    ax.set_ylabel("MAE (% kapasitas)")
    title(ax, "MAE validasi", "Median forecast, jam siang yang teramati")
    ax = axes[1, 0]
    ax.plot(e, hist["lr"] * 1e3, color=BLUE)
    ax.set_ylabel("Learning rate (x 10^-3)"); ax.set_xlabel("Epoch")
    title(ax, "Jadwal learning rate", "Warmup linear + cosine" if model_label is None else "Jadwal lr paper (akhir epoch)")
    ax = axes[1, 1]
    if "patch_length_std" in hist:
        ax.plot(e, hist["patch_length_std"], color=BLUE)
        ax.set_ylabel("Std panjang patch (jam)"); ax.set_xlabel("Epoch")
        title(ax, "Adaptasi batas patch", "0 = partisi seragam PatchTST")
    else:
        ax.plot(e, hist["seconds"] / 60, color=BLUE)
        ax.set_ylabel("Menit per epoch"); ax.set_xlabel("Epoch")
        title(ax, "Waktu per epoch", "Training + validasi")
    fig.tight_layout()
    S.save(fig, path)


# ------------------------------------------------------------------ forecast examples
def _forecast_panel(ax, x, y, valid, med, lo, hi, kwp, L, T, show_hist=48):
    th = np.arange(-show_hist + 1, 1)
    tf = np.arange(1, T + 1)
    ax.plot(th, x[L - show_hist:] * kwp, color=INK2, lw=1.2, label="Aktual (look-back)")
    ax.fill_between(tf, lo * kwp, hi * kwp, color=BAND, lw=0, label="Interval 95%")
    ya = np.where(valid, y, np.nan) * kwp
    ax.plot(tf, ya, color=INK, lw=1.6, label="Aktual")
    ax.plot(tf, med * kwp, color=BLUE, lw=1.8, label="Forecast (median)")
    ax.axvline(0.5, color=S.AXIS, lw=0.8)
    ax.set_xlim(-show_hist + 1, T)
    ax.set_ylim(bottom=0)


def plot_forecast_examples(path, ex: dict, split_label: str) -> None:
    labels = ex["labels"]
    n = len(labels)
    L, T = int(ex["lookback"]), int(ex["horizon"])
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 2.9 * rows), squeeze=False)
    names = {"clear": "cerah", "mixed": "campuran", "cloudy": "berawan"}
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        if i >= n:
            ax.axis("off")
            continue
        _forecast_panel(ax, ex["x"][i], ex["y"][i], ex["valid"][i], ex["med"][i], ex["lo"][i], ex["hi"][i],
                        float(ex["kwp"][i]), L, T)
        title(ax, f"Hari {names.get(str(labels[i]), labels[i])} - sistem {ex['ss_id'][i]}",
              f"origin {ex['origin'][i]} UTC, {float(ex['kwp'][i]):.2f} kWp")
        ax.set_ylabel("Daya (kW)")
        if i // cols == rows - 1:
            ax.set_xlabel("Jam relatif terhadap origin")
    fig.suptitle(f"Contoh forecast 24 jam dengan interval 95% - {split_label}", x=0.01, y=0.998, ha="left",
                 fontsize=11.5, fontweight="bold", color=INK)
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    fig.legend(handles, labs, loc="upper left", bbox_to_anchor=(0.01, 0.962), ncols=4)
    S.save(fig, path)


def plot_single_forecast(path, r: dict, data, origin, ss_id: int, group: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    kwp = float(r["kwp"][0])
    _forecast_panel(ax, r["x"][0], r["y"][0], r["valid"][0], r["med"][0], r["lo"][0], r["hi"][0], kwp,
                    data.L, data.T)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=4)
    title(ax, f"Forecast PV sistem {ss_id} ({kwp:.2f} kWp, kelompok {group})",
          f"Origin {origin:%Y-%m-%d %H:%M} UTC; interval 95% (CQR)")
    ax.set_xlabel("Jam relatif terhadap origin"); ax.set_ylabel("Daya (kW)")
    S.save(fig, path)


# ------------------------------------------------------------------ interpretability
def plot_adaptive_patches(path, ex: dict, n_patches: int) -> None:
    L = int(ex["lookback"])
    k = min(4, len(ex["labels"]))
    fig, axes = plt.subplots(2 * k, 1, figsize=(10, 2.3 * k * 1.35), squeeze=False,
                             gridspec_kw={"height_ratios": [2.2, 1] * k})
    t = np.arange(L) + 0.5
    for i in range(k):
        ax = axes[2 * i, 0]
        ax.step(np.arange(L + 1), np.r_[ex["x"][i], ex["x"][i][-1]], where="post", color=INK, lw=1.1)
        for b in ex["e"][i][1:-1]:
            ax.axvline(b, color=BLUE, lw=1.1)
        for b in np.arange(1, n_patches) * L / n_patches:
            ax.plot([b, b], [0, -0.04], color=INK2, lw=1, clip_on=False, transform=ax.get_xaxis_transform())
        ax.set_xlim(0, L); ax.set_ylabel("cf")
        lens = np.diff(ex["e"][i])
        title(ax, f"Sistem {ex['ss_id'][i]}, look-back sebelum origin {ex['origin'][i]} UTC",
              f"Garis biru = batas patch hasil belajar (panjang {lens.min():.1f}-{lens.max():.1f} jam); "
              f"tanda abu-abu di bawah = batas seragam PatchTST")
        ax.set_xticklabels([])
        ax2 = axes[2 * i + 1, 0]
        ax2.plot(t, ex["pbar"][i] * L, color=AQUA)
        ax2.axhline(1.0, color=INK2, lw=0.8)
        ax2.set_xlim(0, L); ax2.set_ylabel("densitas\nrelatif")
        if i == k - 1:
            ax2.set_xlabel("Jam dalam look-back (0 = awal window)")
    fig.tight_layout()
    S.save(fig, path)


def plot_resolution_and_lengths(path, interp: dict, lookback: int, n_patches: int, a: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    dens = np.asarray(interp["mean_resolution_density_by_lookback_step"]) * lookback
    start = int(interp.get("lookback_start_hour_utc", 0))
    hours = (start + np.arange(lookback)) % 24
    by_hour = (pd.Series(dens).groupby(hours).mean() - 1.0) * 100
    ax = axes[0]
    ax.plot(by_hour.index + 0.5, by_hour.values, color=BLUE, marker="o", ms=4)
    ax.axhline(0.0, color=INK2, lw=0.8)
    ax.text(23.5, 0.0, "seragam", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(0, 25, 3)); ax.set_xlabel("Jam (UTC, tengah interval)")
    ax.set_ylabel("Selisih densitas vs seragam (%)")
    title(ax, "Di jam mana model memusatkan resolusi", "Rata-rata pbar_t x L pada test; > 0 = patch lebih pendek")
    ax = axes[1]
    h = interp["patch_length_hist"]
    bins, counts = np.asarray(h["bins"]), np.asarray(h["counts"])
    ax.bar(bins[:-1], counts / max(counts.sum(), 1) * 100, width=np.diff(bins) * 0.9, align="edge", color=BLUE)
    pmin, pmax = lookback / n_patches * a / (a + 1), lookback / n_patches * (a + 1) / a
    for v, lab in [(pmin, "P_min"), (lookback / n_patches, "L/N"), (pmax, "P_max")]:
        ax.axvline(v, color=INK2, lw=0.8)
        ax.text(v, ax.get_ylim()[1], f" {lab} = {v:g}", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("Panjang patch (jam)"); ax.set_ylabel("Persentase patch (%)")
    title(ax, "Distribusi panjang patch", "Garis = batas teoretis (Prop. bounds) dan panjang seragam")
    fig.tight_layout()
    S.save(fig, path)


def plot_variable_importance(path, imp: dict) -> None:
    if not imp:
        return
    s = pd.Series(imp).sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(s) + 1.2))
    ax.barh(s.index, s.values * 100, color=BLUE, height=0.6)
    for i, v in enumerate(s.values):
        ax.text(v * 100 + 0.3, i, f"{v * 100:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Bobot variable selection rata-rata (%)")
    ax.grid(axis="y", visible=False)
    title(ax, "Kepentingan past exogenous", "Rata-rata alpha_{n,j} per patch pada data test (jumlah = 100%)")
    S.save(fig, path)


# ------------------------------------------------------------------ evaluation
def plot_error_by_horizon(path, bh: pd.DataFrame, nominal: float) -> None:
    splits = [s for s in ["test_seen", "test_holdout"] if s in set(bh["split"])]
    if not splits:
        return
    names = {"test_seen": "Sistem dikenal", "test_holdout": "Holdout spasial (cold-start)"}
    fig, axes = plt.subplots(len(splits), 2, figsize=(11, 3.4 * len(splits)), squeeze=False)
    for i, sp in enumerate(splits):
        d = bh[(bh["split"] == sp) & (bh["n_points"] > 100)].sort_values("horizon")
        ax = axes[i, 0]
        ax.plot(d["horizon"], d["MAE_cf"] * 100, color=BLUE, marker="o", ms=3.5, label="Model (median)")
        ax.plot(d["horizon"], d["MAE_persistence_cf"] * 100, color=ORANGE, marker="o", ms=3.5, label="Persistence 24 jam")
        ax.set_ylabel("MAE (% kapasitas)"); ax.legend()
        title(ax, f"MAE per jam horizon - {names[sp]}", "Hanya jam siang")
        ax = axes[i, 1]
        ax.plot(d["horizon"], d["PICP"] * 100, color=BLUE, marker="o", ms=3.5)
        ax.axhline(nominal * 100, color=INK2, lw=0.8)
        ax.text(d["horizon"].min(), nominal * 100, f" nominal {nominal * 100:.0f}%", va="bottom", fontsize=8, color=INK2)
        ax.set_ylabel("Cakupan interval (%)")
        ax.set_ylim(min(80, float(d["PICP"].min() * 100) - 2) if len(d) else 80, 100.5)
        title(ax, f"Cakupan interval 95% per jam - {names[sp]}", "PICP setelah kalibrasi CQR")
        for a_ in axes[i]:
            a_.set_xticks(range(0, 25, 3))
            a_.set_xlim(0, 24.5)
        if i == len(splits) - 1:
            axes[i, 0].set_xlabel("Langkah horizon (jam setelah origin 00 UTC)")
            axes[i, 1].set_xlabel("Langkah horizon (jam setelah origin 00 UTC)")
    fig.tight_layout()
    S.save(fig, path)


def plot_monthly(path, bm: pd.DataFrame, nominal: float) -> None:
    if bm.empty:
        return
    names = {"test_seen": ("Sistem dikenal", BLUE), "test_holdout": ("Holdout spasial", ORANGE)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for sp, (lab, col) in names.items():
        d = bm[bm["split"] == sp].sort_values("month")
        if d.empty:
            continue
        x = pd.to_datetime(d["month"])
        axes[0].plot(x, d["MAE_cf"] * 100, color=col, marker="o", ms=3.5, label=lab)
        axes[1].plot(x, d["PICP"] * 100, color=col, marker="o", ms=3.5, label=lab)
    axes[0].set_ylabel("MAE (% kapasitas)"); axes[0].legend()
    title(axes[0], "MAE per bulan (periode test)", "Jam siang; musim memengaruhi tingkat kesulitan")
    axes[1].axhline(nominal * 100, color=INK2, lw=0.8)
    axes[1].set_ylabel("Cakupan interval (%)"); axes[1].legend()
    title(axes[1], "Cakupan interval 95% per bulan")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    S.save(fig, path)


def plot_scatter(path, frames: dict) -> None:
    frames = {k: v for k, v in frames.items() if v is not None and len(v)}
    if not frames:
        return
    names = {"test_seen": "Sistem dikenal", "test_holdout": "Holdout spasial (cold-start)"}
    fig, axes = plt.subplots(1, len(frames), figsize=(5.2 * len(frames), 4.8), squeeze=False)
    for ax, (sp, df) in zip(axes[0], frames.items()):
        d = df[df["daylight"] & df["observed"]]
        hb = ax.hexbin(d["y_true_cf"], d["pred_cf"], gridsize=60, bins="log", cmap=S.SEQ_BLUE, mincnt=1,
                       extent=(0, 1.05, 0, 1.05), linewidths=0)
        ax.plot([0, 1.05], [0, 1.05], color=INK, lw=0.9)
        ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05); ax.set_aspect("equal")
        ax.set_xlabel("Aktual (capacity factor)"); ax.set_ylabel("Forecast median (capacity factor)")
        ax.grid(False)
        cb = fig.colorbar(hb, ax=ax, shrink=0.8)
        cb.set_label("Jumlah titik (skala log)", color=INK2)
        cb.outline.set_visible(False)
        title(ax, names.get(sp, sp), f"Sampel {d['ss_id'].nunique()} sistem, jam siang")
    fig.tight_layout()
    S.save(fig, path)
