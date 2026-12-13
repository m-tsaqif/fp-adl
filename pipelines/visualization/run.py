"""Orkestrasi pipeline visualisasi: membaca output preprocessing/training/forecasting -> PNG.

Output (outputs/visualization/<run>/):
    01_data_overview.png           lokasi sistem (train vs holdout) + ketersediaan data per bulan
    02_preprocessing_checks.png    keselarasan waktu target & cek de-averaging GFS
    03_training_curves.png         loss, MAE validasi, learning rate, adaptasi batas patch
    04_forecast_examples_<split>.png  contoh forecast + interval 95% (cerah/campuran/berawan)
    05_adaptive_patches.png        batas patch hasil belajar vs seragam + densitas resolusi
    06_resolution_density.png      densitas resolusi per jam & distribusi panjang patch
    07_variable_importance.png     kepentingan past exogenous (variable selection)
    08_error_by_horizon.png        MAE vs persistence & cakupan interval per jam horizon
    09_scatter.png                 forecast vs aktual (hexbin)
    10_monthly_metrics.png         MAE dan cakupan per bulan
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import load_json
from pipelines.visualization import plots


def _try(label, fn, *a):
    try:
        fn(*a)
        log.info("  %s", label)
    except Exception as exc:                      # satu grafik gagal tidak menghentikan yang lain
        log.warning("  %s gagal: %s", label, exc)


def run(run_name: str) -> None:
    vdir = P.viz_dir(run_name)
    setup_logging(vdir / "logs", "visualize")
    pre, rep = P.pre_data(), P.pre_reports()
    fdir, tdir = P.forecast_dir(run_name), P.train_dir(run_name)
    nominal = 1 - C.CALIBRATION["alpha"]

    if (pre / P.SYSTEMS).exists():
        av = rep / "target_availability_by_month.csv"
        _try("01_data_overview.png", plots.plot_data_overview, vdir / "01_data_overview.png",
             pd.read_parquet(pre / P.SYSTEMS), pd.read_csv(av) if av.exists() else None)
    if (rep / "summary.json").exists():
        _try("02_preprocessing_checks.png", plots.plot_preprocessing_checks, vdir / "02_preprocessing_checks.png",
             load_json(rep / "summary.json"))
    card = load_json(tdir / "summary.json") if (tdir / "summary.json").exists() else {}
    baseline = bool(card.get("model_type"))
    if (tdir / "history.csv").exists():
        _try("03_training_curves.png", plots.plot_training_curves, vdir / "03_training_curves.png",
             pd.read_csv(tdir / "history.csv"), card.get("loss", "pinball"),
             card.get("model_name") if baseline else None)
    labels = {"test_seen": "sistem dikenal (periode test)", "test_holdout": "holdout spasial / cold-start (periode test)"}
    for split in ("test_seen", "test_holdout"):
        f = fdir / f"examples_{split}.npz"
        if f.exists():
            ex = dict(np.load(f, allow_pickle=False))
            _try(f"04_forecast_examples_{split}.png", plots.plot_forecast_examples,
                 vdir / f"04_forecast_examples_{split}.png", ex, labels[split])
            if split == "test_seen" and "e" in ex:
                _try("05_adaptive_patches.png", plots.plot_adaptive_patches, vdir / "05_adaptive_patches.png",
                     ex, C.MODEL["n_patches"])
    if (fdir / "interpretability.json").exists() and not baseline:
        it = load_json(fdir / "interpretability.json")
        _try("06_resolution_density.png", plots.plot_resolution_and_lengths, vdir / "06_resolution_density.png",
             it, C.WINDOW["lookback"], C.MODEL["n_patches"], C.MODEL["density_floor"])
        _try("07_variable_importance.png", plots.plot_variable_importance, vdir / "07_variable_importance.png",
             it.get("past_variable_importance", {}))
    if (fdir / "metrics_by_horizon.csv").exists():
        _try("08_error_by_horizon.png", plots.plot_error_by_horizon, vdir / "08_error_by_horizon.png",
             pd.read_csv(fdir / "metrics_by_horizon.csv"), nominal)
    frames = {}
    for split in ("test_seen", "test_holdout"):
        f = fdir / f"forecasts_sample_{split}.parquet"
        frames[split] = pd.read_parquet(f) if f.exists() else None
    _try("09_scatter.png", plots.plot_scatter, vdir / "09_scatter.png", frames)
    if (fdir / "metrics_by_month.csv").exists():
        _try("10_monthly_metrics.png", plots.plot_monthly, vdir / "10_monthly_metrics.png",
             pd.read_csv(fdir / "metrics_by_month.csv"), nominal)
    log.info("Gambar disimpan di %s", vdir)
