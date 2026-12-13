"""Orkestrasi pipeline training: data -> model -> fit (early stopping) -> kalibrasi CQR -> model card."""
from __future__ import annotations

import time

import torch

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import get_device, save_json, set_seed
from pipelines.model.adaptive_patchtst import AdaptivePatchTST, count_parameters
from pipelines.training.calibration import calibrate
from pipelines.training.data import WindowData
from pipelines.training.trainer import Trainer


def build_model(data: WindowData, model_cfg: dict | None = None):
    kwargs = dict(cfg=dict(model_cfg or C.MODEL), lookback=data.L, horizon=data.T, n_past=data.n_past,
                  n_future=data.n_future, n_time=data.n_time, n_static=data.n_static, n_series=data.n_series)
    return AdaptivePatchTST(**kwargs), kwargs


def load_model(run: str, device, which: str = "best.pt"):
    """Muat checkpoint model usulan atau model pembanding (dibedakan oleh `model_type`)."""
    path = P.model_dir(run) / which
    if not path.exists():
        raise SystemExit(f"Checkpoint tidak ditemukan: {path} (latih dulu run '{run}')")
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("model_type"):
        from pipelines.baselines.registry import construct
        model = construct(ck["model_type"], ck["model_kwargs"]).to(device)
    else:
        model = AdaptivePatchTST(**ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def run(run_name: str, resume: bool = False) -> None:
    tdir = P.train_dir(run_name)
    setup_logging(tdir / "logs", "training")
    set_seed(C.TRAIN["seed"])
    dev = get_device()
    log.info("Run: %s | perangkat: %s%s", run_name, dev,
             f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "")
    if dev.type != "cuda":
        log.warning("CUDA tidak tersedia: training berjalan di CPU (lambat)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = WindowData(dev)
    model, kwargs = build_model(data)
    model.to(dev)
    pc = count_parameters(model)
    log.info("Parameter: %s total, %s tanpa tabel embedding identitas", f"{pc['total']:,}",
             f"{pc['total_excluding_embedding_table']:,}")
    save_json(C.snapshot(), tdir / "config_snapshot.json")
    trainer = Trainer(model, data, run_name, kwargs)
    if resume:
        trainer.resume()
    t = time.time()
    fit = trainer.fit()
    log.info("Training selesai dalam %.1f menit; val terbaik %.5f", (time.time() - t) / 60, fit["best_val_loss"])

    # muat bobot terbaik lalu kalibrasi interval 95%
    best, ck = load_model(run_name, dev)
    trainer.model = best
    cal = calibrate(trainer, data.windows("calib"))
    save_json(cal, P.model_dir(run_name) / "conformal.json")
    val = trainer.evaluate(trainer.w_val)
    card = {
        "run": run_name, "architecture": "Exogenous-Aware Learnable-Boundary Adaptive PatchTST",
        "best_epoch": ck["epoch"], "best_val_pinball": ck["val_loss"], "val_metrics_best": val,
        "parameters": pc, "training": fit, "train_minutes": (time.time() - t) / 60,
        "inputs": {"lookback": data.L, "horizon": data.T, "past_exogenous": data.past_names,
                   "future_known": data.future_names, "known_time_features":
                   ["sin_hour", "cos_hour", "sin_doy", "cos_doy", "sin_solar_elevation", "clearsky_ghi_kw"],
                   "static": ["log_kwp", "tilt_deg", "sin_azimuth", "cos_azimuth", "lat", "lon", "elevation_m"]},
        "output": "kuantil capacity factor (kalikan kWp untuk kW); interval 95% via conformal.json",
        "conformal": cal, "device": str(dev),
    }
    save_json(card, P.model_dir(run_name) / "model_card.json")
    save_json(card, tdir / "summary.json")
    log.info("Model: %s", P.model_dir(run_name))
