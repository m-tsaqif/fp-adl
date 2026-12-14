"""Orkestrasi training satu model pembanding: data -> model -> fit -> kalibrasi interval 95% -> model card.

Satu perintah = satu model (`python main.py train --model <nama>`). Evaluasi, forecast, dan visualisasi
memakai pipeline yang sama dengan model usulan; jenis model dibaca dari checkpoint.
"""
from __future__ import annotations

import time

import torch

import config as C
from pipelines.baselines import registry, third_party
from pipelines.baselines.common import count_parameters
from pipelines.baselines.trainer import BaselineTrainer
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import get_device, save_json, set_seed
from pipelines.training.calibration import calibrate
from pipelines.training.data import WindowData

INPUTS = {
    "target": "target saja (univariat per sistem)",
    "target+past_exog": "target + past exogenous + fitur waktu look-back",
    "all": "target + past exogenous + ramalan GFS + fitur waktu + atribut statis + ID sistem",
}


def run(name: str, run_name: str, resume: bool = False) -> None:
    if name not in registry.ADAPTERS:
        raise SystemExit(f"Model pembanding tidak dikenal: {name}. Pilihan: {', '.join(registry.NAMES)}")
    tdir = P.train_dir(run_name)
    setup_logging(tdir / "logs", "training")
    set_seed(C.TRAIN["seed"])
    dev = get_device()
    cfg = C.BASELINES[name]
    repo = third_party.MODEL_REPO[name]
    log.info("Model pembanding: %s | run: %s | perangkat: %s%s", registry.ADAPTERS[name][2], run_name, dev,
             f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "")
    if repo:
        spec = third_party.REPOS[repo]
        log.info("Kode resmi: %s @ %s (%s)", spec["url"], spec["commit"][:10], third_party.repo_dir(repo))
    if dev.type != "cuda":
        log.warning("CUDA tidak tersedia: training berjalan di CPU (lambat)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = WindowData(dev)
    model, kwargs = registry.build(name, data, run_name)
    model.to(dev)
    pc = count_parameters(model)
    log.info("Parameter: %s (dilatih %s) | input: %s | output: %s", f"{pc['total']:,}", f"{pc['trainable']:,}",
             INPUTS[cfg["inputs"]], cfg["output"])
    save_json(C.snapshot(), tdir / "config_snapshot.json")
    trainer = BaselineTrainer(model, data, run_name, name, kwargs)
    if resume:
        trainer.resume()
    t = time.time()
    fit = trainer.fit()
    log.info("Training selesai dalam %.1f menit; val terbaik %.5f", (time.time() - t) / 60, fit["best_val_loss"])

    from pipelines.training.run import load_model
    best, ck = load_model(run_name, dev)
    trainer.model = best
    cal = calibrate(trainer, data.windows("calib"))
    if best.point:
        cal["method"] = "split conformal (skor |y - y_hat|), per langkah horizon"
        cal["note"] = "model titik: kuantil mentah = prediksi titik, sehingga cakupan mentah ~0"
    save_json(cal, P.model_dir(run_name) / "conformal.json")
    val = trainer.evaluate(trainer.w_val)
    card = {
        "run": run_name, "model_type": name, "model_name": registry.SHORT[name],
        "architecture": registry.ADAPTERS[name][2],
        "official_code": ({"repo": third_party.REPOS[repo]["url"], "commit": third_party.REPOS[repo]["commit"],
                           "license": third_party.REPOS[repo]["license"]} if repo else
                          cfg.get("code_note", "implementasi ulang dari paper (kode resmi belum dirilis)")),
        "best_epoch": ck["epoch"], "best_val_loss": ck["val_loss"], "loss": cfg["loss"],
        "val_metrics_best": val, "parameters": pc, "training": fit, "train_minutes": (time.time() - t) / 60,
        "optimizer": cfg["optim"], "architecture_hyperparameters": cfg["arch"],
        "inputs": {"group": cfg["inputs"], "description": INPUTS[cfg["inputs"]], "lookback": data.L,
                   "horizon": data.T},
        "output": f"{cfg['output']} (capacity factor); interval 95% via conformal.json",
        "conformal": cal, "device": str(dev),
    }
    save_json(card, P.model_dir(run_name) / "model_card.json")
    save_json(card, tdir / "summary.json")
    log.info("Model: %s", P.model_dir(run_name))
