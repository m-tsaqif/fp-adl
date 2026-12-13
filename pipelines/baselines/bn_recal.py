"""Re-estimasi statistik BatchNorm ("precise BN") sebagai run terpisah: <run>_bnrecal.

Dipakai untuk TimeMosaic. Encoder-nya diakhiri BatchNorm setelah lapisan ber-dropout. Saat dropout aktif
(training), variansi fitur sebelum BatchNorm jauh lebih besar daripada saat dropout mati (evaluasi), sehingga
running statistics hasil training tidak cocok dengan kondisi evaluasi (variance shift dropout-BN,
Li dkk., CVPR 2019).

Langkah ini TIDAK mengubah bobot: running mean/var setiap BatchNorm dihitung ulang sebagai rata-rata kumulatif
pada window train dengan dropout mati (= kondisi inferensi). Hasilnya disimpan sebagai run baru dengan kalibrasi
conformal sendiri; run asli tetap utuh, sehingga keduanya bisa dilaporkan.
"""
from __future__ import annotations

import shutil

import numpy as np
import torch

import config as C
from pipelines.baselines.common import count_parameters
from pipelines.baselines.trainer import BaselineTrainer
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import get_device, load_json, save_json, set_seed
from pipelines.training.calibration import calibrate
from pipelines.training.data import WindowData


@torch.no_grad()
def recalibrate(model, data, n_windows: int, bs: int, seed: int) -> int:
    """Hitung ulang running statistics semua BatchNorm (dropout mati). Kembalikan jumlah lapisan BN."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    momentum = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                      # rata-rata kumulatif, bukan moving average
    model.eval()
    for m in bns:
        m.train()
    w = data.windows("train")
    rng = np.random.default_rng(seed)
    w = w[rng.choice(len(w), min(n_windows, len(w)), replace=False)]
    amp = torch.bfloat16 if data.device.type == "cuda" else None
    for i in range(0, len(w), bs):
        b = data.batch(w[i:i + bs])
        with torch.autocast(device_type="cuda", dtype=amp, enabled=amp is not None):
            model(b)
    for m, mom in zip(bns, momentum):
        m.momentum = mom
    model.eval()
    return len(bns)


def run(src: str) -> None:
    dst = f"{src}_bnrecal"
    tdir = P.train_dir(dst)
    setup_logging(tdir / "logs", "bn_recal")
    set_seed(C.TRAIN["seed"])
    dev = get_device()
    from pipelines.training.run import load_model
    data = WindowData(dev)
    model, ck = load_model(src, dev)
    name = ck.get("model_type")
    if not name:
        raise SystemExit(f"Run '{src}' bukan model pembanding; bn-recal hanya untuk model pembanding")
    trainer = BaselineTrainer(model, data, dst, name, ck["model_kwargs"])
    before = trainer.evaluate(trainer.w_val)
    n_win = int(C.BASELINE_TRAIN["bn_recal_windows"])
    bs = getattr(model, "eval_batch_size", None) or C.FORECAST["batch_size"]
    n_bn = recalibrate(model, data, n_win, bs, C.TRAIN["seed"] + 23)
    if n_bn == 0:
        raise SystemExit(f"Model '{name}' tidak memakai BatchNorm; tidak ada yang perlu dikalibrasi ulang")
    after = trainer.evaluate(trainer.w_val)
    log.info("Re-estimasi %d lapisan BatchNorm pada %s window train (dropout mati)", n_bn, f"{n_win:,}")
    log.info("Validasi sebelum: loss %.5f, MAE siang %.4f cf | sesudah: loss %.5f, MAE siang %.4f cf",
             before["loss"], before["mae_day_cf"], after["loss"], after["mae_day_cf"])
    info = {"source_run": src, "batchnorm_layers": n_bn, "windows": n_win, "dropout": "mati",
            "val_before": before, "val_after": after}
    payload = {k: v for k, v in ck.items() if k in ("model_type", "model_kwargs", "epoch", "config", "stats", "grid")}
    payload.update({"model": model.state_dict(), "val_loss": after["loss"], "bn_recalibration": info})
    mdir = P.model_dir(dst)
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, mdir / "best.pt")
    cal = calibrate(trainer, data.windows("calib"))
    if model.point:
        cal["method"] = "split conformal (skor |y - y_hat|), per langkah horizon"
    save_json(cal, mdir / "conformal.json")

    src_card_p = P.model_dir(src) / "model_card.json"
    card = load_json(src_card_p) if src_card_p.exists() else {"model_type": name}
    card.update({"run": dst, "model_name": f"{card.get('model_name', name)} (BN re-estimasi)",
                 "best_val_loss": after["loss"], "val_metrics_best": after, "conformal": cal,
                 "parameters": count_parameters(model), "bn_recalibration": info})
    save_json(card, mdir / "model_card.json")
    save_json(card, tdir / "summary.json")
    hist = P.train_dir(src) / "history.csv"
    if hist.exists():
        shutil.copy2(hist, tdir / "history.csv")     # kurva training sama dengan run sumber
    log.info("Run baru: %s (evaluasi: python main.py evaluate --run-name %s)", mdir, dst)
