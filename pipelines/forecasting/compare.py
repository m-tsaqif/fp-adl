"""Tabel perbandingan semua run yang sudah dievaluasi (outputs/forecasting/<run>/metrics_summary.json).

Output (outputs/comparison/):
    comparison.csv   satu baris per (run, split): metrik titik + interval 95%, parameter, kelompok input
    comparison.md    Tabel A (input target saja) dan Tabel B (dengan exogenous), per split test
"""
from __future__ import annotations

import pandas as pd

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import load_json

COLS = ["MAE_cf", "RMSE_cf", "MAE_kW", "skill_MAE_vs_persistence", "PICP", "MPIW_cf"]
GROUP_LABEL = {"target": "A. Input target saja", "target+past_exog": "B. Dengan exogenous",
               "all": "B. Dengan exogenous"}


def _run_info(run: str) -> dict:
    card_p = P.model_dir(run) / "model_card.json"
    card = load_json(card_p) if card_p.exists() else {}
    if card.get("model_type"):
        return {"model": card.get("model_name", card["model_type"]), "inputs": card["inputs"]["group"],
                "params": card["parameters"]["total"], "best_epoch": card.get("best_epoch")}
    snap_p = P.train_dir(run) / "config_snapshot.json"
    model_cfg = load_json(snap_p).get("MODEL", {}) if snap_p.exists() else {}
    past, fut = model_cfg.get("use_past_exog", True), model_cfg.get("use_future_exog", True)
    group = "all" if (past and fut) else ("target" if not (past or fut) else "target+past_exog")
    name = "Adaptive PatchTST (usulan)" if model_cfg.get("adaptive", True) else "PatchTST seragam (ablasi)"
    params = card.get("parameters", {})
    return {"model": name, "inputs": group, "params": params.get("total"), "best_epoch": card.get("best_epoch")}


def run() -> None:
    out = C.OUTPUT_DIR / "comparison"
    setup_logging(out / "logs", "compare")
    root = C.OUTPUT_DIR / "forecasting"
    rows = []
    for f in sorted(root.glob("*/metrics_summary.json")) if root.exists() else []:
        run_name = f.parent.name
        ms = load_json(f)
        info = _run_info(run_name)
        for split, m in ms.get("metrics_daytime", {}).items():
            rows.append({"run": run_name, **info, "split": split, **{c: m.get(c) for c in COLS},
                         "n": m.get("n")})
    if not rows:
        raise SystemExit(f"Belum ada run yang dievaluasi di {root}; jalankan dulu `python main.py evaluate`.")
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)
    lines = ["# Perbandingan model (periode test, jam siang yang teramati)", "",
             "cf = capacity factor (fraksi kWp). Skill = 1 - MAE / MAE persistence 24 jam. "
             "PICP / MPIW = cakupan / lebar interval 95%.", ""]
    for group in ("A. Input target saja", "B. Dengan exogenous"):
        sub = df[df["inputs"].map(GROUP_LABEL) == group]
        if sub.empty:
            continue
        lines += [f"## {group}", ""]
        for split in ("test_seen", "test_holdout"):
            t = sub[sub["split"] == split].sort_values("MAE_cf")
            if t.empty:
                continue
            lines += [f"### {split}", "", "| Model | Run | Parameter | MAE (cf) | RMSE (cf) | MAE (kW) | Skill | PICP | MPIW (cf) |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
            for _, r in t.iterrows():
                p = f"{int(r['params']):,}" if pd.notna(r["params"]) else "-"
                lines.append(f"| {r['model']} | {r['run']} | {p} | {r['MAE_cf']:.4f} | {r['RMSE_cf']:.4f} | "
                             f"{r['MAE_kW']:.3f} | {r['skill_MAE_vs_persistence']:.3f} | {r['PICP']:.3f} | "
                             f"{r['MPIW_cf']:.4f} |")
            lines.append("")
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        log.info("Perbandingan:\n%s", df[["run", "model", "inputs", "split", "params", "MAE_cf", "skill_MAE_vs_persistence",
                                          "PICP", "MPIW_cf"]].round(4).to_string(index=False))
    log.info("Disimpan: %s dan %s", out / "comparison.csv", out / "comparison.md")
