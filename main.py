"""Entry point semua pipeline.

    python main.py preprocess              # data mentah -> array siap model
    python main.py train                   # training + kalibrasi interval 95% (CQR)
    python main.py evaluate                # forecast periode test + metrik
    python main.py visualize               # grafik
    python main.py all                     # keempatnya berurutan
    python main.py forecast --ss-id 2405 --date 2024-08-15   # satu forecast + interval + grafik
    python main.py selftest                # uji properti matematis arsitektur
    python main.py status                  # status output

Model pembanding (dijalankan satu per satu; run default = nama model):
    python main.py baselines-setup         # clone kode resmi (sekali)
    python main.py train --model patchtst  # patchtst | timexer | timemosaic | entrope | tft | wavelet
    python main.py evaluate --model patchtst
    python main.py visualize --model patchtst
    python main.py compare                 # tabel perbandingan semua run yang sudah dievaluasi
    python main.py bn-recal --model timemosaic   # run tambahan <run>_bnrecal: statistik BatchNorm diestimasi ulang
    python main.py eda                     # EDA dataset untuk paper (outputs/eda/)
    python main.py benchmark --model gru   # evaluasi pada subset window test bersama (per model)
    python main.py significance            # uji Diebold-Mariano dari hasil benchmark
    python main.py paper-figures           # grafik perbandingan model, ablasi, analisis batas patch

Opsi umum: --run-name NAMA, --set SECTION.key=value (boleh berulang), --overwrite
"""
from __future__ import annotations

import argparse
import sys
import warnings

import config as C
from pipelines.common.utils import apply_overrides

BASELINE_NAMES = ("patchtst", "timexer", "timemosaic", "entrope", "tft", "wavelet", "lstm", "gru")

warnings.filterwarnings("ignore", message=".*'generic' unit.*")


def _status() -> None:
    from pipelines.common import paths as P
    print(f"Data mentah : {C.RAW_DIR}")
    print(f"Output      : {C.OUTPUT_DIR}")
    print(f"Model       : {C.MODELS_DIR}\n")
    print("Preprocessing:")
    for f in [P.SYSTEMS, P.CALENDAR, P.SOLAR, P.TARGET_RAW, P.TARGET_FILLED, P.PAST, P.FUTURE, P.STATS] + \
             [P.WINDOWS.format(split=s) for s in P.SPLITS]:
        p = P.pre_file(f)
        print(f"  [{'x' if p.exists() else ' '}] {f}")
    run = C.RUN_NAME
    print(f"\nRun '{run}':")
    for label, p in [("model terbaik", P.model_dir(run) / "best.pt"),
                     ("kalibrasi CQR", P.model_dir(run) / "conformal.json"),
                     ("history training", P.train_dir(run) / "history.csv"),
                     ("metrik test", P.forecast_dir(run) / "metrics_summary.json"),
                     ("visualisasi", P.viz_dir(run))]:
        print(f"  [{'x' if p.exists() else ' '}] {label:18s} {p}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preprocess", "train", "evaluate", "visualize", "all",
                                        "forecast", "selftest", "status", "baselines-setup", "compare",
                                        "bn-recal", "benchmark", "significance", "eda", "paper-figures"])
    ap.add_argument("--model", choices=("adaptive",) + BASELINE_NAMES, default="adaptive",
                    help="model yang dilatih: adaptive (usulan, default) atau model pembanding")
    ap.add_argument("--run-name", default=None,
                    help="nama run (default config.RUN_NAME untuk model usulan, nama model untuk pembanding)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.key=value",
                    help="override konfigurasi, mis. --set TRAIN.epochs=5")
    ap.add_argument("--overwrite", action="store_true", help="hitung ulang walau output sudah ada")
    ap.add_argument("--resume", action="store_true", help="lanjutkan training dari last.pt")
    ap.add_argument("--only", nargs="*", help="preprocess: hanya langkah tertentu")
    ap.add_argument("--ss-id", type=int, help="forecast: ID sistem UK PV")
    ap.add_argument("--date", help="forecast: tanggal origin (YYYY-MM-DD), origin pukul origin_hour_utc")
    args = ap.parse_args(argv)

    applied = apply_overrides(args.set)
    if args.run_name:
        C.RUN_NAME = args.run_name
    elif args.model != "adaptive":
        C.RUN_NAME = args.model
    if applied:
        print("Override:", ", ".join(applied))

    cmd = args.command
    if cmd == "status":
        _status()
        return
    if cmd == "baselines-setup":
        from pipelines.baselines.third_party import setup
        from pipelines.common.logging_utils import setup_logging
        setup_logging(C.OUTPUT_DIR / "baselines_setup" / "logs", "baselines_setup")
        setup()
        return
    if cmd == "compare":
        from pipelines.forecasting.compare import run as compare
        compare()
        return
    if cmd == "benchmark":
        from pipelines.forecasting.benchmark import run as benchmark
        benchmark(C.RUN_NAME)
        return
    if cmd == "significance":
        from pipelines.forecasting.significance import run as significance
        significance()
        return
    if cmd == "eda":
        from pipelines.visualization.eda import run as eda
        eda()
        return
    if cmd == "paper-figures":
        from pipelines.visualization.compare_plots import run as paper_figures
        paper_figures()
        return
    if cmd == "bn-recal":
        from pipelines.baselines.bn_recal import run as bn_recal
        bn_recal(C.RUN_NAME)
        return
    if cmd == "selftest":
        from pipelines.model.selftest import run as selftest
        selftest()
        return
    if cmd in ("preprocess", "all"):
        from pipelines.preprocessing.run import run as preprocess
        preprocess(overwrite=args.overwrite, only=args.only)
    if cmd in ("train", "all"):
        if args.model == "adaptive":
            from pipelines.training.run import run as train
            train(C.RUN_NAME, resume=args.resume)
        else:
            from pipelines.baselines.run import run as train_baseline
            train_baseline(args.model, C.RUN_NAME, resume=args.resume)
    if cmd in ("evaluate", "all"):
        from pipelines.forecasting.run import evaluate
        evaluate(C.RUN_NAME)
    if cmd in ("visualize", "all"):
        from pipelines.visualization.run import run as visualize
        visualize(C.RUN_NAME)
    if cmd == "forecast":
        if args.ss_id is None or args.date is None:
            sys.exit("forecast membutuhkan --ss-id dan --date")
        from pipelines.forecasting.run import single_forecast
        single_forecast(C.RUN_NAME, args.ss_id, args.date)


if __name__ == "__main__":
    main()
