"""Pipeline forecasting: evaluasi periode test (sistem dikenal & holdout spasial) dan forecast tunggal.

Output (outputs/forecasting/<run>/):
    metrics_summary.json          metrik per split (titik + interval 95%) dan baseline persistence
    metrics_by_horizon.csv        metrik per langkah horizon (jam ke-1..T)
    metrics_by_month.csv          metrik per bulan origin
    forecasts_sample_<split>.parquet  forecast per jam untuk sampel sistem
    interpretability.json         kepentingan variabel (alpha), densitas resolusi rata-rata, panjang patch
    examples.npz                  window contoh (cerah/berawan/campuran) untuk grafik
    single/                       hasil `python main.py forecast`
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import get_device, load_json, save_json
from pipelines.forecasting.metrics import MetricAccumulator
from pipelines.forecasting.predict import predict_batches
from pipelines.training.data import WindowData
from pipelines.training.run import load_model

EVAL_SPLITS = ("test_seen", "test_holdout")
EXAMPLE_KEYS = ("w", "x", "y", "valid", "m", "med", "lo", "hi", "q", "e", "pbar", "kwp", "clearsky")
LEN_BINS = np.arange(0, 30.5, 0.5)


def _load(run: str, data_device: str | None = None):
    dev = get_device()
    data = WindowData(dev, data_device=data_device)
    model, ck = load_model(run, dev)
    conf = load_json(P.model_dir(run) / "conformal.json")
    return data, model, ck, conf, np.asarray(conf["qhat_per_horizon_cf"], dtype=np.float32)


def evaluate(run: str) -> None:
    fdir = P.forecast_dir(run)
    setup_logging(fdir / "logs", "evaluate")
    data, model, ck, conf, qhat = _load(run)
    log.info("Model %s (epoch terbaik %d). Interval: %s", run, ck["epoch"], conf["method"])
    rng = np.random.default_rng(C.TRAIN["seed"] + 7)
    acc = MetricAccumulator(conf["alpha"])
    sysdf = data.systems
    ss_of = sysdf["ss_id"].to_numpy()
    T, L = data.T, data.L
    interp = {"alpha_sum": None, "alpha_n": 0, "pbar_sum": np.zeros(L), "pbar_n": 0,
              "len_hist": np.zeros(len(LEN_BINS) - 1), "e_sum": None}
    summary = {}
    for split in EVAL_SPLITS:
        w = data.windows(split)
        if len(w) == 0:
            log.warning("Split %s kosong; dilewati", split)
            continue
        uniq = np.unique(w[:, 0])
        keep_sys = set(rng.choice(uniq, size=min(C.FORECAST["save_forecast_systems"], len(uniq)), replace=False).tolist())
        rows, ex = [], []
        t = time.time()
        for r in predict_batches(model, data, w, qhat):
            ok = r["valid"] & r["m"]
            month = data.origin_times(r["w"][:, 1]).strftime("%Y-%m").to_numpy()
            kwp = np.broadcast_to(r["kwp"][:, None], r["y"].shape)
            args = (r["y"], r["med"], r["lo"], r["hi"], r["persistence"], kwp)
            acc.add((split, "all"), *(a.ravel() for a in args), ok.ravel())
            for h in range(T):
                acc.add((split, f"h{h + 1:02d}"), *(a[:, h] for a in args), ok[:, h])
            for mo in np.unique(month):
                sel = month == mo
                acc.add((split, mo), *(a[sel].ravel() for a in args), ok[sel].ravel())
            if r["alpha"] is not None:
                a_mean = r["alpha"].mean(axis=1).sum(axis=0)
                interp["alpha_sum"] = a_mean if interp["alpha_sum"] is None else interp["alpha_sum"] + a_mean
                interp["alpha_n"] += len(r["w"])
            if r["pbar"] is not None:
                interp["pbar_sum"] += r["pbar"].sum(axis=0)
                interp["pbar_n"] += len(r["w"])
                interp["len_hist"] += np.histogram(np.diff(r["e"], axis=1).ravel(), bins=LEN_BINS)[0]
                es = r["e"].sum(axis=0)
                interp["e_sum"] = es if interp["e_sum"] is None else interp["e_sum"] + es
            sel = np.isin(r["w"][:, 0], list(keep_sys))
            if sel.any():
                rows.append(_rows(data, r, sel, ss_of))
                ex.append({k: r[k][sel] for k in EXAMPLE_KEYS if r[k] is not None})
        log.info("%s: %d window dievaluasi dalam %.1f s", split, len(w), time.time() - t)
        if rows:
            pd.concat(rows, ignore_index=True).to_parquet(fdir / f"forecasts_sample_{split}.parquet")
        summary[split] = acc.finalize(acc.groups[(split, "all")]) if (split, "all") in acc.groups else {}
        if ex:
            _store_examples(fdir, split, ex, data, ss_of)
    tab = acc.table(["split", "group"])
    tab[tab["group"].str.startswith("h")].assign(horizon=lambda d: d["group"].str[1:].astype(int)) \
        .drop(columns="group").to_csv(fdir / "metrics_by_horizon.csv", index=False)
    tab[tab["group"].str.match(r"\d{4}-\d{2}")].rename(columns={"group": "month"}) \
        .to_csv(fdir / "metrics_by_month.csv", index=False)
    save_json({"run": run, "model_type": ck.get("model_type", "adaptive_patchtst"), "best_epoch": ck["epoch"],
               "metrics_daytime": summary, "conformal": conf,
               "notes": "Metrik dihitung pada jam siang yang teramati; cf = capacity factor (fraksi kWp). "
                        "Persistence = nilai jam yang sama 24 jam sebelumnya."},
              fdir / "metrics_summary.json")
    if interp["pbar_n"] == 0:             # model pembanding: tidak ada batas patch / bobot variabel
        _log_summary(summary, fdir)
        return
    names = data.past_names
    out = {"past_variable_importance": dict(zip(names, (interp["alpha_sum"] / max(interp["alpha_n"], 1)).tolist()))
           if interp["alpha_sum"] is not None else {},
           "mean_resolution_density_by_lookback_step": (interp["pbar_sum"] / max(interp["pbar_n"], 1)).tolist(),
           "mean_boundaries": (interp["e_sum"] / max(interp["pbar_n"], 1)).tolist(),
           "patch_length_hist": {"bins": LEN_BINS.tolist(), "counts": interp["len_hist"].tolist()},
           "lookback_start_hour_utc": int((24 + data.h0 - L % 24) % 24)}
    save_json(out, fdir / "interpretability.json")
    _log_summary(summary, fdir)


def _log_summary(summary: dict, fdir) -> None:
    for split, m in summary.items():
        log.info("%-12s MAE %.4f cf (%.3f kW) | RMSE %.4f cf | skill vs persistence %.3f | PICP %.3f | MPIW %.4f cf",
                 split, m["MAE_cf"], m["MAE_kW"], m["RMSE_cf"], m["skill_MAE_vs_persistence"], m["PICP"], m["MPIW_cf"])
    log.info("Output evaluasi: %s", fdir)


def _rows(data, r, sel, ss_of) -> pd.DataFrame:
    w = r["w"][sel]
    n, T = len(w), data.T
    origin = data.origin_times(w[:, 1])
    valid_time = origin.repeat(T) + pd.to_timedelta(np.tile(np.arange(1, T + 1), n), unit="h")
    kwp = np.repeat(r["kwp"][sel], T)
    df = pd.DataFrame({
        "ss_id": np.repeat(ss_of[w[:, 0]], T), "origin_time": origin.repeat(T), "valid_time": valid_time,
        "horizon_h": np.tile(np.arange(1, T + 1), n), "daylight": r["m"][sel].ravel(),
        "observed": r["valid"][sel].ravel(), "kWp": kwp,
        "y_true_cf": np.where(r["valid"][sel], r["y"][sel], np.nan).ravel(),
        "pred_cf": r["med"][sel].ravel(), "lo95_cf": r["lo"][sel].ravel(), "hi95_cf": r["hi"][sel].ravel(),
        "persistence_cf": r["persistence"][sel].ravel(),
    })
    for c in ("y_true", "pred", "lo95", "hi95", "persistence"):
        df[f"{c}_kW"] = df[f"{c}_cf"] * df["kWp"]
    return df


def _store_examples(fdir, split, ex, data, ss_of) -> None:
    """Pilih window cerah, campuran, berawan (rasio energi aktual / clear-sky pada horizon)."""
    cat = {k: np.concatenate([e[k] for e in ex]) for k in ex[0]}
    y = np.where(cat["valid"], cat["y"], 0.0)
    cs = np.where(cat["m"], cat["clearsky"], 0.0)
    obs = (cat["valid"] | ~cat["m"]).all(axis=1) & (cs.sum(axis=1) > 2.0)
    if obs.sum() < 3:
        return
    ratio = y.sum(axis=1) / np.maximum(cs.sum(axis=1), 1e-6)
    idx = np.flatnonzero(obs)
    order = idx[np.argsort(ratio[idx])]
    k = max(1, C.FORECAST["n_example_windows"] // 3)
    pick = {"cloudy": order[:max(1, len(order) // 10)], "mixed": order[len(order) // 2 - len(order) // 20: len(order) // 2 + len(order) // 20 + 1],
            "clear": order[-max(1, len(order) // 10):]}
    rng = np.random.default_rng(0)
    chosen, labels = [], []
    for lab, cand in pick.items():
        sel = rng.choice(cand, size=min(k, len(cand)), replace=False)
        chosen.extend(sel.tolist())
        labels.extend([lab] * len(sel))
    chosen = np.asarray(chosen)
    nb = min(C.FORECAST["n_boundary_examples"], len(chosen))
    np.savez_compressed(
        fdir / f"examples_{split}.npz", labels=np.asarray(labels), ss_id=ss_of[cat["w"][chosen, 0]],
        origin=data.origin_times(cat["w"][chosen, 1]).strftime("%Y-%m-%d %H:%M").to_numpy().astype(str),
        **{k: cat[k][chosen] for k in ("x", "y", "valid", "m", "med", "lo", "hi", "q", "e", "pbar", "kwp")
           if k in cat},
        boundary_idx=np.arange(nb), lookback=data.L, horizon=data.T)


def single_forecast(run: str, ss_id: int, date: str) -> None:
    fdir = P.forecast_dir(run) / "single"
    setup_logging(fdir / "logs", "forecast")
    data, model, ck, conf, qhat = _load(run, data_device="cpu")
    sysdf = data.systems
    hit = sysdf.index[sysdf["ss_id"] == ss_id]
    if len(hit) == 0:
        raise SystemExit(f"ss_id {ss_id} tidak ada di data preprocessing (mungkin tidak lolos seleksi)")
    s = int(sysdf.loc[hit[0], "sys_idx"])
    day = int((pd.Timestamp(date, tz="UTC") - data.base) / pd.Timedelta(days=1))
    t0 = 24 * day + data.h0 - 1
    if t0 - data.L + 1 < 0 or t0 + data.T > int(data.grid["n_hours"]) - 1:
        raise SystemExit(f"Tanggal {date} di luar rentang data (butuh {data.L} jam look-back dan {data.T} jam horizon)")
    rank = np.load(P.pre_file(P.FUTURE_RANK))
    if rank[int(sysdf.loc[hit[0], "cell_idx"]), day] < 0:
        raise SystemExit(f"Ramalan GFS tidak tersedia untuk origin {date}")
    miss = np.load(P.pre_file(P.TARGET_MISSING), mmap_mode="r")[s, t0 - data.L + 1:t0 + 1]
    if miss.mean() > C.PREPROCESS["max_missing_lookback"]:
        log.warning("Look-back memiliki %.0f%% data hilang (diisi saat preprocessing)", 100 * miss.mean())
    r = next(predict_batches(model, data, np.array([[s, day]], dtype=np.int32), qhat))
    origin = data.origin_times(np.array([day]))[0]
    kwp = float(r["kwp"][0])
    df = pd.DataFrame({
        "valid_time_utc": origin + pd.to_timedelta(np.arange(1, data.T + 1), unit="h"),
        "forecast_kW": r["med"][0] * kwp, "lo95_kW": r["lo"][0] * kwp, "hi95_kW": r["hi"][0] * kwp,
        "actual_kW": np.where(r["valid"][0], r["y"][0] * kwp, np.nan),
        "persistence_kW": r["persistence"][0] * kwp, "daylight": r["m"][0],
    })
    tag = f"ss{ss_id}_{origin.strftime('%Y%m%d')}"
    df.to_csv(fdir / f"{tag}.csv", index=False)
    from pipelines.visualization.plots import plot_single_forecast
    plot_single_forecast(fdir / f"{tag}.png", r, data, origin, ss_id, sysdf.loc[hit[0], "group"])
    with pd.option_context("display.width", 140, "display.max_rows", 50):
        log.info("Forecast sistem %d (%.2f kWp, kelompok %s), origin %s:\n%s", ss_id, kwp,
                 sysdf.loc[hit[0], "group"], origin, df.round(3).to_string(index=False))
    log.info("Disimpan: %s.csv dan .png di %s", tag, fdir)
