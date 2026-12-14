"""Benchmark bersama: semua model dievaluasi pada SUBSET WINDOW TEST YANG SAMA, untuk uji signifikansi
(Diebold-Mariano) dan grafik perbandingan. Dijalankan per model (satu run per perintah):

    python main.py benchmark --model gru            # atau --run-name <run>

Window: seluruh test_holdout + sampel acak tetap test_seen (config BENCHMARK). Window contoh dipilih dari
data saja (indeks kecerahan langit), sehingga identik untuk semua model.

Output: outputs/comparison/benchmark/<run>.npz berisi jumlahan (bukan rata-rata) per kelompok:
    day_*   [split, hari]         -> loss harian untuk uji DM
    hour_*  [split, jam horizon]
    sky_*   [split, kelas langit] (mendung / campuran / cerah, dari indeks kecerahan teramati)
    sys_*   [sistem]              -> MAE per sistem
    ex_*    forecast window contoh
Statistik per kelompok: n (titik siang teramati), ae, se, cov (tercakup interval), wid (lebar), wink
(skor Winkler 95%), pb (pinball rata-rata 3 kuantil mentah). Persistence 24 jam ikut dihitung sebagai
run "persistence".
"""
from __future__ import annotations

import numpy as np

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log, setup_logging
from pipelines.common.utils import load_json, save_json
from pipelines.forecasting.predict import predict_batches

SPLITS = ("test_seen", "test_holdout")
STATS = ("n", "ae", "se", "cov", "wid", "wink", "pb")
SKY = ("overcast", "mixed", "clear")


def bench_dir():
    return C.OUTPUT_DIR / "comparison" / "benchmark"


def common_windows(data) -> dict:
    """Subset window test yang sama untuk semua run (deterministik)."""
    cfg = C.BENCHMARK
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    for split, n in (("test_seen", cfg["n_test_seen"]), ("test_holdout", cfg["n_test_holdout"])):
        w = data.windows(split)
        if n is not None and len(w) > n:
            w = w[np.sort(rng.choice(len(w), n, replace=False))]
        out[split] = w
    return out


def clearness(b) -> np.ndarray:
    """Indeks kecerahan harian teramati: sum(cf) / sum(GHI clear-sky / 1000) pada jam siang teramati."""
    y, m, ok = b["y"], b["m"] > 0, b["y_valid"]
    cs = b["c_fut"][..., 5]
    mm = (m & ok).float()
    return ((y.nan_to_num() * mm).sum(1) / (cs * mm).sum(1).clamp_min(1e-6)).cpu().numpy()


def sky_thresholds(data, windows: dict) -> tuple[float, float]:
    """Tertil indeks kecerahan pada subset test_seen (data saja, sama untuk semua run)."""
    k = []
    w = windows["test_seen"]
    for i in range(0, len(w), 8192):
        k.append(clearness(data.batch(w[i:i + 8192])))
    k = np.concatenate(k)
    return tuple(np.quantile(k[np.isfinite(k)], [1 / 3, 2 / 3]).tolist())


def example_windows(data, windows: dict, thr) -> np.ndarray:
    """4 window contoh: test_seen mendung / campuran / cerah (musim panas) + test_holdout campuran."""
    rng = np.random.default_rng(C.BENCHMARK["seed"] + 1)
    out = []
    for split, cls in (("test_seen", 0), ("test_seen", 1), ("test_seen", 2), ("test_holdout", 1)):
        w = windows[split]
        months = data.origin_times(w[:, 1]).month
        cand = w[(months >= 5) & (months <= 8)]
        cand = cand[rng.choice(len(cand), min(4096, len(cand)), replace=False)]
        k = clearness(data.batch(cand))
        lo, hi = ((-np.inf, thr[0]), (thr[0], thr[1]), (thr[1], np.inf))[cls]
        target = {0: np.quantile(k, 0.10), 1: np.mean(thr), 2: np.quantile(k, 0.95)}[cls]
        sel = np.where((k > lo) & (k <= hi))[0]
        out.append(cand[sel[np.argmin(np.abs(k[sel] - target))]])
    return np.stack(out)


class _Acc:
    def __init__(self, shape):
        self.s = {k: np.zeros(shape) for k in STATS}

    def add(self, idx, **v):
        for k, x in v.items():
            np.add.at(self.s[k], idx, x)


def _point_stats(r, alpha, quantiles):
    """Statistik per titik (n_win, T) untuk satu batch, hanya jam siang teramati."""
    ok = r["valid"].astype(bool) & r["m"]
    y = np.nan_to_num(r["y"])
    err = r["med"] - y
    lo, hi = r["lo"], r["hi"]
    cov = (y >= lo) & (y <= hi)
    wid = hi - lo
    wink = wid + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    q = r["q"]
    d = y[..., None] - q
    pb = np.maximum(quantiles * d, (quantiles - 1) * d).mean(-1)
    f = ok.astype(np.float64)
    return {"n": f, "ae": np.abs(err) * f, "se": err ** 2 * f, "cov": cov * f, "wid": wid * f,
            "wink": wink * f, "pb": pb * f}


def _persistence_record(r, alpha, quantiles):
    p = np.where(r["m"], r["persistence"], 0.0)
    rr = dict(r, med=p, lo=p, hi=p, q=np.repeat(p[..., None], len(quantiles), -1))
    return _point_stats(rr, alpha, quantiles)


def run(run_name: str) -> None:
    from pipelines.forecasting.run import _load
    out = bench_dir()
    setup_logging(out / "logs", f"benchmark_{run_name}")
    data, model, ck, conf, qhat = _load(run_name)
    alpha = float(conf["alpha"])
    quantiles = np.asarray(C.MODEL["quantiles"])
    windows = common_windows(data)
    meta_p = out / "meta.json"
    if meta_p.exists():
        meta = load_json(meta_p)
        thr = tuple(meta["sky_thresholds"])
        ex_w = np.asarray(meta["example_windows"], dtype=np.int32)
    else:
        thr = sky_thresholds(data, windows)
        ex_w = example_windows(data, windows, thr)
        n_days = int(data.grid["n_days"])
        test_days = np.unique(np.concatenate([w[:, 1] for w in windows.values()]))
        meta = {"sky_thresholds": list(thr), "example_windows": ex_w.tolist(), "n_days": n_days,
                "test_day_min": int(test_days.min()), "test_day_max": int(test_days.max()),
                "windows": {k: int(len(v)) for k, v in windows.items()}, "config": dict(C.BENCHMARK),
                "example_labels": ["seen, overcast", "seen, mixed", "seen, clear", "holdout, mixed"],
                "example_ss_id": [int(data.systems["ss_id"].iloc[s]) for s in ex_w[:, 0]],
                "example_origin": [str(t) for t in data.origin_times(ex_w[:, 1])]}
        save_json(meta, meta_p)
    log.info("Run %s | window: %s | ambang kecerahan %.3f / %.3f", run_name,
             {k: len(v) for k, v in windows.items()}, *thr)
    d0, nd = meta["test_day_min"], meta["test_day_max"] - meta["test_day_min"] + 1
    S, T = len(data.systems), data.T
    accs = {}
    for name in (run_name, "persistence"):
        accs[name] = {"day": _Acc((2, nd)), "hour": _Acc((2, T)), "sky": _Acc((2, 3)), "sys": _Acc((S,))}
    for si, split in enumerate(SPLITS):
        w = windows[split]
        for r in predict_batches(model, data, w, qhat):
            b = data.batch(r["w"])
            k = clearness(b)
            sky = np.digitize(k, thr)                                   # 0, 1, 2
            for name, st in ((run_name, _point_stats(r, alpha, quantiles)),
                             ("persistence", _persistence_record(r, alpha, quantiles))):
                a = accs[name]
                nwin = st["n"].shape[0]
                day = r["w"][:, 1] - d0
                a["day"].add((np.full(nwin, si), day), **{k_: v.sum(1) for k_, v in st.items()})
                a["sky"].add((np.full(nwin, si), sky), **{k_: v.sum(1) for k_, v in st.items()})
                a["sys"].add(r["w"][:, 0], **{k_: v.sum(1) for k_, v in st.items()})
                for k_, v in st.items():
                    a["hour"].s[k_][si] += v.sum(0)
        log.info("  %s selesai (%d window)", split, len(w))
    ex = next(predict_batches(model, data, ex_w, qhat, bs=len(ex_w)))
    for name, a in accs.items():
        if name == "persistence" and (out / "persistence.npz").exists():
            continue
        arrays = {f"{g}_{k_}": v for g, acc in a.items() for k_, v in acc.s.items()}
        if name == run_name:
            arrays.update({f"ex_{k_}": np.asarray(ex[k_]) for k_ in ("med", "lo", "hi", "y", "valid", "m", "x", "kwp")})
            if ex.get("e") is not None:
                arrays["ex_e"] = ex["e"]
        np.savez_compressed(out / f"{name}.npz", **arrays)
    s = accs[run_name]["day"].s
    for si, split in enumerate(SPLITS):
        n = s["n"][si].sum()
        log.info("  %s: MAE %.4f cf | PICP %.3f | MPIW %.4f cf | Winkler %.4f", split, s["ae"][si].sum() / n,
                 s["cov"][si].sum() / n, s["wid"][si].sum() / n, s["wink"][si].sum() / n)
    log.info("Disimpan: %s", out / f"{run_name}.npz")
