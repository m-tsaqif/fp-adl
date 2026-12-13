"""Langkah 3: target PV 30-menit -> capacity factor per jam + QC + pengisian celah untuk input.

Konversi: energi 30 menit (Wh) pada timestamp t mencakup (t-30 menit, t]. Jam k = (k h, (k+1) h]
terdiri dari timestamp k h + 30 menit dan (k+1) h. Energi per jam (Wh) = jumlah dua nilai = daya
rata-rata (W). cf = W / (kWp * 1000). Jam dengan salah satu setengah-jam hilang -> NaN.

QC (dalam cf):
  * -tol <= cf < 0 -> 0 ; cf < -tol -> NaN ; cf > cf_max -> NaN
  * malam (mask siang = 0): cf <= night_max -> 0 ; cf > night_max -> NaN
  * periode di bad_data.csv -> NaN
  * outage harian: potensi clear-sky besar tetapi energi hampir nol -> seluruh hari NaN
Output: target_cf.npy (NaN = hilang), target_cf_filled.npy (untuk input), target_missing.npy
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import config as C
from pipelines.common import paths as P
from pipelines.common.logging_utils import log
from pipelines.common.timegrid import make_grid
from pipelines.common.utils import save_json

OUTPUTS = [P.TARGET_RAW, P.TARGET_FILLED, P.TARGET_MISSING, "qc_target.json"]


def _month_files() -> list[str]:
    files = sorted(glob.glob(str(C.RAW_DIR / "target" / "pv_30min" / "year=*" / "month=*" / "data.parquet")))
    if not files:
        raise SystemExit(f"Tidak ada file target di {C.RAW_DIR / 'target' / 'pv_30min'}")
    return files


def _read_month(path: str, ss_ids: pa.Array, base_s: int):
    t = pq.read_table(path, columns=["ss_id", "datetime_GMT", "generation_Wh"])
    t = t.filter(pc.is_in(pc.cast(t["ss_id"], pa.int64()), value_set=ss_ids))
    ss = t["ss_id"].to_numpy().astype(np.int64)
    ts = pc.cast(t["datetime_GMT"], pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy()
    wh = t["generation_Wh"].to_numpy().astype(np.float64)
    rel = ts - base_s
    ok = (rel % 1800 == 0) & (rel > 0)
    j = rel // 1800 - 1                     # indeks setengah-jam (0 = (00:00, 00:30])
    return ss[ok], j[ok], wh[ok], int((~ok).sum())


def _fill_row(x: np.ndarray, short: int, days_back: int) -> np.ndarray:
    """Isi NaN satu deret: interpolasi celah pendek, lalu nilai hari-hari sebelumnya, lalu 0."""
    isn = np.isnan(x)
    if not isn.any():
        return x
    x = x.copy()
    K = len(x)
    d = np.diff(np.concatenate(([0], isn.view(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    lens = ends - starts
    sel = (lens <= short) & (starts > 0) & (ends < K)
    if sel.any():
        pos = np.concatenate([np.arange(s, e) for s, e in zip(starts[sel], ends[sel])])
        good = np.flatnonzero(~isn)
        x[pos] = np.interp(pos, good, x[good])
    for b in range(1, days_back + 1):
        m = np.isnan(x)
        m[: 24 * b] = False
        if not m.any():
            break
        idx = np.flatnonzero(m)
        x[idx] = x[idx - 24 * b]
    x[np.isnan(x)] = 0.0
    return x


def run() -> None:
    pp = C.PREPROCESS
    grid = make_grid()
    K = grid.n_hours
    out = P.pre_data()
    sysdf = pd.read_parquet(out / P.SYSTEMS)
    S = len(sysdf)
    ss_ids = sysdf["ss_id"].to_numpy().astype(np.int64)
    lut = np.full(int(ss_ids.max()) + 1, -1, dtype=np.int64)
    lut[ss_ids] = sysdf["sys_idx"].to_numpy()
    kwp = sysdf["kWp"].to_numpy().astype(np.float64)
    pidx = sysdf["point_idx"].to_numpy()
    daylight = np.load(out / P.DAYLIGHT, mmap_mode="r")
    solar = np.load(out / P.SOLAR, mmap_mode="r")
    base_s = int(grid.base.timestamp())

    raw = np.lib.format.open_memmap(out / P.TARGET_RAW, mode="w+", dtype=np.float32, shape=(S, K))
    raw[:] = np.nan
    qc = {"rows_read": 0, "rows_off_grid": 0, "hours_with_data": 0, "neg_to_zero": 0, "neg_to_nan": 0,
          "above_max_to_nan": 0, "night_to_zero": 0, "night_to_nan": 0, "bad_data_hours": 0,
          "outage_days": 0, "night_energy_pos": 0.0, "total_energy_pos": 0.0}
    value_set = pa.array(ss_ids)
    carry = None            # (k, halves[S, 2]) jam terakhir bulan sebelumnya yang mungkin belum lengkap

    files = _month_files()
    for fi, path in enumerate(files):
        ss, j, wh, off = _read_month(path, value_set, base_s)
        qc["rows_read"] += len(ss)
        qc["rows_off_grid"] += off
        k = j // 2
        inside = (k >= 0) & (k < K)
        ss, j, wh, k = ss[inside], j[inside], wh[inside], k[inside]
        if len(k) == 0:
            continue
        k0, k1 = int(k.min()), int(k.max())
        half = np.full((S, k1 - k0 + 1, 2), np.nan, dtype=np.float64)
        half[lut[ss], k - k0, j % 2] = wh
        if carry is not None and k0 <= carry[0] <= k1:
            c = half[:, carry[0] - k0, :]
            half[:, carry[0] - k0, :] = np.where(np.isnan(c), carry[1], c)
        elif carry is not None:
            half_c = carry[1]
            _write_hours(raw, half_c[:, None, :], carry[0], kwp, pidx, daylight, qc, pp)
        last = fi == len(files) - 1
        n_write = half.shape[1] if last else half.shape[1] - 1
        _write_hours(raw, half[:, :n_write], k0, kwp, pidx, daylight, qc, pp)
        carry = None if last else (k1, half[:, -1, :].copy())
        log.info("[%d/%d] %s: %d baris", fi + 1, len(files), path.split("year=")[1].replace("\\", "/"), len(ss))

    _apply_bad_data(raw, sysdf, lut, grid, qc)
    _outage_and_fill(raw, out, pidx, solar, daylight, qc, pp, grid)
    qc["night_energy_fraction_raw"] = qc["night_energy_pos"] / max(qc["total_energy_pos"], 1e-9)
    save_json(qc, P.pre_reports() / "qc_target.json")
    save_json(qc, out / "qc_target.json")
    log.info("QC target: %s", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in qc.items()})


def _write_hours(raw, half, k0, kwp, pidx, daylight, qc, pp):
    """Gabungkan setengah-jam -> cf per jam, terapkan QC per-jam, tulis ke memmap."""
    n = half.shape[1]
    cf = (half[:, :, 0] + half[:, :, 1]) / (kwp[:, None] * 1000.0)
    has = ~np.isnan(cf)
    qc["hours_with_data"] += int(has.sum())
    night = np.asarray(daylight[:, k0:k0 + n])[pidx] == 0
    pos = np.where(has & (cf > 0), cf, 0.0)
    qc["night_energy_pos"] += float(pos[night].sum())
    qc["total_energy_pos"] += float(pos.sum())
    tol, cmax, nmax = pp["neg_tolerance_cf"], pp["cf_max"], pp["night_max_cf"]
    m = has & (cf < 0) & (cf >= -tol); qc["neg_to_zero"] += int(m.sum()); cf[m] = 0.0
    m = has & (cf < -tol); qc["neg_to_nan"] += int(m.sum()); cf[m] = np.nan
    m = cf > cmax; qc["above_max_to_nan"] += int(m.sum()); cf[m] = np.nan
    m = night & (cf > nmax); qc["night_to_nan"] += int(m.sum()); cf[m] = np.nan
    m = night & (cf > 0) & (cf <= nmax); qc["night_to_zero"] += int(m.sum()); cf[m] = 0.0
    raw[:, k0:k0 + n] = cf.astype(np.float32)


def _apply_bad_data(raw, sysdf, lut, grid, qc):
    path = C.RAW_DIR / "metadata" / "source" / "bad_data.csv"
    if not path.exists():
        log.warning("bad_data.csv tidak ditemukan; dilewati")
        return
    bd = pd.read_csv(path)
    K = grid.n_hours
    end_grid = grid.base + pd.Timedelta(hours=K)
    for _, r in bd.iterrows():
        sid = int(r["ss_id"])
        if sid >= len(lut) or lut[sid] < 0:
            continue
        s = pd.Timestamp(r["start_datetime_GMT"])
        e = pd.Timestamp(r["end_datetime_GMT"]) if pd.notna(r["end_datetime_GMT"]) else end_grid
        if s.tz is None:
            s = s.tz_localize("UTC")
        if e.tz is None:
            e = e.tz_localize("UTC")
        k_lo = int(np.floor((s - grid.base) / pd.Timedelta(hours=1)))
        k_hi = int(np.ceil((e - grid.base) / pd.Timedelta(hours=1)))
        if e == s:
            k_hi = k_lo + 1
        k_lo, k_hi = max(k_lo, 0), min(k_hi, K)
        if k_hi > k_lo:
            raw[lut[sid], k_lo:k_hi] = np.nan
            qc["bad_data_hours"] += k_hi - k_lo
    log.info("bad_data.csv diterapkan: %d jam ditandai NaN", qc["bad_data_hours"])


def _outage_and_fill(raw, out, pidx, solar, daylight, qc, pp, grid):
    S, K = raw.shape
    nd = grid.n_days
    filled = np.lib.format.open_memmap(out / P.TARGET_FILLED, mode="w+", dtype=np.float32, shape=(S, K))
    miss = np.lib.format.open_memmap(out / P.TARGET_MISSING, mode="w+", dtype=np.uint8, shape=(S, K))
    step = pp["chunk_systems"]
    cs_all = np.ascontiguousarray(solar[:, :, 1])          # [P, K] GHI_cs / 1000
    dl_all = np.asarray(daylight[:]).astype(bool)          # [P, K]
    n_missing = 0
    for i in range(0, S, step):
        j = min(S, i + step)
        x = np.asarray(raw[i:j], dtype=np.float32).copy()
        p = pidx[i:j]
        cs = cs_all[p]
        dl = dl_all[p]
        xd = x.reshape(j - i, nd, 24)
        csd = cs.reshape(j - i, nd, 24)
        dld = dl.reshape(j - i, nd, 24)
        e_day = np.nansum(xd, axis=2)
        p_day = csd.sum(axis=2)
        n_obs = (~np.isnan(xd) & dld).sum(axis=2)
        n_dl = dld.sum(axis=2)
        out_day = (p_day >= pp["outage_min_clearsky_cf"]) & (e_day < pp["outage_max_ratio"] * p_day) \
            & (n_obs >= 0.5 * np.maximum(n_dl, 1))
        qc["outage_days"] += int(out_day.sum())
        xd[out_day] = np.nan
        x = xd.reshape(j - i, K)
        raw[i:j] = x
        isn = np.isnan(x)
        miss[i:j] = isn.astype(np.uint8)
        n_missing += int(isn.sum())
        f = np.empty_like(x)
        for r in range(j - i):
            f[r] = _fill_row(x[r].astype(np.float64), pp["fill_short_gap_hours"], pp["fill_days_back"])
        filled[i:j] = f
        log.info("QC outage + pengisian: sistem %d-%d / %d", i, j, S)
    raw.flush(); filled.flush(); miss.flush()
    qc["missing_fraction_final"] = n_missing / float(S * K)
