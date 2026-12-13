"""Langkah 5: future-known GFS -> nilai ramalan per origin harian [Cc, D, T, Ef].

Untuk origin t0 hari d, dipakai run GFS terbaru dengan init_time <= t0 - jeda_ketersediaan
(tidak ada kebocoran informasi). Jika run itu tidak ada untuk suatu sel, mundur ke run sebelumnya
(maksimal gfs_max_fallback_runs). Lead untuk langkah horizon h: (t0 + h jam) - init_time.

Konversi per jam:
  * radiasi dan tutupan awan: rata-rata sejak reset 6-jaman -> nilai per jam (de-averaging)
      x_1h(h) = (h - h0) avg(h) - (h - 1 - h0) avg(h - 1),  h0 = 6 floor((h - 1) / 6)
  * presipitasi: kg m-2 s-1 (rata-rata sejak lead sebelumnya) x 3600 -> mm/jam
  * angin: sqrt(u^2 + v^2); suhu (degC) dan RH (%) apa adanya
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

OUTPUTS = [P.FUTURE, P.FUTURE_RANK]

RAW = ["downward_short_wave_radiation_flux_surface", "total_cloud_cover_atmosphere", "temperature_2m",
       "relative_humidity_2m", "wind_u_10m", "wind_v_10m", "precipitation_surface"]
AVERAGED_6H = ["downward_short_wave_radiation_flux_surface", "total_cloud_cover_atmosphere"]
N_LEAD = 49                     # lead 0..48 jam


def deaverage(avg: np.ndarray) -> np.ndarray:
    """avg[..., lead] (rata-rata sejak reset 6-jaman) -> nilai per jam. Lead 0 -> NaN."""
    out = np.full_like(avg, np.nan)
    for h in range(1, avg.shape[-1]):
        h0 = 6 * ((h - 1) // 6)
        a, b = h - h0, h - 1 - h0
        out[..., h] = a * avg[..., h] if b == 0 else a * avg[..., h] - b * avg[..., h - 1]
    return out


def convert(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Kolom mentah GFS [..., lead] -> variabel future_vars per jam (satuan fisik)."""
    sw = np.clip(deaverage(raw["downward_short_wave_radiation_flux_surface"]), 0, None)
    tcc = np.clip(deaverage(raw["total_cloud_cover_atmosphere"]), 0, 100)
    return {
        "gfs_shortwave_radiation": sw,
        "gfs_cloud_cover": tcc,
        "gfs_temperature_2m": raw["temperature_2m"],
        "gfs_relative_humidity_2m": np.clip(raw["relative_humidity_2m"], 0, 100),
        "gfs_wind_speed_10m": np.hypot(raw["wind_u_10m"], raw["wind_v_10m"]),
        "gfs_precipitation": np.clip(raw["precipitation_surface"] * 3600.0, 0, None),
    }


def month_cube(path: str, cell_lut: pd.Series, n_cells: int):
    """Baca satu file GFS bulanan -> (inits, dict var -> [Cc, n_init, 49]) untuk sel yang dipakai."""
    t = pq.read_table(path, columns=["future_cell_id", "init_time", "lead_hours"] + RAW)
    t = t.filter(pc.is_in(pc.cast(t["future_cell_id"], pa.int64()),
                          value_set=pa.array(cell_lut.index.to_numpy().astype(np.int64))))
    df = t.to_pandas()
    it = pd.DatetimeIndex(df["init_time"])
    it = it.tz_localize("UTC") if it.tz is None else it.tz_convert("UTC")
    inits = it.unique().sort_values()
    ci = cell_lut.loc[df["future_cell_id"].to_numpy()].to_numpy()
    ii = inits.get_indexer(it)
    li = df["lead_hours"].to_numpy().astype(np.int64)
    ok = (li >= 0) & (li < N_LEAD)
    raw = {}
    for v in RAW:
        cube = np.full((n_cells, len(inits), N_LEAD), np.nan, dtype=np.float32)
        cube[ci[ok], ii[ok], li[ok]] = df[v].to_numpy(np.float32)[ok]
        raw[v] = cube
    return inits, raw


def run() -> None:
    pp = C.PREPROCESS
    grid = make_grid()
    T = grid.horizon
    D = grid.n_days
    out = P.pre_data()
    cells = pd.read_parquet(out / P.CELLS)
    Cc = len(cells)
    names = pp["future_vars"]
    Ef = len(names)
    cell_lut = pd.Series(cells["cell_idx"].to_numpy(), index=cells["future_cell_id"].to_numpy())

    # run yang dibutuhkan setiap origin: init -> daftar (hari, peringkat, lead[T])
    delay = pd.Timedelta(hours=pp["gfs_availability_delay_h"])
    need: dict[int, list] = {}                    # kunci: init_time dalam detik epoch
    t0s = grid.origin_time(np.arange(D))
    for d, t0 in enumerate(t0s):
        latest = (t0 - delay).floor("6h")
        for r in range(pp["gfs_max_fallback_runs"] + 1):
            init = latest - pd.Timedelta(hours=6 * r)
            leads = ((t0 - init) / pd.Timedelta(hours=1)) + np.arange(1, T + 1)
            if leads.max() < N_LEAD:
                need.setdefault(int(init.timestamp()), []).append((d, r, leads.astype(np.int64)))

    fut = np.lib.format.open_memmap(out / P.FUTURE, mode="w+", dtype=np.float32, shape=(Cc, D, T, Ef))
    fut[:] = np.nan
    rank = np.full((Cc, D), 127, dtype=np.int8)
    files = sorted(glob.glob(str(C.RAW_DIR / "exogenous" / "future_gfs" / "init_year=*" / "init_month=*" / "data.parquet")))
    if not files:
        raise SystemExit("Tidak ada file future-known (exogenous/future_gfs).")
    for fi, path in enumerate(files):
        inits, raw = month_cube(path, cell_lut, Cc)
        conv = convert(raw)
        cube = np.stack([conv[n] for n in names], axis=-1)          # [Cc, n_init, 49, Ef]
        used = 0
        for ii, init in enumerate(inits):
            for d, r, leads in need.get(int(init.timestamp()), []):
                vals = cube[:, ii, leads, :]                          # [Cc, T, Ef]
                ok = ~np.isnan(vals).any(axis=(1, 2)) & (r < rank[:, d])
                if ok.any():
                    fut[np.flatnonzero(ok), d] = vals[ok]
                    rank[ok, d] = r
                    used += 1
        log.info("[%d/%d] %s: %d run, %d penugasan origin", fi + 1, len(files),
                 path.split("init_year=")[1].replace("\\", "/"), len(inits), used)
    fut.flush()
    rank[rank == 127] = -1
    np.save(out / P.FUTURE_RANK, rank)
    frac = {f"rank_{r}": float((rank == r).mean()) for r in range(-1, pp["gfs_max_fallback_runs"] + 1)}
    save_json({"run_rank_fraction": frac, "variables": names,
               "rule": f"init_time <= origin - {pp['gfs_availability_delay_h']} h"},
              P.pre_reports() / "qc_future.json")
    log.info("Future-known: %s. Fraksi (sel, hari) per run: %s", fut.shape,
             {k: round(v, 4) for k, v in frac.items()})
