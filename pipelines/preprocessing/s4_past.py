"""Langkah 4: past exogenous ECMWF IFS -> array [P, K, E] per titik grid (satuan asli).

Turunan: wind_speed_10m = sqrt(u^2 + v^2). Radiasi = rata-rata (t-1, t]; variabel lain sesaat pada t.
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
from pipelines.common.timegrid import hour_index, make_grid
from pipelines.common.utils import save_json

OUTPUTS = [P.PAST]
DERIVED = {"wind_speed_10m": ("wind_u_component_10m", "wind_v_component_10m")}


def _raw_columns(names: list[str]) -> list[str]:
    cols = []
    for n in names:
        cols.extend(DERIVED.get(n, (n,)))
    return list(dict.fromkeys(cols))


def run() -> None:
    grid = make_grid()
    K = grid.n_hours
    out = P.pre_data()
    pts = pd.read_parquet(out / P.POINTS)
    names = C.PREPROCESS["past_vars"]
    E = len(names)
    lut = pd.Series(pts["point_idx"].to_numpy(), index=pts["past_point_id"].to_numpy())
    arr = np.lib.format.open_memmap(out / P.PAST, mode="w+", dtype=np.float32, shape=(len(pts), K, E))
    arr[:] = np.nan
    files = sorted(glob.glob(str(C.RAW_DIR / "exogenous" / "past_ecmwf_ifs" / "year=*" / "month=*" / "data.parquet")))
    if not files:
        raise SystemExit("Tidak ada file past exogenous (exogenous/past_ecmwf_ifs).")
    raw_cols = _raw_columns(names)
    wanted = pa.array(lut.index.to_numpy().astype(np.int64))
    for fi, path in enumerate(files):
        t = pq.read_table(path, columns=["past_point_id", "time"] + raw_cols)
        t = t.filter(pc.is_in(pc.cast(t["past_point_id"], pa.int64()), value_set=wanted))
        df = t.to_pandas()
        k = hour_index(df["time"], grid.base)
        ok = (k >= 0) & (k < K)
        df, k = df[ok], k[ok]
        p = lut.loc[df["past_point_id"].to_numpy()].to_numpy()
        vals = np.empty((len(df), E), dtype=np.float32)
        for e, n in enumerate(names):
            if n in DERIVED:
                u, v = DERIVED[n]
                vals[:, e] = np.hypot(df[u].to_numpy(np.float32), df[v].to_numpy(np.float32))
            else:
                vals[:, e] = df[n].to_numpy(np.float32)
        arr[p, k, :] = vals
        log.info("[%d/%d] %s: %d baris", fi + 1, len(files), path.split("year=")[1].replace("\\", "/"), len(df))
    arr.flush()
    # pelaporan dan pengisian NaN (seharusnya sangat sedikit)
    nan_frac, filled = {}, 0
    for e, n in enumerate(names):
        x = np.asarray(arr[:, :, e])
        m = np.isnan(x)
        nan_frac[n] = float(m.mean())
        if m.any():
            df = pd.DataFrame(x.T).interpolate(limit_direction="both", axis=0)
            arr[:, :, e] = df.to_numpy(np.float32).T
            filled += int(m.sum())
    arr.flush()
    save_json({"nan_fraction_before_fill": nan_frac, "values_filled": filled, "variables": names},
              P.pre_reports() / "qc_past.json")
    log.info("Past exogenous: %s, NaN sebelum diisi: %s", arr.shape,
             {k: round(v, 5) for k, v in nan_frac.items()})
