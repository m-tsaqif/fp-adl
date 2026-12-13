"""Langkah 5 (finalize): ringkasan cakupan, MANIFEST.json, dan kartu data README.md.

Tidak mengubah nilai data. Hanya menambahkan kolom informasi cakupan target ke systems.parquet
(target_n_obs, target_first_obs, target_last_obs) dan menulis laporan di reports/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

import config as C
from ..common import layout as L
from ..common.log import log
from .datacard import render_datacard


def _schema(path: Path) -> list[tuple[str, str]]:
    return [(f.name, str(f.type)) for f in pq.read_schema(path)]


def target_coverage(res: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    k = C.UKPV
    per_sys, per_month = [], []
    for m in L.months():
        f = L.target_file(res, m)
        if not f.exists():
            continue
        cols = pq.read_schema(f).names
        if any(c not in cols for c in (k["data_id"], k["data_time"], k["data_value"])):
            log.warning("Kolom target %s tidak sesuai config.UKPV (tersedia: %s); cakupan target dilewati",
                        f, cols)
            return pd.DataFrame(), pd.DataFrame()
        t = pq.read_table(f, columns=[k["data_id"], k["data_time"], k["data_value"]])
        g = t.group_by(k["data_id"]).aggregate([
            (k["data_id"], "count"), (k["data_value"], "count"),
            (k["data_time"], "min"), (k["data_time"], "max")])
        per_sys.append(g.to_pandas())
        per_month.append(dict(month=m.tag, rows=t.num_rows, systems=g.num_rows,
                              value_null_pct=round(100 * t[k["data_value"]].null_count / max(t.num_rows, 1), 3)))
    if not per_sys:
        return pd.DataFrame(), pd.DataFrame()
    s = pd.concat(per_sys)
    s.columns = [k["data_id"], "rows", "target_n_obs", "first", "last"]
    s = s.groupby(k["data_id"]).agg(target_n_rows=("rows", "sum"), target_n_obs=("target_n_obs", "sum"),
                                    target_first_obs=("first", "min"), target_last_obs=("last", "max"))
    return s.reset_index(), pd.DataFrame(per_month)


def exo_coverage(kind: str, variables: list[str]) -> pd.DataFrame:
    rows = []
    for m in L.months():
        f = L.past_file(m) if kind == "past" else L.future_file(m)
        if not f.exists():
            rows.append(dict(month=m.tag, present=False))
            continue
        t = pq.read_table(f, columns=variables + (["init_time"] if kind == "future" else []))
        r = dict(month=m.tag, present=True, rows=t.num_rows)
        if kind == "future":
            r["runs"] = len(pc.unique(t["init_time"]))
        for v in variables:
            r[f"{v}_nan_pct"] = round(100 * (t[v].null_count + int(pc.sum(pc.is_nan(t[v])).as_py() or 0))
                                      / max(t.num_rows, 1), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def manifest(versions: dict) -> dict:
    files = []
    for p in sorted(L.ROOT.rglob("*")):
        if not p.is_file() or p.suffix == ".tmp" or p.name == L.MANIFEST.name:
            continue
        e = {"path": p.relative_to(L.ROOT).as_posix(), "bytes": p.stat().st_size}
        if p.suffix == ".parquet":
            e["rows"] = pq.ParquetFile(p).metadata.num_rows
        files.append(e)
    expected = {
        "target": [L.target_file(r, m).relative_to(L.ROOT).as_posix()
                   for r in C.UKPV["resolutions"] for m in L.months()],
        "past": [L.past_file(m).relative_to(L.ROOT).as_posix() for m in L.months()],
        "future": [L.future_file(m).relative_to(L.ROOT).as_posix() for m in L.months()],
    }
    have = {f["path"] for f in files}
    return {
        "dataset": "uk_pv_with_exogenous",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "period": {"start": C.PERIOD_START, "end_inclusive": C.PERIOD_END},
        "sources": versions,
        "config": {"uk_bbox": C.UK_BBOX, "past_variables": C.PAST["variables"],
                   "future_variables": C.FUTURE["variables"], "future_init_hours": C.FUTURE["init_hours"],
                   "future_max_lead_hours": C.FUTURE["max_lead_hours"],
                   "target_resolutions": C.UKPV["resolutions"]},
        "missing_files": {k: [p for p in v if p not in have] for k, v in expected.items()},
        "total_bytes": sum(f["bytes"] for f in files),
        "files": files,
    }


def run() -> None:
    L.REPORTS.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    if L.SYSTEMS.exists():
        systems = pd.read_parquet(L.SYSTEMS)
        systems = systems.drop(columns=[c for c in systems.columns if c.startswith("target_")])
        res = C.UKPV["resolutions"][0]
        cov_sys, cov_month = target_coverage(res)
        if len(cov_sys):
            cov_month.to_csv(L.REPORTS / f"target_{L.RES_DIR[res]}_by_month.csv", index=False)
            systems = systems.merge(cov_sys, on=C.UKPV["meta_id"], how="left")
            systems["target_n_obs"] = systems["target_n_obs"].fillna(0).astype("int64")
            systems["target_n_rows"] = systems["target_n_rows"].fillna(0).astype("int64")
            L.write_parquet(systems, L.SYSTEMS)
            systems.to_csv(L.SYSTEMS.with_suffix(".csv"), index=False)
            stats["systems_with_data"] = int((systems.target_n_obs > 0).sum())
            stats["target_obs"] = int(systems.target_n_obs.sum())
        stats["systems"] = len(systems)
        log.info("Sistem: %d (dengan data target di periode: %s)", len(systems), stats.get("systems_with_data"))
    for kind, variables in (("past", C.PAST["variables"]), ("future", C.FUTURE["variables"])):
        cov = exo_coverage(kind, variables)
        cov.to_csv(L.REPORTS / f"{kind}_by_month.csv", index=False)
        stats[f"{kind}_months_present"] = int(cov.present.sum())
        log.info("%s: %d/%d bulan ada", kind, int(cov.present.sum()), len(cov))

    versions = {
        "uk_pv": {"repo": f"https://huggingface.co/datasets/{C.UKPV['repo_id']}",
                  "revision": C.UKPV["revision"], "license": "CC-BY-4.0"},
        "past": {"name": "ECMWF IFS 9 km via Open-Meteo Open Data", "url": C.PAST["base_url"],
                 "license": "CC-BY-4.0"},
        "future": {"name": "NOAA GFS forecast 0.25 deg via dynamical.org", "url": C.FUTURE["zarr_url"],
                   "license": "CC-BY-4.0"},
    }
    try:
        import xarray as xr
        versions["future"]["dataset_version"] = str(
            xr.open_zarr(C.FUTURE["zarr_url"], chunks=None).attrs.get("dataset_version"))
    except Exception as e:  # informasi saja
        log.warning("Versi dataset GFS tidak terbaca: %s", e)

    man = manifest(versions)
    L.MANIFEST.write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    missing = {k: len(v) for k, v in man["missing_files"].items()}
    log.info("MANIFEST.json: %d file, %.2f GB, file hilang: %s", len(man["files"]),
             man["total_bytes"] / 1e9, missing)

    schemas = {}
    for name, path in [("systems", L.SYSTEMS), ("past_grid_points", L.PAST_POINTS),
                       ("future_grid_cells", L.FUTURE_CELLS)]:
        if path.exists():
            schemas[name] = _schema(path)
    for name, fn in [("target", lambda m: L.target_file(C.UKPV["resolutions"][0], m)),
                     ("past", L.past_file), ("future", L.future_file)]:
        f = next((fn(m) for m in L.months() if fn(m).exists()), None)
        if f is not None:
            schemas[name] = _schema(f)
    L.README.write_text(render_datacard(man, stats, schemas), encoding="utf-8")
    log.info("Kartu data: %s", L.README)
