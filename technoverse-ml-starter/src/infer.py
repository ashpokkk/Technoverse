"""Inference: run the saved models on any folder in the data/test layout.

Windows are independent (7 history days + 1 target day, 8 days apart), so the grid is built
per window. Building one continuous grid would let a lag reach across a window boundary into
a different week.
"""
from __future__ import annotations

import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models                                  # noqa: E402
from models import A_FEATS, B_FEATS, CATS      # noqa: E402
from pipeline import load_folder               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "feeder24")
MODELS = os.path.join(HERE, "..", "models")


def _feeder_frame(data):
    return pd.DataFrame(data["feeders"]).assign(
        critical=lambda d: d["critical"].astype(int),
        capacity_mw=lambda d: d["capacity_mw"].astype(float),
        transformer_age_years=lambda d: d["transformer_age_years"].astype(float),
        priority_weight=lambda d: d["priority_weight"].astype(float))


def _window_frames(data, wid, target_dates=()):
    m = pd.DataFrame([r for r in data["meter"] if str(r.get("window_id", "")) == str(wid)])
    m["ts"] = pd.to_datetime(m["ts"]) + pd.Timedelta(hours=5)
    m[["load", "voltage_kv"]] = m[["load", "voltage_kv"]].apply(pd.to_numeric, errors="coerce")
    m.loc[m["load"] > 50, "load"] = np.nan            # same scale guard as training

    # the target day has no meter rows, but the grid must span it or there is nothing to
    # predict on: append empty hours so lags can be computed forward from the history
    pad = [{"window_id": str(wid), "feeder_id": f, "ts": d + pd.Timedelta(hours=h),
            "load": np.nan, "voltage_kv": np.nan}
           for d in target_dates for f in m["feeder_id"].unique() for h in range(24)]
    if pad:
        m = pd.concat([m, pd.DataFrame(pad)], ignore_index=True)

    w = pd.DataFrame([r for r in data["weather"] if str(r.get("window_id", "")) == str(wid)])
    if len(w):
        w["ts"] = pd.to_datetime(w["ts_local"])
        for c in ("temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"):
            if c in w.columns:
                w[c] = pd.to_numeric(w[c], errors="coerce")
    trips = pd.DataFrame([r for r in data["trip"] if str(r.get("window_id", "")) == str(wid)])
    if len(trips):
        trips["t0"] = pd.to_datetime(trips["trip_time"]) + pd.Timedelta(hours=5)
    else:
        trips["t0"] = pd.Series(dtype="datetime64[ns]")
    return m, w, trips


def predict_folder(folder):
    data = load_folder(folder)
    ma = joblib.load(os.path.join(MODELS, "model_a_v1.pkl"))
    mb = joblib.load(os.path.join(MODELS, "model_b_v1.pkl"))
    meta = pd.read_json(os.path.join(MODELS, "model_meta.json"), typ="series")
    cutoff = float(meta["task_a"]["cutoff"])

    f = _feeder_frame(data)
    cal = pd.read_csv(os.path.join(DATA, "calendar.csv"))
    cal["date"] = pd.to_datetime(cal["date"])
    cal["is_holiday"] = cal["is_holiday"].astype(int)
    cal["ramadan"] = cal["ramadan"].astype(int)

    rows_a = pd.DataFrame(data["task_a_rows"])
    rows_b = pd.DataFrame(data["task_b_rows"])
    out_a, out_b = {}, {}

    for wid in sorted(rows_b["window_id"].unique(), key=lambda x: int(x)):
        tdates = sorted(pd.to_datetime(rows_b.loc[rows_b["window_id"] == wid, "date"]).unique())
        m, w, trips = _window_frames(data, wid, tdates)
        if not len(m):
            continue
        grid = models.build_grid(m, f, w, cal)

        # ---- Task B: demand
        rb = rows_b[rows_b["window_id"] == wid].copy()
        rb["ts"] = pd.to_datetime(rb["date"]) + pd.to_timedelta(rb["hour"].astype(int), unit="h")
        rb = rb.drop(columns=[c for c in ("date", "hour") if c in rb.columns])   # avoid _x/_y suffixes
        jb = rb.merge(grid[["feeder_id", "ts"] + B_FEATS], on=["feeder_id", "ts"], how="left")
        jb[B_FEATS] = jb[B_FEATS].apply(pd.to_numeric, errors="coerce")
        for c in CATS:
            jb[c] = jb[c].astype("category").cat.set_categories(
                grid[c].astype("category").cat.categories)
        # no dropna: LightGBM handles missing values natively, and dropping rows here would
        # silently lose competition rows (the submission must cover every row_id)
        pred = mb.predict(jb[B_FEATS]) if len(jb) else []
        for rid, p in zip(jb["row_id"], pred):
            out_b[rid] = max(float(p), 0.0)

        # ---- Task A: trip risk
        ra = rows_a[rows_a["window_id"] == wid].copy()
        lab = ra[["row_id", "feeder_id", "date", "block"]].copy()
        lab["trip"] = 0
        lab["date"] = pd.to_datetime(lab["date"])
        lab["block"] = lab["block"].astype(int)
        fa = models.build_a(grid, f, trips, lab)
        fa = fa.merge(cal, on="date", how="left")
        fa["is_holiday"] = fa["is_holiday"].fillna(0).astype(int)
        fa["ramadan"] = fa["ramadan"].fillna(0).astype(int)
        wk = w.copy()
        wk["ts"] = pd.to_datetime(wk["ts_local"])
        wk["block"] = wk["ts"].dt.hour // 6
        wk["date"] = wk["ts"].dt.normalize()
        wagg = (wk.groupby(["date", "block"]).agg(mean_temp=("temp_c", "mean"),
                                                  max_rain=("rain_mm", "max")).reset_index())
        fa = fa.merge(wagg, on=["date", "block"], how="left")
        fa["mean_temp"] = fa["mean_temp"].fillna(30.0)
        fa["max_rain"] = fa["max_rain"].fillna(0.0)
        for c in CATS:
            fa[c] = fa[c].astype("category").cat.set_categories(
                grid[c].astype("category").cat.categories)
        pa = ma.predict_proba(fa[A_FEATS])[:, 1] if len(fa) else []
        for rid, p in zip(fa["row_id"], pa):
            out_a[rid] = float(p)

    return out_a, out_b, cutoff
