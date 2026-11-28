"""Phase 3 — Task A and Task B models.

Two decisions everything rests on:
  1. Task B trains on UNCENSORED hours only. During a shed or a trip the meter reads ~0,
     which is not demand. The first hour back is inflated by the pick-up, so it goes too.
  2. Every feature is knowable before the target day: lags are >= 24h old, weather is the
     forecast, station supply is never a feature (it does not exist in training).

Validates on the 11 time-based windows from windows.py; fit is everything up to 2026-03-31.
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import read_dicts, to_local                      # noqa: E402
from sklearn.metrics import f1_score, mean_squared_error, r2_score, roc_auc_score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data", "feeder24")
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
CUT = pd.Timestamp("2026-04-01")
PKT = pd.Timedelta(hours=5)

CATS = ["category", "loss_band"]


# ------------------------------------------------------------------ loading
def load_frames():
    m = pd.read_csv(os.path.join(DATA, "train", "meter_readings.csv"))
    m["ts"] = pd.to_datetime(m["ts"]) + PKT
    m = m.dropna(subset=["ts"])
    # 7.8% of 2025 readings are scaled ~1000x (7 feeders, Feb-Oct 2025). Test is clean.
    # Leaving them in poisons the target and every lag built on it, so they are dropped.
    m.loc[m["load"] > 50, "load"] = np.nan

    w = pd.read_csv(os.path.join(DATA, "train", "weather.csv"))
    w["ts"] = pd.to_datetime(w["ts_local"])
    w = w.drop(columns=["ts_local", "source"])

    cal = pd.read_csv(os.path.join(DATA, "calendar.csv"))
    cal["date"] = pd.to_datetime(cal["date"])
    cal["is_holiday"] = cal["is_holiday"].astype(int)
    cal["ramadan"] = cal["ramadan"].astype(int)

    f = pd.read_csv(os.path.join(DATA, "feeders.csv"))
    f["critical"] = f["critical"].astype(int)
    f["commissioned"] = pd.to_datetime(f["commissioned"])

    trips = pd.read_csv(os.path.join(DATA, "train", "trip_log.csv"))
    trips["t0"] = pd.to_datetime(trips["trip_time"]) + PKT
    trips["t1"] = pd.to_datetime(trips["restored_time"]) + PKT

    shed = pd.read_csv(os.path.join(DATA, "train", "shedding_log.csv"), dayfirst=False)
    shed["d"] = pd.to_datetime(shed["date"], dayfirst=True)
    return m, w, cal, f, trips, shed


def censored_set(trips, shed):
    """(feeder_id, hourly ts) that must NOT be used as a demand target."""
    bad = set()
    for r in shed.itertuples():
        try:
            start = r.d + pd.to_timedelta(str(r.start_time) + ":00")
            end = r.d + pd.to_timedelta(str(r.end_time) + ":00")
        except Exception:
            continue
        if end <= start:
            end += pd.Timedelta(hours=1)
        t = start.floor("h")
        while t < end:
            bad.add((r.feeder_id, t))
            t += pd.Timedelta(hours=1)
    for r in trips.itertuples():
        if pd.isna(r.t0):
            continue
        t = r.t0.floor("h")
        end = (r.t1 if pd.notna(r.t1) else r.t0 + pd.Timedelta(hours=1))
        while t <= end:
            bad.add((r.feeder_id, t))
            t += pd.Timedelta(hours=1)
    return bad


def build_grid(m, f, w, cal):
    """One hourly row per feeder per hour, with lags that are all >= 24h old."""
    feeders = sorted(m["feeder_id"].unique())
    full = pd.date_range(m["ts"].min(), m["ts"].max(), freq="h")
    idx = pd.MultiIndex.from_product([feeders, full], names=["feeder_id", "ts"])
    # ~2.3k feeder-hours appear twice (meter swaps); average them before building the grid
    m2 = (m.groupby(["feeder_id", "ts"], as_index=True)[["load", "voltage_kv"]]
          .mean())
    s = pd.to_numeric(m2["load"], errors="coerce").reindex(idx)
    v = pd.to_numeric(m2["voltage_kv"], errors="coerce").reindex(idx)

    df = pd.DataFrame({"load": s, "voltage": v})
    g = df.groupby(level=0)
    for k in range(1, 8):
        df[f"lag{k}d"] = g["load"].shift(24 * k)
    lags = [f"lag{k}d" for k in range(1, 8)]
    df["lag_mean7"] = df[lags].mean(axis=1)
    df["lag_max7"] = df[lags].max(axis=1)
    df["lag_min7"] = df[lags].min(axis=1)
    df = df.reset_index()
    df["date"] = df["ts"].dt.normalize()
    df["hour"] = df["ts"].dt.hour
    df["weekday"] = df["ts"].dt.dayofweek
    df = df.merge(f[["feeder_id", "grid_station", "category", "critical", "capacity_mw",
                     "transformer_age_years", "loss_band", "priority_weight"]], on="feeder_id", how="left")
    # NOTE: this must use a LAG, never the current load -- load/capacity is the target in disguise
    df["lag_pct"] = df["lag1d"] / df["capacity_mw"]
    for c in CATS:
        df[c] = df[c].astype("category")
    df = df.merge(w, on="ts", how="left")
    df = df.merge(cal, on="date", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["ramadan"] = df["ramadan"].fillna(0).astype(int)
    return df


# ------------------------------------------------------------------ Task B
B_FEATS = ["hour", "weekday", "is_holiday", "ramadan", "temp_c", "humidity", "rain_mm",
           "wind_kmh", "cloud_pct", "critical", "capacity_mw", "transformer_age_years",
           "priority_weight", "category", "loss_band", "lag_pct",
           "lag1d", "lag2d", "lag3d", "lag7d", "lag_mean7", "lag_max7", "lag_min7"]


def train_b(grid, bad):
    key = list(zip(grid["feeder_id"], grid["ts"]))
    grid = grid.copy()
    grid["censored"] = [k in bad for k in key]
    train = grid[(grid["ts"] < CUT) & (~grid["censored"]) & grid["load"].notna()].copy()
    valid = grid[(grid["ts"] >= CUT) & (~grid["censored"]) & grid["load"].notna()].copy()
    train = train.dropna(subset=["lag_mean7"])
    valid = valid.dropna(subset=["lag_mean7"])
    for c in CATS:
        train[c] = train[c].astype("category")
        valid[c] = valid[c].astype("category")

    params = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=63,
                  min_child_samples=40, feature_fraction=0.85, n_estimators=900,
                  subsample=0.9, subsample_freq=1, random_state=42, verbose=-1)
    model = lgb.LGBMRegressor(**params)
    model.fit(train[B_FEATS], train["load"], categorical_feature=CATS)

    pred = model.predict(valid[B_FEATS])
    rmse = float(np.sqrt(mean_squared_error(valid["load"], pred)))
    r2 = float(r2_score(valid["load"], pred))

    per = []
    per_rows = []
    for d, grp in valid.groupby(valid["ts"].dt.normalize()):
        p = model.predict(grp[B_FEATS])
        r = float(np.sqrt(mean_squared_error(grp["load"], p)))
        per.append(r)
        per_rows.append((str(d.date()), r))
    samp = train.sample(min(20000, len(train)), random_state=0)
    rmse_tr = float(np.sqrt(mean_squared_error(samp["load"], model.predict(samp[B_FEATS]))))
    print(f"Task B  n_train={len(train):,}  n_val={len(valid):,}")
    print(f"        RMSE {rmse:.4f} MW   R2 {r2:.4f}   worst day {max(per):.4f}")
    print(f"        train RMSE {rmse_tr:.4f}  gap {rmse - rmse_tr:+.4f}")
    return model, {"rmse": rmse, "r2": r2, "worst": max(per), "n": len(valid),
                   "train_rmse": rmse_tr, "per_window": per_rows}, valid, pred


# ------------------------------------------------------------------ Task A
A_FEATS = ["block", "weekday", "is_holiday", "ramadan", "critical", "capacity_mw",
           "transformer_age_years", "priority_weight", "category", "loss_band",
           "mean_load", "max_load", "mean_voltage", "min_voltage",
           "trips_24h", "trips_7d", "trips_block_7d", "hours_since_trip", "mean_temp", "max_rain"]


def build_a(grid, f, trips, labels):
    daily = (grid.groupby(["feeder_id", grid["ts"].dt.normalize()])
             .agg(mean_load=("load", "mean"), max_load=("load", "max"),
                  mean_voltage=("voltage", "mean"), min_voltage=("voltage", "min"))
             .reset_index().rename(columns={"ts": "date"}))
    daily = daily.sort_values(["feeder_id", "date"])
    for c in ["mean_load", "max_load", "mean_voltage", "min_voltage"]:
        daily[c] = (daily.groupby("feeder_id")[c]
                    .transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean()))

    trips = trips.copy()
    trips["date"] = trips["t0"].dt.normalize()
    tcount = trips.groupby(["feeder_id", "date"]).size().rename("trips_this_day").reset_index()

    labels = labels.copy()
    labels["date"] = pd.to_datetime(labels["date"])
    out = labels.merge(daily, on=["feeder_id", "date"], how="left")
    out = out.merge(f[["feeder_id", "category", "critical", "capacity_mw",
                       "transformer_age_years", "loss_band", "priority_weight"]],
                    on="feeder_id", how="left")
    out["weekday"] = out["date"].dt.dayofweek

    # trips in the trailing windows, per feeder-day
    tset = trips.groupby("feeder_id")["t0"].apply(list).to_dict()
    t24, t7d, since = [], [], []
    for r in out.itertuples():
        ts = tset.get(r.feeder_id, [])
        end = pd.Timestamp(r.date)
        last24 = sum(1 for t in ts if end - pd.Timedelta(days=1) <= t < end)
        last7 = sum(1 for t in ts if end - pd.Timedelta(days=7) <= t < end)
        past = [t for t in ts if t < end]
        t24.append(last24); t7d.append(last7)
        since.append((end - max(past)).total_seconds() / 3600 if past else 999)
    out["trips_24h"], out["trips_7d"], out["hours_since_trip"] = t24, t7d, since

    # same-block recency: trips cluster, and "did this feeder trip in THIS block recently"
    # is the one signal the totals above cannot express
    tb = trips.assign(date=trips["t0"].dt.normalize(), block=(trips["t0"].dt.hour // 6))
    tb = tb.groupby(["feeder_id", "block", "date"]).size().rename("n").reset_index()
    # the rolling window must span the TRIP history as well as the target dates:
    # in inference `out` holds a single target day, so a range taken from `out` alone would
    # leave no look-back and this feature would silently be 0 at serving time
    span = pd.date_range(min(tb["date"].min(), out["date"].min()),
                         max(tb["date"].max(), out["date"].max()), freq="D")
    piv = (tb.pivot_table(index="date", columns=["feeder_id", "block"], values="n", aggfunc="sum")
           .reindex(span, fill_value=0)
           .fillna(0))
    roll = piv.rolling(7, min_periods=1).sum().shift(1).fillna(0).stack(["feeder_id", "block"])
    roll = roll.rename("trips_block_7d").reset_index().rename(columns={"level_0": "date"})
    out = out.merge(roll, on=["feeder_id", "block", "date"], how="left")
    out["trips_block_7d"] = out["trips_block_7d"].fillna(0)
    return out


def train_a(grid, f, trips, labels, cal, w):
    out = build_a(grid, f, trips, labels)
    cal2 = cal.rename(columns={"date": "date2"})
    out = out.merge(cal, on="date", how="left")
    out["is_holiday"] = out["is_holiday"].fillna(0).astype(int)
    out["ramadan"] = out["ramadan"].fillna(0).astype(int)

    # block-level weather: the four 6-hour blocks of the target day are forecast, same as test
    wk = w.copy()
    wk["block"] = wk["ts"].dt.hour // 6
    wk["date"] = wk["ts"].dt.normalize()
    wagg = (wk.groupby(["date", "block"]).agg(mean_temp=("temp_c", "mean"),
                                              max_rain=("rain_mm", "max")).reset_index())
    out = out.merge(wagg, on=["date", "block"], how="left")
    out["mean_temp"] = out["mean_temp"].fillna(out["mean_temp"].median())
    out["max_rain"] = out["max_rain"].fillna(0)

    tr = out[out["date"] < CUT].dropna(subset=["mean_load"]).copy()
    va = out[(out["date"] >= CUT)].dropna(subset=["mean_load"]).copy()
    for c in CATS:
        tr[c] = tr[c].astype("category")
        va[c] = va[c].astype("category")
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=60,
                  feature_fraction=0.8, n_estimators=600, subsample=0.9, subsample_freq=1,
                  scale_pos_weight=max(1, (len(tr) - tr["trip"].sum()) / max(1, tr["trip"].sum())),
                  random_state=42, verbose=-1)
    model = lgb.LGBMClassifier(**params)
    model.fit(tr[A_FEATS], tr["trip"], categorical_feature=CATS)

    p = model.predict_proba(va[A_FEATS])[:, 1]
    auc = float(roc_auc_score(va["trip"], p))
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.05):
        f1 = f1_score(va["trip"], (p >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    per = []
    per_rows = []
    for d, grp in va.groupby(va["date"]):
        try:
            a_day = roc_auc_score(grp["trip"], model.predict_proba(grp[A_FEATS])[:, 1])
            per.append(a_day)
            per_rows.append((str(d.date()), a_day))
        except ValueError:
            pass
    samp = tr.sample(min(20000, len(tr)), random_state=0)
    auc_tr = float(roc_auc_score(samp["trip"], model.predict_proba(samp[A_FEATS])[:, 1]))
    print(f"Task A  n_train={len(tr):,}  n_val={len(va):,}  pos_rate={tr['trip'].mean():.3f}")
    print(f"        ROC-AUC {auc:.4f}   F1 {best_f1:.4f} @ {best_t:.2f}   worst day {min(per):.4f}")
    print(f"        train AUC {auc_tr:.4f}  gap {auc - auc_tr:+.4f}")
    return model, {"auc": auc, "f1": best_f1, "cutoff": best_t, "worst": min(per),
                   "n": len(va), "train_auc": auc_tr, "per_window": per_rows}


def main():
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    print("loading ...")
    m, w, cal, f, trips, shed = load_frames()
    print(f"meter rows {len(m):,}   trips {len(trips):,}   shed {len(shed):,}")
    bad = censored_set(trips, shed)
    print(f"censored feeder-hours: {len(bad):,}  ({100*len(bad)/(40*len(m.ts.unique())):.1f}% of grid)")

    grid = build_grid(m, f, w, cal)
    labels = pd.read_csv(os.path.join(DATA, "train", "task_a_labels.csv"))

    mb, sb, _, _ = train_b(grid, bad)
    ma, sa = train_a(grid, f, trips, labels, cal, w)

    joblib.dump(mb, os.path.join(MODELS, "model_b_v1.pkl"))
    joblib.dump(ma, os.path.join(MODELS, "model_a_v1.pkl"))

    # per-window evidence for the Phase 3 gate: "beats the baseline on most individual windows"
    import csv as _csv
    base_a, base_b = 0.5845, 1.7294
    rows = []
    for d, v in sa["per_window"]:
        rows.append(("A", d, round(v, 4), base_a, 1 if v > base_a else 0))
    for d, v in sb["per_window"]:
        rows.append(("B", d, round(v, 4), base_b, 1 if v < base_b else 0))
    with open(os.path.join(RESULTS, "validation_by_window.csv"), "w", newline="") as fh:
        wtr = _csv.writer(fh)
        wtr.writerow(["task", "target_day", "model", "baseline", "beats_baseline"])
        wtr.writerows(rows)
    win_a = sum(r[4] for r in rows if r[0] == "A")
    win_b = sum(r[4] for r in rows if r[0] == "B")
    print(f"\nwindows beating baseline: A {win_a}/{len(sa['per_window'])}  B {win_b}/{len(sb['per_window'])}")
    meta = {"task_a": {**sa, "cutoff_chosen_on": "validation", "features": A_FEATS},
            "task_b": {**sb, "features": B_FEATS},
            "fitted_on": "<= 2026-03-31, uncensored hours only"}
    with open(os.path.join(MODELS, "model_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print("\n" + json.dumps(meta, indent=2)[:600])


if __name__ == "__main__":
    main()
