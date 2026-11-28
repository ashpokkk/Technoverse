"""Phase 2, items 2-3 — baselines scored on the time-based validation windows.

The baselines call the SAME functions the MVP calls (predict_a / predict_b from pipeline.py),
fed with only that window's 7 history days. So a validation number here measures exactly the
code that will run on the hidden windows.

Truth for Task B excludes censored hours: shed, tripped, and the first hour back (pick-up).
Scoring against raw load would reward a model for predicting the outage.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import predict_a, predict_b, read_dicts, to_local          # noqa: E402
from windows import HISTORY, build_windows, feeder_days                   # noqa: E402
from sklearn.metrics import f1_score, mean_squared_error, r2_score, roc_auc_score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "data", "feeder24", "train")
RESULTS = os.path.join(HERE, "..", "results")


def load_all():
    meter = read_dicts(os.path.join(TRAIN, "meter_readings.csv"))
    by_day = defaultdict(list)
    for r in meter:
        t = to_local(r["ts"])
        by_day[(r["feeder_id"], t.date())].append((t.hour, float(r["load"])))
    trips = read_dicts(os.path.join(TRAIN, "trip_log.csv"))
    trips_by_day = defaultdict(list)
    for r in trips:
        trips_by_day[to_local(r["trip_time"]).date()].append(r)
    return meter, by_day, trips, trips_by_day, read_dicts(os.path.join(TRAIN, "shedding_log.csv"))


def censored_hours(shed_rows, trip_rows, target):
    """Hours on `target` whose metered load is not the true demand."""
    bad = defaultdict(set)
    for r in shed_rows:
        try:
            d = datetime.strptime(r["date"].strip(), "%d/%m/%Y").date()
        except ValueError:
            continue
        if d != target:
            continue
        s = datetime.strptime(r["start_time"].strip(), "%H:%M")
        e = datetime.strptime(r["end_time"].strip(), "%H:%M")
        sh = s.hour + s.minute / 60
        eh = e.hour + e.minute / 60
        if eh <= sh:
            eh += 24
        for h in range(int(sh), min(math.ceil(eh), 24)):      # every hour the interval touches
            bad[r["feeder_id"]].add(h % 24)
    for r in trip_rows:
        t0 = to_local(r["trip_time"])
        t1 = to_local(r["restored_time"])
        if t0.date() != target:
            continue
        for h in range(t0.hour, min(t1.hour + 1, 24)):
            bad[r["feeder_id"]].add(h)
        bad[r["feeder_id"]].add(min(t1.hour + 1, 23))      # pick-up hour
    return bad


def main():
    print("loading training data ...")
    meter, by_day, trips, trips_by_day, shed_rows = load_all()
    feeders = [r["feeder_id"] for r in read_dicts(os.path.join(HERE, "..", "data", "feeder24", "feeders.csv"))]
    labels = {(r["feeder_id"], r["date"], int(r["block"])): int(r["trip"])
              for r in read_dicts(os.path.join(TRAIN, "task_a_labels.csv"))}

    days = feeder_days(TRAIN)
    wins = build_windows(days, cut=datetime(2026, 4, 1).date())

    folds = []
    for w in wins:
        target, hist = w["target"], w["history"]
        meter_h, trip_h = [], []
        for d in hist:
            for f in feeders:
                for hour, load in by_day.get((f, d), []):
                    meter_h.append({"window_id": "w", "feeder_id": f,
                                    "ts": (datetime.combine(d, datetime.min.time())
                                           + timedelta(hours=hour) - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"),
                                    "load": str(load)})
            trip_h.extend(trips_by_day.get(d, []))

        rows_a = [{"row_id": f"{f}-{b}", "window_id": "w", "feeder_id": f,
                   "date": target.isoformat(), "block": str(b), "complaints_24h": "0"}
                  for f in feeders for b in range(4)]
        rows_b = [{"row_id": f"{f}-{h}", "window_id": "w", "feeder_id": f,
                   "date": target.isoformat(), "hour": str(h)}
                  for f in feeders for h in range(24)]

        data = {"meter": meter_h, "trip": trip_h}
        pa = predict_a(rows_a, data)
        pb = predict_b(rows_b, data)
        folds.append({"window": w["window_id"], "target": target, "pa": pa, "pb": pb,
                      "rows_a": rows_a, "rows_b": rows_b,
                      "bad": censored_hours(shed_rows, trips_by_day.get(target, []), target)})

    # Task A: cut-off chosen on validation (all windows pooled), then scored
    y_all = [labels.get((r["feeder_id"], r["date"], int(r["block"])), 0)
             for fo in folds for r in fo["rows_a"]]
    p_all = [p for fo in folds for _, p, _ in fo["pa"]]
    auc = roc_auc_score(y_all, p_all)
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.05):
        f = f1_score(y_all, [1 if p >= t else 0 for p in p_all])
        if f > best_f1:
            best_t, best_f1 = float(t), f

    print(f"\nTask A baseline (trip rate):  ROC-AUC {auc:.4f}   F1 {best_f1:.4f} at cut-off {best_t:.2f}")

    per_win = []
    for fo in folds:
        y = [labels.get((r["feeder_id"], r["date"], int(r["block"])), 0) for r in fo["rows_a"]]
        p = [x[1] for x in fo["pa"]]
        f1 = f1_score(y, [1 if q >= best_t else 0 for q in p], zero_division=0)
        try:
            a = roc_auc_score(y, p)
        except ValueError:
            a = float("nan")
        per_win.append({"window": fo["window"], "target": str(fo["target"]), "auc": a, "f1": f1})

    # Task B: RMSE / R2 on uncensored hours only
    yb, pb = [], []
    for fo in folds:
        for r, (_, pred) in zip(fo["rows_b"], fo["pb"]):
            if int(r["hour"]) in fo["bad"].get(r["feeder_id"], ()):     # censored -> skip
                continue
            truth = dict(by_day.get((r["feeder_id"], fo["target"]), [])).get(int(r["hour"]))
            if truth is None:
                continue
            yb.append(truth); pb.append(pred)
    rmse = float(np.sqrt(mean_squared_error(yb, pb)))
    r2 = float(r2_score(yb, pb))
    print(f"Task B baseline (same hour last week):  RMSE {rmse:.4f} MW   R2 {r2:.4f}   n={len(yb)}")

    wb = []
    for fo in folds:
        ys, ps = [], []
        for r, (_, pred) in zip(fo["rows_b"], fo["pb"]):
            if int(r["hour"]) in fo["bad"].get(r["feeder_id"], ()):
                continue
            truth = dict(by_day.get((r["feeder_id"], fo["target"]), [])).get(int(r["hour"]))
            if truth is not None:
                ys.append(truth); ps.append(pred)
        if ys:
            wb.append({"window": fo["window"], "target": str(fo["target"]),
                       "rmse": float(np.sqrt(mean_squared_error(ys, ps))),
                       "r2": float(r2_score(ys, ps)) if len(ys) > 1 else float("nan")})

    print(f"\n{'win':>3} {'target':<12} {'auc':>7} {'f1':>7} {'rmse':>7} {'r2':>7}")
    for a_, b_ in zip(per_win, wb):
        print(f"{a_['window']:>3} {a_['target']:<12} {a_['auc']:>7.3f} {a_['f1']:>7.3f} {b_['rmse']:>7.3f} {b_['r2']:>7.3f}")
    aucs = [x["auc"] for x in per_win if x["auc"] == x["auc"]]
    f1s = [x["f1"] for x in per_win]
    rmses = [x["rmse"] for x in wb]
    print(f"\nworst window: auc {min(aucs):.3f}  f1 {min(f1s):.3f}  rmse {max(rmses):.3f}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "experiments.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        if new:
            wtr.writerow(["model", "task", "metric", "mean", "worst_window", "n", "notes"])
        wtr.writerow(["trip_rate", "A", "roc_auc", round(auc, 4), round(min(aucs), 4), len(y_all),
                      f"cutoff={best_t:.2f} chosen on validation"])
        wtr.writerow(["trip_rate", "A", "f1", round(best_f1, 4), round(min(f1s), 4), len(y_all), ""])
        wtr.writerow(["seasonal_naive", "B", "rmse", round(rmse, 4), round(max(rmses), 4), len(yb),
                      "uncensored hours only"])
        wtr.writerow(["seasonal_naive", "B", "r2", round(r2, 4),
                      round(min(x["r2"] for x in wb if x["r2"] == x["r2"]), 4), len(yb), ""])
    print(f"\nlogged to {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
