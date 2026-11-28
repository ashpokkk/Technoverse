"""FEEDER-24 — MVP shell (Phase 0).

Contract being proven here:
    a folder in the data/test layout  ->  three CSVs out, no retraining, no edits.

The models inside are DELIBERATE PLACEHOLDERS so the plumbing can be tested today:
    Task A : Laplace-smoothed historical trip rate per feeder x block
    Task B : seasonal naive (same hour 7 days earlier, then 6, 5 ... 1 days back)
    Task C : shed nothing  (valid, and the most expensive plan)

Every later phase replaces the three `predict_*` functions and nothing else.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta

UTC_TO_PKT = timedelta(hours=5)          # meter ts is UTC, blocks/days are PKT
BLOCK_HOURS = 6
CUTOFF = 0.50                            # placeholder; Phase 3 sets this on validation

REQUIRED = ["meter_readings.csv", "trip_log.csv", "shedding_log.csv", "weather.csv",
            "task_a_rows.csv", "task_b_rows.csv", "station_supply.csv"]


# ---------------------------------------------------------------- io helpers
def read_dicts(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def parse_dt(s):
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"unparsable timestamp: {s!r}")


def to_local(ts_utc):
    """UTC timestamp string -> naive PKT datetime. The +5h join that everything depends on."""
    return parse_dt(ts_utc) + UTC_TO_PKT


def find_static(folder):
    """feeders.csv / calendar.csv live beside the split folders, not inside them."""
    candidates = [folder, os.path.dirname(os.path.abspath(folder)),
                  os.path.dirname(os.path.dirname(os.path.abspath(folder))),
                  os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "feeder24")]
    for d in candidates:
        if d and os.path.exists(os.path.join(d, "feeders.csv")):
            return d
    return None


KEYMAP = {"meter_readings.csv": "meter", "trip_log.csv": "trip", "shedding_log.csv": "shed",
          "weather.csv": "weather", "task_a_rows.csv": "task_a_rows",
          "task_b_rows.csv": "task_b_rows", "station_supply.csv": "supply"}


def load_folder(folder):
    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(folder, f))]
    if missing:
        raise FileNotFoundError(f"{folder} is missing: {', '.join(missing)}")
    data = {KEYMAP[name]: read_dicts(os.path.join(folder, name)) for name in REQUIRED}
    static = find_static(folder)
    data["feeders"] = read_dicts(os.path.join(static, "feeders.csv")) if static else []
    data["static_dir"] = static
    return data


# ---------------------------------------------------------------- placeholder models
def predict_a(rows, data):
    """Historical trip rate per (window, feeder, block), Laplace-smoothed to the block prior."""
    days = defaultdict(set)
    feeder_days = set()
    for r in data["meter"]:
        w = r.get("window_id", "")
        d = to_local(r["ts"]).date()
        days[w].add(d)
        feeder_days.add((r["feeder_id"], d))

    trips = defaultdict(int)
    by_block = defaultdict(int)
    for r in data["trip"]:
        w = r.get("window_id", "")
        t = to_local(r["trip_time"])
        b = t.hour // BLOCK_HOURS
        trips[(w, r["feeder_id"], b)] += 1
        by_block[b] += 1

    # prior = P(trip in block b) over all observed feeder-days, so it is a rate, not a count
    n_feeder_days = len(feeder_days) or 1
    prior = {b: (by_block[b] / n_feeder_days) for b in range(4)}

    out = []
    for r in rows:
        w, f, b = r.get("window_id", ""), r["feeder_id"], int(r["block"])
        n = len(days.get(w, ())) or 1
        p = (trips[(w, f, b)] + 10 * prior[b]) / (n + 10)
        p = min(max(p, 0.001), 0.999)
        out.append((r["row_id"], p, 1 if p >= CUTOFF else 0))
    return out


def predict_b(rows, data):
    """Seasonal naive: same hour k days back, k = 7 down to 1; then the feeder's median."""
    index = {}
    feeder_vals = defaultdict(list)
    for r in data["meter"]:
        try:
            v = float(r["load"])
        except (TypeError, ValueError):
            continue
        t = to_local(r["ts"])
        index[(r["feeder_id"], t.date().isoformat(), t.hour)] = v
        feeder_vals[r["feeder_id"]].append(v)

    medians = {}
    for f, vals in feeder_vals.items():
        vals.sort()
        medians[f] = vals[len(vals) // 2]
    global_med = sorted(v for vs in feeder_vals.values() for v in vs)
    global_med = global_med[len(global_med) // 2] if global_med else 1.0

    out = []
    for r in rows:
        f, day, hour = r["feeder_id"], r["date"], int(r["hour"])
        d = parse_dt(day)
        val = None
        for k in range(7, 0, -1):
            key = (f, (d - timedelta(days=k)).date().isoformat(), hour)
            if key in index:
                val = index[key]
                break
        if val is None:
            val = medians.get(f, global_med)
        out.append((r["row_id"], max(float(val), 0.0)))
    return out


def predict_c(rows, data):
    """Shed nothing. Valid by the rules, and the ceiling every real plan must beat."""
    return [(r["row_id"], 0) for r in rows]


# ---------------------------------------------------------------- driver
def _model_predictions(data, folder):
    """Saved LightGBM models + planner. Falls back to the placeholders if anything is missing."""
    from infer import predict_folder
    from plan_c import make_plan

    pa, pb, cutoff = predict_folder(folder)
    rows_a, rows_b = data["task_a_rows"], data["task_b_rows"]

    if len(pa) < len(rows_a) or len(pb) < len(rows_b):
        raise RuntimeError(f"incomplete predictions: A {len(pa)}/{len(rows_a)} B {len(pb)}/{len(rows_b)}")

    a = [(r["row_id"], pa[r["row_id"]], 1 if pa[r["row_id"]] >= cutoff else 0) for r in rows_a]
    b = [(r["row_id"], pb[r["row_id"]]) for r in rows_b]
    missing = [r["row_id"] for r in rows_a if r["row_id"] not in pa]
    missing += [r["row_id"] for r in rows_b if r["row_id"] not in pb]
    if missing:
        raise RuntimeError(f"{len(missing)} competition rows got no prediction, e.g. {missing[:3]}")

    feeders = {x["feeder_id"]: {"grid_station": x["grid_station"],
                                 "priority_weight": float(x["priority_weight"]),
                                 "critical": int(x["critical"])} for x in data["feeders"]}
    demand = {(r["feeder_id"], r["date"], int(r["hour"])): pb[r["row_id"]] for r in rows_b}
    supply = {(r["grid_station"], r["date"], int(r["hour"])): float(r["available_mw"])
              for r in data["supply"]}
    dates = sorted({r["date"] for r in rows_b})
    shed = make_plan(demand, feeders, supply, dates, margin=0.05)
    c = [(r["row_id"], shed.get((r["feeder_id"], r["date"], int(r["hour"])), 0)) for r in rows_b]
    print(f"  mode: saved models (cut-off {cutoff:.2f}), plan sheds {len(shed)} feeder-hours")
    return a, b, c


def run_pipeline(folder, out_dir="out"):
    data = load_folder(folder)
    os.makedirs(out_dir, exist_ok=True)

    try:
        preds_a, preds_b, preds_c = _model_predictions(data, folder)
        mode = "MODELS"
    except Exception as exc:                       # never break the demo path
        if os.environ.get("ALLOW_PLACEHOLDER") != "1":
            # a silent downgrade is worse than a crash: it ships weak numbers under a
            # confident-looking run. Opt in explicitly if you really want the fallback.
            raise RuntimeError(
                f"model pipeline failed: {exc}. Re-run with ALLOW_PLACEHOLDER=1 to accept "
                f"placeholder baselines instead.") from exc
        print(f"  !!! PLACEHOLDER MODE: model pipeline failed ({exc}) - numbers are BASELINES")
        preds_a = predict_a(data["task_a_rows"], data)
        preds_b = predict_b(data["task_b_rows"], data)
        preds_c = predict_c(data["task_b_rows"], data)
        mode = "PLACEHOLDERS"

    with open(os.path.join(out_dir, "MODE.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"mode: {mode}\nfolder: {os.path.abspath(folder)}\n")
    print(f"  mode: {mode}")

    jobs = [("submission_a.csv", preds_a, ["row_id", "trip_prob", "trip_flag"]),
            ("submission_b.csv", preds_b, ["row_id", "demand_mw"]),
            ("submission_c.csv", preds_c, ["row_id", "shed"])]

    written = {}
    for filename, preds, header in jobs:
        path = os.path.join(out_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row_id, *vals in preds:
                w.writerow([row_id] + [f"{v:.4f}" if isinstance(v, float) else v for v in vals])
        written[filename] = path
        print(f"  {filename:20s} {len(preds):>6d} rows -> {path}")

    written["_data"] = data
    return written


def main(argv):
    if len(argv) < 2:
        print("usage: python src/pipeline.py <data-folder> [out-dir]")
        raise SystemExit(2)
    folder = argv[1]
    out_dir = argv[2] if len(argv) > 2 else "out"
    print(f"FEEDER-24 pipeline (placeholder models)\nfolder: {folder}\nout   : {out_dir}")
    written = run_pipeline(folder, out_dir)
    try:
        from checks import check_all
        ok = check_all(written)
        print("\nformat check:", "PASS" if ok else "FAIL")
    except ImportError:
        print("\n(checks.py not importable from here)")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main(sys.argv)
