"""Phase 4 — the shedding plan.

Greedy per station-hour: if the feeders that would stay on draw more than the station has,
switch off the cheapest-to-lose ones first until it fits. Cost per MW removed is exactly
`priority_weight`, so sorting by weight ascending is the optimal greedy order, not a heuristic.

Hard constraints are respected while building the plan: never a critical feeder, never more
than 2 hours in a row, never more than 6 hours a day. The safety margin covers forecast error
and the pick-up rebound.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import MAX_DAY, MAX_RUN, PICKUP, PICKUP_CAP, replay   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "feeder24")


def make_plan(demand, feeders, supply, dates, margin=0.05):
    by_station = defaultdict(list)
    for f, m in feeders.items():
        by_station[m["grid_station"]].append(f)
    for st in by_station:
        by_station[st].sort(key=lambda f: feeders[f]["priority_weight"])

    shed = {}
    run = defaultdict(int)
    off_today = defaultdict(list)

    for d in dates:
        for h in range(24):
            for st, members in by_station.items():
                avail = supply.get((st, d, h))
                if avail is None:
                    continue
                eff = {}
                for f in members:
                    base = demand.get((f, d, h), 0.0)
                    eff[f] = base * (1 + PICKUP * min(run[(f, d)], PICKUP_CAP)) if run[(f, d)] else base
                total = sum(eff.values())
                if total * (1 + margin) <= avail:
                    for f in members:
                        run[(f, d)] = 0
                    continue

                for f in members:
                    if total * (1 + margin) <= avail:
                        break
                    if feeders[f]["critical"] == 1 or eff[f] <= 0:
                        continue
                    if run[(f, d)] >= MAX_RUN or len(off_today[(f, d)]) >= MAX_DAY:
                        continue
                    shed[(f, d, h)] = 1
                    total -= eff[f]
                    off_today[(f, d)].append(h)
                    run[(f, d)] += 1
                for f in members:
                    if (f, d, h) not in shed:
                        run[(f, d)] = 0
    return shed


def evaluate_plan(shed, demand, feeders, supply, dates):
    return replay(shed, demand, feeders, supply, dates)["total"]


def noisy(demand, sigma, rng):
    """Planning sees a forecast, not the truth: multiplicative error on every feeder-day."""
    return {k: max(0.0, v * (1 + rng.gauss(0.0, sigma))) for k, v in demand.items()}


def main():
    import random

    meter = pd.read_csv(os.path.join(DATA, "train", "meter_readings.csv"))
    meter["ts"] = pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)
    meter["date"] = meter["ts"].dt.date
    fdf = pd.read_csv(os.path.join(DATA, "feeders.csv"))
    feeders = {r.feeder_id: {"grid_station": r.grid_station,
                             "priority_weight": float(r.priority_weight),
                             "critical": int(r.critical)} for r in fdf.itertuples()}

    from windows import build_windows, feeder_days
    days = feeder_days(os.path.join(DATA, "train"))
    wins = build_windows(days, cut=pd.Timestamp("2026-04-01").date())
    dates = [w["target"] for w in wins]

    sub = meter[meter["date"].isin(dates)]
    demand = {(r.feeder_id, r.date, r.ts.hour): float(r.load) for r in sub.itertuples()}
    per_station_hour = defaultdict(float)
    for (f, d, h), v in demand.items():
        per_station_hour[(feeders[f]["grid_station"], d, h)] += v

    # safety margin is scored against REAL demand but planned on a NOISY forecast:
    # with perfect foresight the margin is always 0, which is exactly why the naive sweep lies
    print(f"{'margin':>7} " + " ".join(f"{f'sh{s}':>9}" for s in (0.8, 0.9)) + f"{'mean':>9}" + f"{'shednothing':>12}")
    best = None
    for margin in (0.0, 0.05, 0.10, 0.15, 0.20):
        costs = []
        for share in (0.8, 0.9):
            supply = {k: v * share for k, v in per_station_hour.items()}
            base = evaluate_plan({}, demand, feeders, supply, dates)
            trial = []
            for seed, sigma in enumerate((0.05, 0.10, 0.15)):
                rng = random.Random(seed)
                shed = make_plan(noisy(demand, sigma, rng), feeders, supply, dates, margin)
                trial.append(evaluate_plan(shed, demand, feeders, supply, dates))
            mean_cost = sum(trial) / len(trial)
            costs.append(mean_cost)
            print(f"{margin:>7.2f} {mean_cost:>9.0f}", end=" ")
        m = sum(costs) / len(costs)
        print(f"{m:>9.0f} {base:>12.0f}")
        if best is None or m < best[0]:
            best = (m, margin)
    print(f"\nbest safety margin: {best[1]:.2f}  (mean replay cost {best[0]:.0f} on true demand)")
    return best


if __name__ == "__main__":
    main()
