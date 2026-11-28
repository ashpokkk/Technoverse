"""Phase 2, item 1 — time-based validation windows that copy the test shape.

Test shape (verified against data/test): each window is 7 days of history followed by one
target day, and windows are 8 days apart. We reproduce exactly that from the training data,
so a validation score means what a leaderboard score means.

Never a random split: a random split would let the model see the future.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import read_dicts, to_local          # noqa: E402

STRIDE = 8          # days between target days, same as the test set
HISTORY = 7         # history days in front of each target day


def feeder_days(train_dir):
    """feeder -> set of local (PKT) dates that actually have meter readings."""
    days = defaultdict(set)
    for r in read_dicts(os.path.join(train_dir, "meter_readings.csv")):
        days[r["feeder_id"]].add(to_local(r["ts"]).date())
    return days


def build_windows(days, cut, max_windows=15):
    """Target days on an 8-day stride starting 7 days after `cut`, until data runs out."""
    everything = sorted({d for s in days.values() for d in s})
    last = everything[-1]
    wins = []
    target = cut + timedelta(days=HISTORY)
    while target <= last and len(wins) < max_windows:
        hist = [target - timedelta(days=k) for k in range(HISTORY, 0, -1)]
        have = {f: sum(1 for d in hist if d in s) for f, s in days.items()}
        wins.append({"window_id": len(wins), "target": target, "history": hist,
                     "feeder_history_days": have})
        target += timedelta(days=STRIDE)
    return wins


def report(wins, days):
    print(f"{'win':>3}  {'history':<24} {'target':<12} {'feeders':>7} {'avg hist days':>13}")
    print("-" * 66)
    for w in wins:
        have = [v for v in w["feeder_history_days"].values()]
        full = sum(1 for v in have if v == HISTORY)
        avg = sum(have) / len(have) if have else 0
        print(f"{w['window_id']:>3}  {w['history'][0]}..{w['history'][-1]}  "
              f"{w['target']}  {full:>3}/{len(have):<3} {avg:>13.1f}")
    print(f"\n{len(wins)} windows, {HISTORY} history days each, stride {STRIDE} days")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    train = os.path.join(here, "..", "data", "feeder24", "train")
    cut = date(2026, 4, 1)                  # train on everything before this
    days = feeder_days(train)
    wins = build_windows(days, cut)
    report(wins, days)
    print(f"\nfit on: <= {cut - timedelta(days=1)}   validate on: > {cut}")
    return wins


if __name__ == "__main__":
    main()
