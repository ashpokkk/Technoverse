"""Phase 4 — the judges' replay, implemented from the six rules in the problem statement.

Rule 1  unserved load      : shed hour costs demand x priority_weight
Rule 2  overload           : feeders on draw more than available -> every feeder at the station
                             loses the hour and is charged demand x priority_weight
Rule 3  pick-up            : first hour back after k consecutive shed hours draws
                             demand x (1 + 0.12k), k capped at 3, and counts toward overload
Rule 4  critical feeders   : instruction ignored (they stay on) and charged 30 per hour
Rule 5  daily limit        : > 6 hours off in a day -> 15 per extra hour
Rule 6  no long outages    : > 2 hours off in a row -> 15 per extra hour

Rules 5 and 6 are charges, not bans. A plan that breaks them still replays, it just pays.
"""
from __future__ import annotations

from collections import defaultdict

PICKUP = 0.12
PICKUP_CAP = 3
CRITICAL_PENALTY = 30.0
LIMIT_PENALTY = 15.0
MAX_RUN = 2
MAX_DAY = 6


def _runs(hours_off):
    """Longest consecutive run in a sorted list of hours."""
    best = cur = 0
    prev = None
    for h in hours_off:
        cur = cur + 1 if prev is not None and h == prev + 1 else 1
        best = max(best, cur)
        prev = h
    return best


def replay(shed, demand, feeders, supply, dates):
    """shed / demand: {(feeder, date, hour): value}. supply: {(station, date, hour): mw}."""
    cost = defaultdict(float)
    by_station = defaultdict(list)
    for f, meta in feeders.items():
        by_station[meta["grid_station"]].append(f)

    shed_by_feeder = defaultdict(dict)
    for (f, d, h), s in shed.items():
        if s:
            shed_by_feeder[(f, d)][h] = 1

    # consecutive-run state, hour by hour
    run = {(f, d): 0 for f in feeders for d in dates}

    for d in dates:
        for h in range(24):
            lost = set()
            load_on = defaultdict(float)

            for f, meta in feeders.items():
                k_prev = run[(f, d)]
                wants_off = shed.get((f, d, h), 0) == 1
                if wants_off and meta["critical"] == 1:          # rule 4: ignored, stays on
                    cost["critical"] += CRITICAL_PENALTY
                    wants_off = False
                if wants_off:
                    lost.add(f)                                   # rule 1 applied below
                    run[(f, d)] = k_prev + 1
                else:
                    mult = 1.0 + PICKUP * min(k_prev, PICKUP_CAP) if k_prev else 1.0
                    load_on[meta["grid_station"]] += demand.get((f, d, h), 0.0) * mult
                    run[(f, d)] = 0

            for st, total in load_on.items():
                avail = supply.get((st, d, h))
                if avail is not None and total > avail:           # rule 2
                    cost["overload"] += sum(
                        demand.get((f, d, h), 0.0) * feeders[f]["priority_weight"]
                        for f in by_station[st])
                    lost.update(by_station[st])

            for f in lost:                                        # rule 1
                cost["unserved"] += demand.get((f, d, h), 0.0) * feeders[f]["priority_weight"]

        for f in feeders:                                         # rules 5 and 6, once per day
            hours = sorted(shed_by_feeder.get((f, d), {}))
            if len(hours) > MAX_DAY:
                cost["daily_limit"] += LIMIT_PENALTY * (len(hours) - MAX_DAY)
            r = _runs(hours)
            if r > MAX_RUN:
                cost["long_outage"] += LIMIT_PENALTY * (r - MAX_RUN)

    for k in ("unserved", "overload", "critical", "daily_limit", "long_outage"):
        cost.setdefault(k, 0.0)
    cost["total"] = sum(v for k, v in cost.items() if k != "total")
    return dict(cost)


def hand_test():
    """One station, one feeder, one hour. Cost must be predictable on paper."""
    feeders = {"F1": {"grid_station": "GS1", "priority_weight": 2.0, "critical": 0}}
    demand = {("F1", "d1", 0): 5.0}
    supply = {("GS1", "d1", 0): 100.0}

    nothing = replay({}, demand, feeders, supply, ["d1"])
    assert nothing["total"] == 0.0, nothing

    shed_one = replay({("F1", "d1", 0): 1}, demand, feeders, supply, ["d1"])
    assert shed_one["unserved"] == 10.0, shed_one        # 5 MW x weight 2

    crit = {"F1": {"grid_station": "GS1", "priority_weight": 2.0, "critical": 1}}
    ignored = replay({("F1", "d1", 0): 1}, demand, crit, supply, ["d1"])
    assert ignored["critical"] == 30.0 and ignored["unserved"] == 0.0, ignored

    # shedding all supply away -> breaker opens and the feeder is charged anyway
    tight = {("GS1", "d1", 0): 1.0}
    over = replay({}, demand, feeders, tight, ["d1"])
    assert over["overload"] == 10.0 and over["unserved"] == 10.0, over

    # 3 hours in a row -> 1 extra hour charged
    three = replay({("F1", "d1", h): 1 for h in range(3)}, demand, feeders, {("GS1", "d1", h): 100.0 for h in range(3)}, ["d1"])
    assert three["long_outage"] == 15.0, three
    print("hand test: PASS")


if __name__ == "__main__":
    hand_test()
