"""Format checker for FEEDER-24 submissions.

Run before every submission. A file that fails here is not submitted.
"""
from __future__ import annotations

import csv
import os

SPEC = {
    "submission_a.csv": (["row_id", "trip_prob", "trip_flag"], "task_a_rows"),
    "submission_b.csv": (["row_id", "demand_mw"], "task_b_rows"),
    "submission_c.csv": (["row_id", "shed"], "task_b_rows"),
}


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def check_one(path, expected_ids, header, kind):
    problems = []
    if not os.path.exists(path):
        return [f"{path}: missing"]

    got_header, rows = _read(path)
    if got_header != header:
        problems.append(f"header {got_header} != {header}")

    ids = [r[0] for r in rows if r]
    if len(ids) != len(expected_ids):
        problems.append(f"{len(ids)} rows, expected {len(expected_ids)}")
    if set(ids) != set(expected_ids):
        missing = len(set(expected_ids) - set(ids))
        extra = len(set(ids) - set(expected_ids))
        problems.append(f"row_id mismatch: {missing} missing, {extra} extra")
    if len(set(ids)) != len(ids):
        problems.append("duplicate row_ids")

    bad = 0
    for r in rows:
        if len(r) != len(header):
            bad += 1
            continue
        try:
            vals = [float(x) for x in r[1:]]
        except ValueError:
            bad += 1
            continue
        if kind == "a":
            p, flag = vals
            if not (0.0 <= p <= 1.0) or flag not in (0.0, 1.0):
                bad += 1
        elif kind == "b":
            if vals[0] < 0:
                bad += 1
        elif kind == "c":
            if vals[0] not in (0.0, 1.0):
                bad += 1
    if bad:
        problems.append(f"{bad} rows out of range or non-numeric")
    return problems


def check_all(written, verbose=True):
    data = written.get("_data", {})
    ok = True
    for name, (header, rows_key) in SPEC.items():
        expected = [r["row_id"] for r in data.get(rows_key, [])]
        kind = name[-5]
        probs = check_one(written[name], expected, header, kind)
        if probs:
            ok = False
            if verbose:
                print(f"  FAIL {name}: " + "; ".join(probs))
        elif verbose:
            print(f"  pass {name}: {len(expected)} rows, header ok, values in range")
    return ok


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pipeline import run_pipeline

    folder = sys.argv[1] if len(sys.argv) > 1 else "data/feeder24/test"
    out = sys.argv[2] if len(sys.argv) > 2 else "out"
    w = run_pipeline(folder, out)
    print("\nformat check:", "PASS" if check_all(w) else "FAIL")
