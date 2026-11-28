# FEEDER-24 — team notes

Everything we decide goes here as we decide it. The model card is written from this file.

---

## Phase 0 — the four lines

**Task A — trip risk (classification).**
Predict whether **at least one unplanned trip starts** in a 6-hour block, for every feeder × target day × block.
Row unit: feeder × day × block (blocks 0–3, PKT).
Output: `submission_a.csv` (`row_id, trip_prob, trip_flag`).
Metric: **ROC-AUC on `trip_prob`, F1 on `trip_flag`**. Cut-off chosen on validation, frozen.

**Task B — demand forecast (regression).**
Predict the load the feeder **would draw if it stayed switched on for the whole hour** — not the metered flow.
Row unit: feeder × day × hour.
Output: `submission_b.csv` (`row_id, demand_mw`).
Metric: **RMSE in MW**, R² reported alongside.

**Task C — shedding plan (decision).**
Decide `shed` 0/1 per feeder × target day × hour, given station supply, minimising replay cost.
Row unit: feeder × day × hour (same rows as Task B).
Output: `submission_c.csv` (`row_id, shed`).
Metric: **replay cost, lower is better**. Not an ML model — a constrained optimiser on top of the Task B forecast.

**MVP.**
A tool that takes a folder in `data/test` layout and produces the three CSVs with **no retraining, no code edits, no hand-edited numbers**, and shows forecast / trip risk / shed plan for a chosen station and day. Judged on functionality, genuine model integration, usability, model size, speed.

---

## What is known at prediction time — and nothing else

Available for a target day:
- **7 history days** per window, from the same folder: `meter_readings`, `shedding_log`, `trip_log`, `weather` (observed).
- The target day's **weather forecast** only (the file marks it `source = forecast`).
- The target day's **station supply** (`station_supply.csv`, per station per hour).
- **Static** feeder info (`feeders.csv`) and the calendar.

Explicitly **not** available, and therefore never a feature:
- the target day's actual load, actual shed hours, or actual trips;
- any weather beyond the forecast for that day;
- anything outside the provided `data/` folder (external data is banned).

---

## Decisions log

| When | Decision | Why | Owner |
|---|---|---|---|
| Phase 0 | MVP contract fixed as `run_pipeline(folder) -> (a, b, c)` | One function used by the CLI, the app and the tests, so they can never disagree | Both |

---

## Open items carried into Phase 1

1. Meter scale fault: ~7.8% of training loads exceed 50 MW, concentrated in 7 feeders, Feb–Oct 2025, gone from Nov 2025, and **absent from test entirely**. Validation windows (Apr–Jun 2026) cannot see it.
2. `voltage_kv` reads 0.00 in some hours — a hard "feeder was off" signal for the censor mask.
3. `complaints_24h` is measured differently in train (varies across the day's blocks) and test (00:00 snapshot). Decision pending.
4. `shedding_log` dates are `DD/MM/YYYY`, everything else is ISO.
5. F40 has ~30% of the expected history.
