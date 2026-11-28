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

---

## Phase 2 — validation and baselines

**Scheme.** Fit on everything up to 2026-03-31; validate on 11 windows of 7 history days +
1 target day, targets on an 8-day stride from 2026-04-08 to 2026-06-27. Same shape as the
test set, so a validation number is comparable to a leaderboard number.

**Metric handling.**
- Task B is scored on **uncensored hours only** (not shed, not tripped, not the pick-up hour).
  Scoring against raw load would reward a model for predicting the outage.
- Task A cut-off chosen on validation by pooling all windows, then one value used everywhere.

**Baseline results (this is the bar every real model must beat).**

| Task | Metric | Mean | Worst window | Notes |
|---|---|---|---|---|
| A | ROC-AUC | 0.5845 | 0.470 (win 9) | barely above chance; one window below it |
| A | F1 | 0.1489 | 0.000 (wins 0, 1) | at cut-off 0.05 chosen on validation |
| B | RMSE | 1.7294 MW | 2.480 MW (win 7) | n = 8,870 uncensored hours |
| B | R² | 0.2430 | −0.306 (win 7) | pooling across feeders inflates error |

**What this tells us.**
- The trip-rate baseline is weak. Trips are rare and bursty; a static rate per feeder-block
  carries little signal. Phase 3 has real headroom here.
- Seasonal naive is weaker than the roadmap assumed ("hard to beat"). RMSE 1.73 MW against a
  2.5 MW median is a poor forecast. Some of this is likely residue: near-zero readings that no
  log explains are still in the truth set, and they punish any model that predicts a normal load.
- Window 7 (2026-06-03) is bad for both tasks — worth a look in Phase 3 rather than a tune.

**Decisions.**

| Decision | Value | Why |
|---|---|---|
| Cut date | 2026-04-01 | leaves 11 windows, ~2.7 months, matching the roadmap |
| Task A cut-off (baseline only) | 0.05 | F1-optimal on pooled validation; the final model will re-choose and freeze |
| Task B scoring | uncensored hours only | the only honest target |

