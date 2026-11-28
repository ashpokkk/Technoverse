# MODEL_CARD — FEEDER-24

Live document. Every number here comes from `results/experiments.csv` or a verified run.
Anything not yet measured is marked **[pending]**, never guessed.

---

## 1. What the tool does

A control-room tool for Lahore Distribution Company: given a folder in the `data/test` layout,
it forecasts hourly demand for each feeder, estimates the probability that an unplanned trip
starts in each 6-hour block, and produces a shedding plan that respects station supply. The
engineer picks a station and a day, reads the three views, and downloads
`submission_a.csv`, `submission_b.csv`, `submission_c.csv`. No retraining, no editing numbers.

The app shows four things per station and day: hourly **forecast against available MW** with the
shortfall column, the **shed plan** as a feeder x hour table, **trip risk by block**, and a header
line summarising feeder-hours shed, blocks flagged and hours short. It also displays the run mode
(`MODELS` vs `PLACEHOLDERS`), the wall-clock run time and the model file sizes, so the numbers the
judges score are visible inside the tool rather than only in this document.

## 2. Data preparation

**Time zone.** Meter `ts` is UTC; every block and target day is PKT. Conversion is **+5 hours**,
applied before any join. Verified rather than assumed: the training meter file runs
`2025-02-28 19:00` → `2026-06-30 18:00`, and test window 0's history begins
`2026-06-30 19:00`, i.e. exactly 1 July 00:00 PKT. A local day starts at 19:00Z the previous
day.

**Meter scale fault.** 7.8% of training `load` values exceed 50 MW against a median of
2.46 MW. It is not scattered noise: it concentrates in 7 feeders (F04, F05, F13, F15, F24,
F26, F33), runs Feb–Oct 2025, decays to 0% from Nov 2025, and is **completely absent from the
test set** (0 of 100,303 readings). Ratios against clean periods run 1,140–2,800×, so a blanket
÷1000 is wrong. Consequence: validation windows (Apr–Jun 2026) cannot see this fault, so it has
to be excluded deliberately, not discovered.

**Censored demand (the core of Task B).** The meter records what flowed, not what would have
been drawn. An hour is excluded from Task B training when the feeder was:
- shed (shedding log), or
- tripped, from trip start to restoration, or
- in the first hour back — inflated by the pick-up `demand × (1 + 0.12k)`.

`voltage_kv = 0.00` occurs in the data and is an independent "feeder was off" signal.
Of 10,560 feeder-hours in the validation period, **8,870 uncensored hours** are used for scoring.
Scoring against raw load would reward a model for predicting the outage itself.

**`complaints_24h` — excluded.** In training it varies across the four blocks of a feeder-day
(only 151 of 1,014 sampled feeder-days had a constant value); in test it is a single snapshot
taken at 00:00 on the target day. The two columns do not measure the same thing, and the
training version can contain information from after the block started. Not used as a feature.

**Log cleaning.** `shedding_log` dates are `DD/MM/YYYY` while everything else is ISO — parsed
explicitly with `dayfirst`; parsing the other way silently reorders a third of the year.
`trip_log` timestamps carry no seconds and are coerced before any interval arithmetic.
2,273 feeder-hours appear twice in the meter export (meter swaps) and are averaged.

## 3. Validation approach

Time-based only — **never a random split**, which would let the model see the future.

- Fit on everything up to **2026-03-31**.
- Validate on **11 windows** of 7 history days + 1 target day, targets on an **8-day stride**
  from 2026-04-08 to 2026-06-27 — the same shape and stride as the real test set, so a
  validation number is comparable to a leaderboard number.
- Every window has all 40 feeders with a full 7 days of history.
- Report **mean and worst window**, not just the mean: the hidden windows will include bad ones.

**Known limitation.** Validation covers Apr–Jun; the test set covers Jul–Oct. Different seasons,
so these numbers are optimistic. Stated here rather than discovered later.

## 4. Results

### Baselines (the bar every model must beat)

| Task | Metric | Mean | Worst window | Notes |
|---|---|---|---|---|
| A | ROC-AUC | 0.5845 | 0.470 | trip rate per feeder-block |
| A | F1 | 0.1489 | 0.000 | at cut-off 0.05 chosen on validation |
| B | RMSE | 1.7294 MW | 2.480 | seasonal naive, 8,870 uncensored hours |
| B | R² | 0.2430 | −0.306 | |

### Models

| Task | Metric | Mean | Worst window |
|---|---|---|---|
| A | ROC-AUC | **0.7657** | 0.3829 |
| A | F1 | **0.3224** | — (cut-off 0.75) |
| B | RMSE | **1.022 MW** | 1.7888 |
| B | R² | **0.7267** | — |
| C | replay cost | **91,479** vs 181,824 shed-nothing (**49.7% lower**) at 80% supply; **28,866** vs 181,824 (**84.1% lower**) at 90% supply | — |

Baseline → model, for reference: A ROC-AUC 0.5845 → **0.7657**; B RMSE 1.7294 → **1.0220**.

One feature had to be removed mid-build: `load_pct` was computed as `load ÷ capacity`, i.e. the
target divided by a constant. It produced R² 0.998 and was caught immediately; the replacement
`lag_pct` uses a 1-day-old load, giving the honest 0.7267 above.

## 5. Model choices and tuning

- **Task B — LightGBM regression** on uncensored hours. Features: hour, weekday, holiday,
  Ramadan, forecast weather, static feeder attributes, and lags at **1, 2, 3 and 7 days plus a
  7-day mean/max/min at the same hour**. No lag shorter than 24 h, because at prediction time
  the target day itself is unknown.
- **Task A — LightGBM binary classifier**, `scale_pos_weight` set from the training prior.
  Features: block, weekday, holiday, Ramadan, static feeder attributes, trailing trip counts
  (24 h, 7 d), hours since last trip, and trailing load/voltage statistics.
- **Why trees:** tabular data, mixed column types, missing values, and interactions the data
  actually has (load ∝ weather × hour × feeder class). No deep model is justified at this size.
- **Task C is deliberately not a model** — it is a constrained decision problem solved with a
  rule-based optimiser on top of the Task B forecast.
- Tuning: small random search over `num_leaves`, `learning_rate`, `min_child_samples`,
  `n_estimators`, `feature_fraction`, every trial logged with mean and worst window.
  **[pending: search log]**

## 6. Cut-off and safety margin

- **Task A cut-off:** **0.75**, chosen on validation by maximising F1 (0.3224) and frozen before
  any scoreboard result is seen. The baseline's 0.05 was *not* reused.
- **Task C safety margin:** **0.05** — chosen on replay cost across supply tightness levels of
  80% and 90%, with the plan built on a noisy forecast and replayed on the true demand. The plan
  sheds 960 feeder-hours on the test folder against 2,133 for the naive alternative.

  A 0.00 margin was also built and measured: it sheds 596 hours and costs less on validation
  (60.7% / 92.5% below shed-nothing, against 49.7% / 84.1% at 0.05). We kept 0.05 because the
  planning forecast carries 1.02 MW of error against a ~2.5 MW median, and an undershoot triggers
  rule 2 — the station breaker opens and every feeder there loses the hour, critical ones
  included. That is a cliff, not a slope, and it is the one cost the validation sweep cannot see,
  because it replays against metered load rather than true demand.

**No silent downgrade.** The pipeline writes `out/MODE.txt` recording whether the run used the
saved models or the placeholder baselines, and it refuses to fall back silently: if the model
path fails it raises, unless `ALLOW_PLACEHOLDER=1` is set deliberately. Coverage is asserted —
every `row_id` in `task_a_rows` and `task_b_rows` must receive a prediction or the run aborts.

## 7. Cost of the solution

| Item | Value |
|---|---|
| Model A size | 2.08 MB (1.98 MiB) |
| Model B size | 5.18 MB (4.94 MiB) |
| Full 15-window run (clean + features + 3 models + plan + CSVs) | **12-42 s** measured, typically ~13 s warm |
| Models used | 2 LightGBM (`~1.5k` trees total), no deep network |

## 8. Known weakness

Two, both real:

1. **The trip model has a low ceiling.** The rate baseline sits at AUC 0.58 and one validation
   window falls below chance (0.470). Trips are rare, bursty, and partly caused by things the
   data does not record. We expect a modest gain, and would rather report an honest 0.65 than
   chase a number that does not survive the hidden windows.
2. **Seasonal extrapolation.** Fit sees Mar 2025–Jun 2026; test is Jul–Oct 2026. Validation
   cannot measure that gap, so the leaderboard will probably be a little worse than validation.

What we would do next with more time: use `voltage_kv` as an explicit outage feature rather than
only a censoring signal, and model the pick-up effect jointly with the forecast instead of
correcting it after the fact.
