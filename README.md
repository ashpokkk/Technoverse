# FEEDER-24 — Technoverse 5.0 Machine Learning

A control-room tool for a distribution company: given a folder in the competition's `data/test`
layout, it forecasts hourly demand per feeder, estimates the probability of an unplanned trip in
each 6-hour block, and produces a shedding plan that respects station supply. Three CSVs come out.

## What is where

```
technoverse-ml-starter/
├── src/
│   ├── pipeline.py   entry point: run_pipeline(folder) -> submission_a/b/c.csv
│   ├── infer.py      per-window feature build + predictions (the served path)
│   ├── models.py     training: censored demand target, lags, LightGBM A and B
│   ├── replay.py     the judges' six costing rules, hand-tested
│   ├── plan_c.py     greedy shedding planner + safety-margin sweep
│   ├── evaluate.py   baselines on time-based validation windows
│   ├── windows.py    window construction (7 history days + 1 target day, 8-day stride)
│   ├── checks.py     submission format checker
│   └── app.py        the control-room UI
├── models/           trained LightGBM models + meta (committed, ~7 MB total)
├── results/          experiment log and validation numbers
├── MODEL_CARD.md     required by the competition: data prep, validation, choices, cut-off, cost
└── notes.md          running decisions log
```

`out/` is generated and not tracked. `SUBMISSION` snapshots of an earlier run are at the repo
root — the authoritative outputs are whatever `out/` holds after a run.

## Data

The organiser dataset is **not** in this repository. Place it at:

```
technoverse-ml-starter/data/feeder24/
├── feeders.csv, calendar.csv
├── train/  meter_readings, shedding_log, trip_log, weather, task_a_labels
└── test/   meter_readings, shedding_log, trip_log, weather,
            task_a_rows, task_b_rows, station_supply, sample_submission_*
```

## Run it

```
pip install -r requirements.txt
python src/pipeline.py data/feeder24/test out     # writes out/submission_{a,b,c}.csv
python src/checks.py data/feeder24/test out       # format check
python src/app.py                                  # control-room UI on 127.0.0.1:7860
```

The pipeline refuses to fall back to placeholder baselines silently. If the saved models cannot
be used it raises; set `ALLOW_PLACEHOLDER=1` only if you deliberately want baseline numbers.
Each run writes `out/MODE.txt` saying which path produced the files.

## Retrain

```
python src/models.py      # fits A and B, prints validation scores, overwrites models/
```

## Measured results

| Task | Metric | Baseline | Model |
|---|---|---|---|
| A — trip risk | ROC-AUC | 0.5845 | **0.7657** |
| A — trip risk | F1 | 0.1489 | **0.3224** |
| B — demand | RMSE | 1.7294 MW | **1.0220 MW** |
| B — demand | R² | 0.2430 | **0.7267** |
| C — shedding | replay cost | worst possible | **84% lower** than shedding nothing at 90% supply |

Full 15-window run: ~13 s warm. See `MODEL_CARD.md` for how each number was produced, and for the
two weaknesses we know about.
