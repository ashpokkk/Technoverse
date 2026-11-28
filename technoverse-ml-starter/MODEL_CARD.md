# MODEL_CARD — FEEDER-24

Fill this in as we go. Half a page is enough. Every number must come from `results/experiments.csv`
or `results/test_report.txt`, never from memory.

---

## 1. What the tool does
One paragraph: forecast hourly demand per feeder, estimate trip risk per 6-hour block, and produce a
shedding plan for the next day, given a folder in the `data/test` layout.

## 2. Data preparation
- Time zone: meter `ts` is UTC; all blocks and days are PKT. Conversion: **(to fill / verified how?)**
- Censored demand: which hours are excluded from Task B training, and why.
  - shed (shedding log), tripped (trip log), first hour back (pick-up), unexplained near-zero, zero voltage.
- Meter scale fault: **(to fill — affected feeders and date range, and what we did)**
- `complaints_24h`: the decision we made and the evidence for it.
- Log cleaning: shedding log `DD/MM/YYYY` parsing, trips restored before they started, duplicates.

## 3. Validation approach
- Time-based windows only, never a random split.
- How many validation windows, which months, and why those months.
- Metric per task, and the reported spread (mean **and** worst window).

## 4. Results

| Task | Metric | Baseline | Final model | Worst window |
|---|---|---|---|---|
| A | ROC-AUC / F1 | | | |
| B | RMSE / R² | | | |
| C | replay cost | shed nothing | | |

## 5. Model choices and tuning
- Why this model family for A and B, and why Task C is an optimiser rather than a model.
- Search space, number of trials, and what the CV curve showed.
- What we rejected, and why.

## 6. Cut-off and safety margin
- Task A cut-off: value, chosen on validation, timestamp, frozen.
- Task C safety margin: value, chosen by replay cost across supply tightness levels, frozen.

## 7. Cost of the solution
- Model file sizes (MB) and full 15-window run time.

## 8. Known weakness
One honest paragraph, plus what we would try next.
