# Evaluation Scorecard — Technoverse 5.0 ML

Source: *Final competition guide*, page 3, "Evaluation Criteria" (11 bullets + the resubmission rule).
**Use:** tick each row at the 3:00 PM checkpoint. A row is only ticked when the *evidence artefact* exists — not when we believe it.

Legend: `[ ]` not done · `[~]` partial · `[x]` evidence exists and a judge could see it.

---

## A. The eleven criteria

| # | Criterion (as written) | Evidence we produce | How a judge fails us | Tick by |
|---|---|---|---|---|
| 1 | Functionality of the end-to-end MVP and its ability to address the problem statement | `python app.py` serving on 127.0.0.1:7860; live prediction from typed input; `notes.md` §Problem states the problem in one sentence + who the user is | App errors on their input, or output doesn't answer the stated question | 1:00 PM |
| 2 | Effective integration of the trained model into a usable solution or workflow | One `final_model.pkl` bundling preprocessing **and** model; app loads it and contains no separate preprocessing logic; a one-line workflow story ("X staff enter Y, get Z, act on it") | Notebook only; model retrained inside the app at startup; preprocessing duplicated in two places (train/serve skew) | 1:00 PM |
| 3 | Accuracy / F1-Score / ROC-AUC (classification) | `results/test_report.txt` with F1-macro + accuracy + ROC-AUC on val **and** test; `results/experiments.csv` history. **Report the official metric first if the problem set names one** | Reporting only accuracy on an imbalanced target; reporting no held-out number at all; optimising a metric the brief didn't ask for | 2:15 PM |
| 4 | MSE / RMSE / R² (regression) | RMSE + R² + MSE, with units stated ("RMSE = PKR 210k"); `LOG_TARGET` noted if target skewed | R² only, no error in real units | 2:15 PM |
| 5 | No manual threshold tuning after seeing test results | `models/threshold.json` written from the **validation** sweep; `results/threshold_sweep.csv` showing the full val curve and the argmax; threshold frozen before `evaluate_test.py` is run. **Only tune a threshold where the problem justifies one** — if 0.5 is the right call, say why | Answering "why this threshold?" with "it scored best" after test was opened; or tuning a cut-off that the problem never needed | 2:15 PM |
| 6 | Models must generalize well (no overfitting & underfitting) | Three-row table train / val / test with the gaps, compared against **what is normal for that model family** (a forest at 1.000 train is a red flag; a linear model at 0.69/0.70 is not); CV std reported. Gap is a **flag to investigate, not an automatic veto** — and a small gap alone proves nothing | train 1.000 / val 0.70 — exactly what the synthetic run showed. Also: explaining a gap as "fine" just because it's small | 2:45 PM |
| 7 | Appropriate model selection for the problem | Dummy floor + 4 families compared on validation, then a written reason tied to data type, row count, and feature count | "We used a neural net because it's ML" | 2:45 PM |
| 8 | Proper hyperparameter tuning (not random guessing) | `results/tuning_log.csv` — every trial with params + mean CV score + std; the search space and its rationale; the budget stated ("40 trials × 5-fold") | "We tried a few values and these looked good" | 2:15 PM |
| 9 | Justification of chosen parameters and model | Model card in `notes.md`: problem, data shape, model + why, key params + why those ranges, val score, known weakness, how to run. **Test score stays blank until Phase 5** — filling it in early means we peeked | Can't answer "why 300 trees and not 1000?"; or a model card with a test number written before freeze | 3:00 PM |
| 10 | Efficient architecture design (deep learning only) | Parameter count, training wall-clock, and why this depth/width; transfer learning named explicitly if used | If we end up using a DL model and can't state its size | only if DL |
| 11 | Avoid unnecessarily large models without performance gain | Table: model size on disk + ms per prediction + val score. Pick the smaller model when scores tie | Shipping a 200 MB model for +0.002 F1 | 3:45 PM |
| 12 | Resubmissions: ties go to fewer submissions and shorter time | Exactly one submission, timestamped, with the artefact hash recorded in `notes.md` | Three resubmissions chasing 0.001 | 5:00 PM |

---

## B. Failure modes that cost the most

These are the three where a strong model still loses the room:

1. **Threshold provenance (row 5).** The brief calls this out separately from the metrics, which means they *ask*. We must be able to say: "chosen by sweeping 0.20–0.80 on validation, argmax F1-macro, frozen at X before the test set was opened." The artefact must exist before the question is asked.
2. **Train/val gap (row 6).** Every judge has seen a 1.000 train score. Showing the gap *unprompted* reads as competence; being caught by it reads as the opposite.
3. **Integration (rows 1–2).** The brief says a model alone "does not fulfil the requirement" — so the app is not decoration, it is the deliverable.

---

## C. Judge Q&A drill — rehearse these, three sentences each

| They ask | We answer |
|---|---|
| What does it do? | One sentence: input → output → who acts on it. |
| Why this model? | Data type + row count + why the alternatives lost on validation. |
| Why these hyperparameters? | The search space, the budget, and what the CV curve showed. |
| Did you touch the test set? | "Once, after freezing. Here's the report." |
| How do you know it isn't overfit? | Point at the gap column and the CV std. |
| How was the threshold chosen? | Val sweep only, argmax, frozen — artefact on screen. |
| What are its weaknesses? | Name one honestly and the condition where it fails. |
| How would you scale this? | One sentence, no hand-waving. |

---

## D. Standing rules for the build

- Model and threshold decisions are made on **validation only**; the test set is opened once, at freeze.
- Every run appends to `results/experiments.csv` — the log *is* the justification evidence.
- If a change doesn't beat the 3:00 PM checkpoint on validation, it does not survive to 4:00 PM.
- One submission.
- **IDs are inspected, not auto-dropped.** Drop a column only when it carries no information the model can legitimately use.
- **A 99%+ score is a prompt to investigate, not a verdict.** Check for leakage; if the data is genuinely separable, say so plainly rather than apologising for a good score.
- **A small train/val gap is not proof of generalization.** Judge the gap against the model family's normal behaviour, and let val→test agreement be the real evidence.

---

## E. 4:00 PM freeze checklist

- [ ] `final_model.pkl` is the best validated model, not the last one trained
- [ ] `models/threshold.json` present (binary) and matches the val sweep
- [ ] `results/test_report.txt` written, numbers copied into `notes.md`
- [ ] Model card complete, including a stated weakness
- [ ] App cold-starts from a clean process and predicts in < 1 s
- [ ] Commit tagged `freeze-4pm`, hash recorded
- [ ] Pitch rehearsed twice, timed under 3 minutes
