"""Phase 2: dummy + baseline models, saves v1.   python train.py
Compares models on VALIDATION. The best one becomes models/final_model.pkl
so the app works right away (CC8)."""
import joblib

import config
from common import (IS_CLF, MAIN_METRIC, build_pipeline, final_info, is_better, load_split,
                    log_experiment, make_models, score_model, set_final)

X_train, y_train = load_split("train")
X_val, y_val = load_split("val")

print(f"Task: {config.TASK} | judged on validation {MAIN_METRIC}\n")
best_name, best_score, best_model, best_file = None, None, None, None
rows = []
for name, est in make_models().items():
    model = build_pipeline(X_train, est)
    model.fit(X_train, y_train)
    tr = score_model(model, X_train, y_train)
    va = score_model(model, X_val, y_val)
    gap = abs(tr[MAIN_METRIC] - va[MAIN_METRIC])
    fname = f"models/{name}_v1_{MAIN_METRIC}_{va[MAIN_METRIC]:.3f}.pkl"   # ST2: score in the name
    joblib.dump(model, fname)
    log_experiment(name, "v1", tr[MAIN_METRIC], va[MAIN_METRIC])
    rows.append((name, tr, va, gap))
    if name != "dummy" and is_better(va[MAIN_METRIC], best_score):
        best_name, best_score, best_model, best_file = name, va[MAIN_METRIC], model, fname

print(f"{'model':8s} {'train':>8s} {'val':>8s} {'gap':>8s}   other val metrics")
for name, tr, va, gap in rows:
    others = "  ".join(f"{k}={v:.3f}" for k, v in va.items() if k != MAIN_METRIC)
    print(f"{name:8s} {tr[MAIN_METRIC]:8.3f} {va[MAIN_METRIC]:8.3f} {gap:8.3f}   {others}")

print("\nTips: dummy is the score to beat (E6). A big train-vs-val gap means overfitting.")
cur = final_info()
set_final(best_model, best_name, best_score, best_file)
print(f"Best baseline: {best_name} ({MAIN_METRIC} {best_score:.3f}) -> saved as models/final_model.pkl")
print("Next: python app.py  (build the demo NOW), then python tune.py")
