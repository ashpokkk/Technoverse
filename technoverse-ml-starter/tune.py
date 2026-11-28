"""Phase 3: real hyperparameter tuning.   python tune.py            (tunes the best model)
                                           python tune.py xgb 30     (pick model + number of tries)
Models with search spaces: rf, xgb, lgbm. Saves a NEW version every time (never overwrites).
The best model on VALIDATION becomes final_model.pkl. Binary tasks also freeze a threshold."""
import glob
import json
import sys

import joblib
import numpy as np
from sklearn.model_selection import RandomizedSearchCV

import config
from common import (IS_CLF, MAIN_METRIC, SEARCH_SCORING, build_pipeline, final_info, is_better,
                    load_split, log_experiment, make_models, param_prefix, score_model, set_final)

SPACES = {
    "rf": {"n_estimators": [100, 200, 300, 400], "max_depth": [4, 6, 8, 12, None],
           "min_samples_leaf": [1, 2, 5, 10]},
    "xgb": {"n_estimators": [100, 200, 300, 400], "max_depth": [3, 4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1, 0.2], "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0]},
    "lgbm": {"n_estimators": [100, 200, 300, 400], "num_leaves": [15, 31, 63],
             "learning_rate": [0.03, 0.05, 0.1, 0.2], "min_child_samples": [10, 20, 50],
             "subsample": [0.7, 0.85, 1.0]},
}

info = final_info()
name = sys.argv[1] if len(sys.argv) > 1 else (info["name"] if info else "rf")
if name not in SPACES:
    print(f"'{name}' has no search space here, using 'rf' instead.")
    name = "rf"
n_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 20

X_train, y_train = load_split("train")
X_val, y_val = load_split("val")

pipe = build_pipeline(X_train, make_models()[name])
space = {param_prefix() + k: v for k, v in SPACES[name].items()}
search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=5, scoring=SEARCH_SCORING,
                            random_state=config.SEED, n_jobs=-1, verbose=1)
print(f"Tuning {name} with {n_iter} random tries x 5-fold cross-validation...")
search.fit(X_train, y_train)
best = search.best_estimator_

tr = score_model(best, X_train, y_train)
va = score_model(best, X_val, y_val)
print("\nBest settings:", {k.replace(param_prefix(), ""): v for k, v in search.best_params_.items()})
print(f"Train {MAIN_METRIC}: {tr[MAIN_METRIC]:.3f}   Val: {va[MAIN_METRIC]:.3f}   "
      f"Gap: {abs(tr[MAIN_METRIC] - va[MAIN_METRIC]):.3f}   (small gap = generalizes)")

n = len(glob.glob(f"models/{name}_tuned_v*.pkl")) + 2
fname = f"models/{name}_tuned_v{n}_{MAIN_METRIC}_{va[MAIN_METRIC]:.3f}.pkl"
joblib.dump(best, fname)
log_experiment(name, f"tuned_v{n}", tr[MAIN_METRIC], va[MAIN_METRIC], str(search.best_params_))

if is_better(va[MAIN_METRIC], info["val_score"] if info else None):
    set_final(best, name, va[MAIN_METRIC], fname)
    print(f"Better than before -> saved as models/final_model.pkl  (file: {fname})")
    # E9: choose the threshold on VALIDATION only, then freeze it (binary classification)
    if IS_CLF and hasattr(best, "predict_proba"):
        proba = best.predict_proba(X_val)
        if proba.shape[1] == 2:
            from sklearn.metrics import f1_score
            ts = np.arange(0.2, 0.81, 0.05)
            f1s = [f1_score(y_val, (proba[:, 1] >= t).astype(int), average="macro") for t in ts]
            t_best = float(ts[int(np.argmax(f1s))])
            with open("models/threshold.json", "w") as f:
                json.dump({"threshold": round(t_best, 2)}, f)
            print(f"Threshold chosen on validation: {t_best:.2f} (val {MAIN_METRIC} "
                  f"{max(f1s):.3f}). It is FROZEN now. Write it in notes.md.")
else:
    print(f"Not better than the current final model ({info['val_score']:.3f}). Kept the old one (ST6 fallback).")
print("Version saved:", fname)
