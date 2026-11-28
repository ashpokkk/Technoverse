"""Shared helpers. You normally never edit this file."""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor

import config

IS_CLF = config.TASK == "classification"
SEED = config.SEED
MAIN_METRIC = "f1_macro" if IS_CLF else "rmse"      # judged on validation
SEARCH_SCORING = "f1_macro" if IS_CLF else "neg_root_mean_squared_error"


def higher_is_better():
    return IS_CLF


def is_better(new, old):
    if old is None:
        return True
    return new > old if IS_CLF else new < old


# ---------- data ----------
def load_meta():
    with open("models/meta.json") as f:
        return json.load(f)


def load_encoder():
    return joblib.load("models/label_encoder.pkl")


def get_xy(df):
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    if IS_CLF:
        y = load_encoder().transform(y)
    return X, y


def load_split(name):
    path = {"train": "data/train.csv", "val": "data/val.csv",
            "test": "data/test_DO_NOT_TOUCH.csv"}[name]
    return get_xy(pd.read_csv(path))


# ---------- models ----------
def make_models():
    if IS_CLF:
        return {
            "dummy": DummyClassifier(strategy="most_frequent"),
            "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "rf": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                         random_state=SEED, n_jobs=-1),
            "xgb": XGBClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, verbosity=0),
            "lgbm": LGBMClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1, verbose=-1),
        }
    return {
        "dummy": DummyRegressor(strategy="mean"),
        "ridge": Ridge(),
        "rf": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        "xgb": XGBRegressor(n_estimators=200, random_state=SEED, n_jobs=-1, verbosity=0),
        "lgbm": LGBMRegressor(n_estimators=200, random_state=SEED, n_jobs=-1, verbose=-1),
    }


def make_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), cat),
    ])


def build_pipeline(X, estimator):
    """Preprocessing + model in ONE object (E11), so the app uses the same steps."""
    pipe = Pipeline([("prep", make_preprocessor(X)), ("model", estimator)])
    if (not IS_CLF) and config.LOG_TARGET:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def param_prefix():
    return "regressor__model__" if ((not IS_CLF) and config.LOG_TARGET) else "model__"


def inner_pipeline(model):
    return model.regressor_ if hasattr(model, "regressor_") else model


# ---------- threshold (binary only) ----------
def load_threshold():
    if os.path.exists("models/threshold.json"):
        with open("models/threshold.json") as f:
            return json.load(f)["threshold"]
    return None


def predict_labels(model, X, threshold=None):
    if IS_CLF and threshold is not None and hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 2:
            return (proba[:, 1] >= threshold).astype(int)
    return model.predict(X)


# ---------- scoring ----------
def score_model(model, X, y, threshold=None):
    pred = predict_labels(model, X, threshold)
    if IS_CLF:
        out = {"f1_macro": f1_score(y, pred, average="macro"),
               "accuracy": accuracy_score(y, pred)}
        try:
            proba = model.predict_proba(X)
            out["roc_auc"] = (roc_auc_score(y, proba[:, 1]) if proba.shape[1] == 2
                              else roc_auc_score(y, proba, multi_class="ovr"))
        except Exception:
            out["roc_auc"] = float("nan")
        return out
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))), "r2": r2_score(y, pred)}


# ---------- saving ----------
def log_experiment(name, version, train_score, val_score, extra=""):
    os.makedirs("results", exist_ok=True)
    path = "results/experiments.csv"
    row = pd.DataFrame([{"model": name, "version": version,
                         f"train_{MAIN_METRIC}": round(train_score, 4),
                         f"val_{MAIN_METRIC}": round(val_score, 4),
                         "notes": extra}])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def final_info():
    if os.path.exists("models/final_info.json"):
        with open("models/final_info.json") as f:
            return json.load(f)
    return None


def set_final(model, name, val_score, filename):
    joblib.dump(model, "models/final_model.pkl")
    with open("models/final_info.json", "w") as f:
        json.dump({"name": name, "val_score": val_score, "file": filename}, f)
