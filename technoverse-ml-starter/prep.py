"""Phase 1: clean basics + split.   python prep.py
Saves: data/train.csv, data/val.csv, data/test_DO_NOT_TOUCH.csv, models/meta.json"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import config

for d in ["data/raw", "models", "results"]:      # (Git does not keep empty folders)
    os.makedirs(d, exist_ok=True)

if not os.path.exists(config.RAW_DATA):
    sys.exit(f"Put your CSV at {config.RAW_DATA} (or run: python make_sample_data.py)")

df = pd.read_csv(config.RAW_DATA)
print("Raw shape:", df.shape)
assert config.TARGET in df.columns, f"TARGET '{config.TARGET}' not found. Columns: {list(df.columns)}"

# basic cleaning
df = df.drop(columns=[c for c in config.DROP_COLS if c in df.columns])
before = len(df)
df = df.drop_duplicates()                       # E4
df = df.dropna(subset=[config.TARGET])
print(f"Removed {before - len(df)} duplicate/empty-target rows. Now: {df.shape}")
for c in df.columns:                            # booleans -> text so encoders are happy
    if df[c].dtype == bool:
        df[c] = df[c].astype(str)

# warnings that save you time
for c in df.columns.drop(config.TARGET):
    if df[c].nunique() == len(df):
        print(f"  WARNING: '{c}' looks like an ID (all values unique). Add it to DROP_COLS (E2).")
if config.TASK == "classification":
    print("\nClass balance:\n", df[config.TARGET].value_counts(normalize=True).round(3))
    enc = LabelEncoder().fit(df[config.TARGET])
    joblib.dump(enc, "models/label_encoder.pkl")
    y_enc = enc.transform(df[config.TARGET])
else:
    y_enc = df[config.TARGET]
num_feats = df.drop(columns=[config.TARGET]).select_dtypes(include="number")
try:                                              # E1: leakage hint
    corr = num_feats.corrwith(pd.Series(y_enc, index=df.index)).abs()
    for c, v in corr[corr > 0.95].items():
        print(f"  WARNING: '{c}' is almost identical to the target (corr {v:.2f}). Possible LEAKAGE (E1).")
except Exception:
    pass

# split 70 / 15 / 15  (E3: stratified for classification)
strat = df[config.TARGET] if (config.TASK == "classification"
                              and df[config.TARGET].value_counts().min() >= 3) else None
rest, test = train_test_split(df, test_size=0.15, random_state=config.SEED, stratify=strat)
strat2 = rest[config.TARGET] if strat is not None else None
train, val = train_test_split(rest, test_size=0.15 / 0.85, random_state=config.SEED, stratify=strat2)
train.to_csv("data/train.csv", index=False)
val.to_csv("data/val.csv", index=False)
test.to_csv("data/test_DO_NOT_TOUCH.csv", index=False)   # E18: do not open until Phase 5
print(f"\nSaved  train {train.shape}  val {val.shape}  test {test.shape}")

# info the demo app needs
X = train.drop(columns=[config.TARGET])
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]
meta = {
    "task": config.TASK, "target": config.TARGET, "feature_cols": X.columns.tolist(),
    "num_cols": num_cols, "cat_cols": cat_cols,
    "num_defaults": {c: float(X[c].median()) for c in num_cols},
    "cat_values": {c: sorted(X[c].dropna().astype(str).unique().tolist())[:60] for c in cat_cols},
    "cat_defaults": {c: str(X[c].mode().iloc[0]) for c in cat_cols},
}
with open("models/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Saved models/meta.json. Next: python train.py")
