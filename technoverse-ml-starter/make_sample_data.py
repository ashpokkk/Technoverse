"""Makes a practice dataset so you can test everything before competition day.
   python make_sample_data.py          -> classification (customer churn)
   python make_sample_data.py reg      -> regression (house prices)
   (for reg, also set TARGET = "price" and TASK = "regression" in config.py)"""
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1500
mode = sys.argv[1] if len(sys.argv) > 1 else "clf"

if mode == "reg":
    df = pd.DataFrame({
        "house_id": np.arange(n),
        "area": rng.normal(1500, 400, n).round(0),
        "bedrooms": rng.integers(1, 6, n),
        "age_years": rng.integers(0, 60, n),
        "city": rng.choice(["Lahore", "Karachi", "Islamabad"], n),
    })
    base = df.area * 90 + df.bedrooms * 20000 - df.age_years * 1500
    base += df.city.map({"Lahore": 0, "Karachi": -20000, "Islamabad": 60000})
    df["price"] = (base * rng.lognormal(0, 0.1, n)).round(0)
    df.loc[rng.choice(n, 60, replace=False), "area"] = np.nan
    print('Regression sample saved. In config.py set: TARGET="price", TASK="regression", DROP_COLS=["house_id"]')
else:
    df = pd.DataFrame({
        "customer_id": np.arange(n),
        "age": rng.integers(18, 70, n),
        "income": rng.normal(50000, 15000, n).round(0),
        "city": rng.choice(["Lahore", "Karachi", "Islamabad"], n),
        "plan": rng.choice(["basic", "standard", "premium"], n, p=[0.5, 0.3, 0.2]),
        "tenure_months": rng.integers(1, 72, n),
        "support_calls": rng.poisson(2, n),
    })
    z = 0.5 * df.support_calls - 0.04 * df.tenure_months + (df.plan == "basic") * 0.8 - 0.5
    p = 1 / (1 + np.exp(-z))
    df["churn"] = np.where(rng.random(n) < p, "Yes", "No")
    df.loc[rng.choice(n, 80, replace=False), "income"] = np.nan
    print("Classification sample saved. config.py is already set up for it.")

import os
os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/data.csv", index=False)
print("Saved to data/raw/data.csv  ->", df.shape)
