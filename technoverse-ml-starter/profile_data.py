"""CC1: quick look at the data.   python profile_data.py"""
import pandas as pd

import config

df = pd.read_csv(config.RAW_DATA)
print("Shape:", df.shape)
print("\nColumn types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())
if config.TARGET in df.columns:
    print("\nTarget column:", config.TARGET)
    print(df[config.TARGET].value_counts(normalize=True).head(10) if config.TASK == "classification"
          else df[config.TARGET].describe())
try:
    from ydata_profiling import ProfileReport
    ProfileReport(df, minimal=True).to_file("data/report.html")
    print("\nFull report saved to data/report.html (open it in your browser)")
except ImportError:
    print("\n(Optional: pip install ydata-profiling for a full HTML report)")
