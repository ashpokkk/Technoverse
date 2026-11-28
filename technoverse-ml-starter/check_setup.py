"""Run this first:  python check_setup.py"""
import importlib
import sys

print("Python:", sys.version.split()[0])
ok = True
for lib in ["pandas", "numpy", "sklearn", "xgboost", "lightgbm", "joblib", "gradio", "matplotlib"]:
    try:
        m = importlib.import_module(lib)
        print(f"  OK   {lib:12s} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  MISSING {lib}  ->  pip install -r requirements.txt   ({e.__class__.__name__})")
print("\nAll good! You are ready." if ok else "\nFix the MISSING items above, then run this again.")
