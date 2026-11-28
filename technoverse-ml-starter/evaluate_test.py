"""Phase 5 ONLY: run the frozen model on the test set ONCE.   python evaluate_test.py
Do not run this while you are still changing the model!"""
import joblib

import config
from common import MAIN_METRIC, final_info, load_split, load_threshold, score_model

print("This opens the TEST set. Run it ONCE, after the model and threshold are frozen.")
if input("Type YES to continue: ").strip() != "YES":
    raise SystemExit("Cancelled. Good, keep tuning on validation.")

model = joblib.load("models/final_model.pkl")
thr = load_threshold()
lines = [f"Final model: {final_info()}", f"Threshold: {thr}", ""]
for split in ["train", "val", "test"]:
    X, y = load_split(split)
    s = score_model(model, X, y, thr)
    lines.append(f"{split:6s} " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))
lines.append("\nBig gaps between train and test = overfitting. Write these numbers in notes.md.")
text = "\n".join(lines)
print("\n" + text)
with open("results/test_report.txt", "w") as f:
    f.write(text)
print("\nSaved to results/test_report.txt")
