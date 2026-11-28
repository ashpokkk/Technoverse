# TechnoVerse ML Starter Kit

Works for table data (CSV): classification or regression. Edit only **config.py** for a new dataset.

## 1. One-time setup (about 10 minutes)

Open this folder in VS Code (File > Open Folder), then open the terminal (Ctrl + `).

**Windows (PowerShell):**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py
```

**Mac / Linux:**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python check_setup.py
```

If PowerShell blocks activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

If VS Code says a library is missing: press Ctrl+Shift+P > "Python: Select Interpreter" > choose the one inside `.venv`.

VS Code extensions to install: **Python**, **Jupyter**, **Live Share**.

Optional (only if you have time): `pip install -r requirements-optional.txt`

## 2. Practice run on sample data (about 5 minutes)

```
python make_sample_data.py
python profile_data.py
python prep.py
python train.py
python app.py
```
Open the link it prints (http://127.0.0.1:7860). That is a working MVP already.

## 3. Competition-day order

| Step | Command | What it does |
|---|---|---|
| 0 | Edit **config.py** | Set RAW_DATA, TARGET, TASK, DROP_COLS. Put the CSV in data/raw/ |
| 1 | `python profile_data.py` | Look at the data (CC1) |
| 2 | `python prep.py` | Clean basics + split 70/15/15. Prints warnings about IDs and leakage |
| 3 | `python train.py` | Dummy + 4 models, compared on validation. Best one becomes the demo model |
| 4 | `python app.py` | Demo app, built from your columns automatically (do this EARLY) |
| 5 | `python tune.py` | Real tuning. Run again with `python tune.py xgb 30` or `lgbm` or `rf` |
| 6 | `python evaluate_test.py` | Test set, ONCE, at the end (asks you to type YES) |

Optional: `python lazy_try.py` ranks about 30 models (needs lazypredict).

## 4. Where things are saved

- `models/` every version, with the score in the file name. `final_model.pkl` = the current best (the app loads this).
- `results/experiments.csv` auto log of every run. Copy the best rows into notes.md.
- `data/test_DO_NOT_TOUCH.csv` leave it alone until Phase 5.

## 5. Rules built into this kit

- Split once, same files for both teammates. Seed is always 42.
- Models are chosen on **validation**. The threshold (binary tasks) is chosen on validation and frozen in models/threshold.json.
- `tune.py` never overwrites old versions, and only replaces final_model.pkl if validation improves.

## 6. Common problems

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate .venv, run `pip install -r requirements.txt` |
| `TARGET not found` | Check the exact spelling of the column in config.py |
| App shows "Please fill in..." | A numeric box is empty. Fill it |
| Target has text labels | Fine, they are handled automatically |
| Very slow tuning | Use a smaller number: `python tune.py rf 10` |
| Many text columns with thousands of values | Add them to DROP_COLS for now |
