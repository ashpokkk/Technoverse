"""The demo app.   python app.py   -> opens a web page at http://127.0.0.1:7860
It builds its input boxes automatically from your data, so it works for ANY dataset.
It loads models/final_model.pkl, so swapping in a better model = just replacing that file (E12)."""
import joblib
import numpy as np
import pandas as pd

import config
from common import IS_CLF, inner_pipeline, load_encoder, load_meta, load_threshold

meta = load_meta()
model = joblib.load("models/final_model.pkl")
threshold = load_threshold()
encoder = load_encoder() if IS_CLF else None
COLS = meta["feature_cols"]


def top_features(k=3):
    """CC6: which inputs does the model rely on most?"""
    try:
        pipe = inner_pipeline(model)
        names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
        est = pipe.named_steps["model"]
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_)
        else:
            imp = np.abs(np.atleast_2d(est.coef_)).mean(axis=0)
        order = np.argsort(imp)[::-1][:k]
        return "The model relies mostly on: " + ", ".join(names[i] for i in order)
    except Exception:
        return ""


TOP_TEXT = top_features()


def predict(*values):
    row = dict(zip(COLS, values))
    missing = [c for c in meta["num_cols"] if row[c] is None]       # ST5: protect the app
    if missing:
        return "Please fill in: " + ", ".join(missing), ""
    df = pd.DataFrame([row])
    try:
        if not IS_CLF:
            return f"Predicted {config.TARGET}: {float(model.predict(df)[0]):,.2f}", TOP_TEXT
        proba = model.predict_proba(df)[0]
        if len(proba) == 2:
            t = threshold if threshold is not None else 0.5
            idx = int(proba[1] >= t)
            label = encoder.inverse_transform([idx])[0]
            pos = encoder.inverse_transform([1])[0]
            return f"{label}  (probability of '{pos}': {proba[1]:.0%})", TOP_TEXT
        idx = int(np.argmax(proba))
        return f"{encoder.inverse_transform([idx])[0]}  (confidence {proba[idx]:.0%})", TOP_TEXT
    except Exception as e:
        return f"Could not predict. Please check the inputs. ({e.__class__.__name__})", ""


def build_demo():
    import gradio as gr
    inputs = []
    for c in COLS:
        if c in meta["num_cols"]:
            inputs.append(gr.Number(label=c, value=meta["num_defaults"][c]))
        else:
            inputs.append(gr.Dropdown(choices=meta["cat_values"][c], value=meta["cat_defaults"][c], label=c))
    examples = []                                                     # E13: one-click examples
    try:
        val = pd.read_csv("data/val.csv").head(3)
        for _, r in val.iterrows():
            ex = []
            for c in COLS:
                v = r[c]
                if c in meta["num_cols"]:
                    ex.append(float(meta["num_defaults"][c] if pd.isna(v) else v))
                else:
                    ex.append(meta["cat_defaults"][c] if pd.isna(v) else str(v))
            examples.append(ex)
    except Exception:
        pass
    return gr.Interface(fn=predict, inputs=inputs,
                        outputs=[gr.Textbox(label="Prediction"), gr.Textbox(label="Why (top features)")],
                        title=f"ML Predictor: {config.TARGET}",
                        description="Enter the values and click Submit. The trained model makes the prediction.",
                        examples=examples or None, flagging_mode="never")


if __name__ == "__main__":
    build_demo().launch()
