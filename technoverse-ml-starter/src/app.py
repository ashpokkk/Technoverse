"""FEEDER-24 — minimal control-room UI (Phase 0 shell).

Flow: point at a folder -> run the pipeline -> pick a station and a day ->
see demand + shed plan + trip risk -> download the three CSVs.
"""
from __future__ import annotations

import csv
import os
import sys
import time

import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checks import check_all          # noqa: E402
from pipeline import run_pipeline     # noqa: E402

STATE = {}


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def run(folder):
    t0 = time.time()
    try:
        w = run_pipeline(folder, "out")
    except Exception as exc:                       # friendly error, never a traceback in the demo
        return (gr.update(), gr.update(), f"Could not run on '{folder}': {exc}", None, None, None, {})
    elapsed = time.time() - t0
    mode = "unknown"
    if os.path.exists(os.path.join("out", "MODE.txt")):
        with open(os.path.join("out", "MODE.txt"), encoding="utf-8") as fh:
            mode = fh.readline().replace("mode:", "").strip()
    here = os.path.dirname(os.path.abspath(__file__))
    sizes = []
    for n in ("model_a_v1.pkl", "model_b_v1.pkl"):
        p = os.path.join(here, "..", "models", n)
        if os.path.exists(p):
            sizes.append(f"{n.replace('_v1.pkl', '')} {os.path.getsize(p)/1e6:.2f} MB")

    data = w["_data"]
    a = _read(w["submission_a.csv"])
    b = _read(w["submission_b.csv"])
    c = _read(w["submission_c.csv"])

    station_of = {f["feeder_id"]: f["grid_station"] for f in data["feeders"]}
    a_meta = {r["row_id"]: r for r in data["task_a_rows"]}
    b_meta = {r["row_id"]: r for r in data["task_b_rows"]}

    rows_b = []
    shed_by = {x["row_id"]: int(x["shed"]) for x in c}
    for r in b:
        m = b_meta.get(r["row_id"])
        if not m:
            continue
        rows_b.append({"station": station_of.get(m["feeder_id"], "?"),
                       "feeder": m["feeder_id"], "date": m["date"], "hour": int(m["hour"]),
                       "demand_mw": float(r["demand_mw"]),
                       "shed": shed_by.get(r["row_id"], 0)})
    rows_a = []
    for r in a:
        m = a_meta.get(r["row_id"])
        if not m:
            continue
        rows_a.append({"station": station_of.get(m["feeder_id"], "?"),
                       "feeder": m["feeder_id"], "date": m["date"],
                       "block": int(m["block"]),
                       "trip_prob": float(r["trip_prob"]),
                       "trip_flag": int(r["trip_flag"])})

    STATE["a"], STATE["b"] = rows_a, rows_b
    STATE["supply"] = {(r["grid_station"], r["date"], int(r["hour"])): float(r["available_mw"])
                       for r in data.get("supply", [])}
    ok = check_all(w, verbose=False)
    stations = sorted({x["station"] for x in rows_a} | {x["station"] for x in rows_b})
    dates = sorted({x["date"] for x in rows_a})
    status = (f"Folder: {folder}\n"
              f"{len(a)} trip rows, {len(b)} demand rows, {len(c)} shed rows\n"
              f"format check: {'PASS' if ok else 'FAIL'}\n"
              f"{len(stations)} stations, {len(dates)} target days\n"
              f"mode: {mode}   run: {elapsed:.1f} s   {' | '.join(sizes)}")
    return (gr.update(choices=stations, value=stations[0] if stations else None),
            gr.update(choices=dates, value=dates[0] if dates else None),
            status,
            w["submission_a.csv"], w["submission_b.csv"], w["submission_c.csv"],
            STATE)


def show(state, station, day):
    if not state:
        return [], [], "Run the pipeline first."
    b = [x for x in state["b"] if x["station"] == station and x["date"] == day]
    a = [x for x in state["a"] if x["station"] == station and x["date"] == day]

    demand = [[h,
               round(sum(y["demand_mw"] for y in b if y["hour"] == h), 2),
               round(state["supply"].get((station, day, h), 0.0), 2),
               round(sum(y["demand_mw"] for y in b if y["hour"] == h and not y["shed"]), 2)]
              for h in range(24)] if b else []
    demand = [row + [round(max(row[1] - row[2], 0.0), 2)] for row in demand]

    plan = [[x["feeder"], x["hour"], int(x["shed"]), round(x["demand_mw"], 2)] for x in
            sorted(b, key=lambda z: (z["feeder"], z["hour"]))]
    risk = [[x["feeder"], x["block"], round(x["trip_prob"], 3), x["trip_flag"]] for x in
            sorted(a, key=lambda z: (z["feeder"], z["block"]))]

    shed_hours = sum(1 for x in b if x["shed"])
    total_fc = sum(x["demand_mw"] for x in b)
    total_av = sum(state["supply"].get((station, day, h), 0.0) for h in range(24)) or 0.0
    short_hours = sum(1 for row in demand if row[4] > 0)
    flagged = sum(1 for x in a if x["trip_flag"])
    summary = (f"{len(b)} feeder-hours · {shed_hours} shed · {flagged} blocks flagged | "
               f"forecast {total_fc:,.0f} MW vs supply {total_av:,.0f} MW · "
               f"{short_hours} hours short")
    return (demand, plan, risk, summary)


def build():
    with gr.Blocks(title="FEEDER-24 control room") as demo:
        gr.Markdown("## FEEDER-24 — demand forecast, trip risk and shedding plan\n"
                    "Point at a folder in the `data/test` layout. Placeholder models (Phase 0 shell).")
        with gr.Row():
            folder = gr.Textbox(value="data/feeder24/test", label="Data folder", scale=3)
            go = gr.Button("Run pipeline", variant="primary", scale=1)
        status = gr.Textbox(label="Run status", lines=4, interactive=False)
        with gr.Row():
            station = gr.Dropdown(choices=[], label="Grid station")
            day = gr.Dropdown(choices=[], label="Target day")
            show_btn = gr.Button("Show this day")
        summary = gr.Textbox(label="Summary", interactive=False)
        with gr.Tab("Demand vs shed (station, hourly)"):
            demand = gr.Dataframe(headers=["hour", "forecast_mw", "available_mw", "served_mw", "short_mw"],
                                  label="per hour", interactive=False)
        with gr.Tab("Shed plan"):
            plan = gr.Dataframe(headers=["feeder", "hour", "shed", "demand_mw"], interactive=False)
        with gr.Tab("Trip risk by block"):
            risk = gr.Dataframe(headers=["feeder", "block", "trip_prob", "trip_flag"], interactive=False)
        with gr.Row():
            fa = gr.File(label="submission_a.csv")
            fb = gr.File(label="submission_b.csv")
            fc = gr.File(label="submission_c.csv")

        state = gr.State({})
        go.click(run, inputs=folder, outputs=[station, day, status, fa, fb, fc, state])
        show_btn.click(show, inputs=[state, station, day],
                       outputs=[demand, plan, risk, summary])
    return demo


if __name__ == "__main__":
    build().launch()
