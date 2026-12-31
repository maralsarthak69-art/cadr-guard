import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from collections import deque

import numpy as np
import pandas as pd

from data.generator import make_stream
from engine.pipeline import Pipeline, THR, SCALE, WIN
from engine.calibration import Calib
from models.detectors import ZDet, PcaDet, IfDet

N = 700
SEED = 7
SCENARIOS = [("Normal", 300), ("Planned_Shift", 250), ("Spike", 300), ("Stealthy", 150)]
ALL_COST = 7.0


def run_fixed(scen, start, names):
    dets = {"zscore": ZDet(), "pca": PcaDet(), "iforest": IfDet(SEED)}
    cal = Calib()
    buf = deque(maxlen=WIN)
    _, data, label = make_stream(N, scen, start, SEED)
    alerts = []
    for t, x in enumerate(data):
        buf.append(np.asarray(x, float))
        if len(buf) < WIN:
            continue
        win = np.array(buf)
        scores = {}
        for nm in names:
            raw = dets[nm].score(win) * SCALE[nm]
            cal.add(nm, raw)
            if cal.ready(nm):
                scores[nm] = cal.tilde(nm, raw)
        s = sum(scores.values()) / len(names) if scores else 0.0
        if s > THR:
            alerts.append(t)
    return alerts, label


def run_cadr(scen, start, budget=50, instant=False):
    pip = Pipeline(seed=SEED, budget=budget)
    if instant:
        pip.stab.step = lambda cur, want: want
    _, data, label = make_stream(N, scen, start, SEED)
    steps = [pip.step(x) for x in data]
    return steps, label


def metrics(alerts, label):
    attack = [t for t in alerts if label[t] in (2, 3)]
    return {
        "attack caught": "yes" if attack else "no",
        "first hit t": attack[0] if attack else "-",
        "false alarms (shift)": sum(1 for t in alerts if label[t] == 1),
        "false alarms (normal)": sum(1 for t in alerts if label[t] == 0),
    }


def main():
    rows = []
    for scen, start in SCENARIOS:
        steps, label = run_cadr(scen, start)
        alerts = [s["t"] - 1 for s in steps if s["alert"]]
        m = metrics(alerts, label)
        cost = np.mean([7 * (1 - s["cost_saved_pct"] / 100) for s in steps])
        switches = sum(1 for a, b in zip(steps, steps[1:]) if a["active_mode"] != b["active_mode"])
        rows.append({"strategy": "CADR", "scenario": scen, "cost/step": round(cost, 2),
                     "saved %": round(100 * (1 - cost / ALL_COST)), **m,
                     "mode switches": switches})
        for nm in ["zscore", "pca", "iforest"]:
            alerts_f, _ = run_fixed(scen, start, [nm])
            m = metrics(alerts_f, label)
            rows.append({"strategy": f"{nm} alone", "scenario": scen, "cost/step": ZDet().cost if nm == "zscore" else (PcaDet().cost if nm == "pca" else IfDet(0).cost),
                         "saved %": 0, **m, "mode switches": 0})
        alerts_f, _ = run_fixed(scen, start, ["zscore", "pca", "iforest"])
        m = metrics(alerts_f, label)
        rows.append({"strategy": "always-on ensemble", "scenario": scen, "cost/step": 7,
                     "saved %": 0, **m, "mode switches": 0})

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(pathlib.Path(__file__).parent / "eval_results.csv", index=False)

    steps_cadr = {scen: run_cadr(scen, start)[0] for scen, start in SCENARIOS}
    steps_fast = {scen: run_cadr(scen, start, instant=True)[0] for scen, start in SCENARIOS}
    sw_hyst = sum(1 for scen in steps_cadr
                  for a, b in zip(steps_cadr[scen], steps_cadr[scen][1:])
                  if a["active_mode"] != b["active_mode"])
    sw_fast = sum(1 for scen in steps_fast
                  for a, b in zip(steps_fast[scen], steps_fast[scen][1:])
                  if a["active_mode"] != b["active_mode"])
    prevented = sum(s["switches_prevented"] for scen in steps_cadr for s in steps_cadr[scen])
    print(f"\nhysteresis: {sw_hyst} mode switches with vs {sw_fast} without "
          f"({prevented} flaps absorbed by hysteresis)")

    saved_total = np.mean([s["cost_saved_pct"] for scen in steps_cadr for s in steps_cadr[scen]])
    print(f"CADR average compute saved vs always-on ensemble: {saved_total:.1f}%")


if __name__ == "__main__":
    main()
