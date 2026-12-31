"""Compare CADR with a single fixed detector and with an always-on ensemble.

Run: python3 tests/eval_baselines.py
"""

import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from data.generator import LABEL_SPIKE, LABEL_STEALTH, make_stream
from engine import calibration, router
from engine.pipeline import Pipeline
from models import detectors as det

SCENARIOS = ("normal", "planned", "spike", "stealth")
N = 900
SEED = 0
WARMUP = 120
WINDOW = 40
THR = 3.0
ATTACK = (LABEL_SPIKE, LABEL_STEALTH)


class Runner:
    """A fixed set of detectors, always on, without regime handling."""

    def __init__(self, names):
        self.names = list(names)
        self.dets = det.build_detectors(seed=SEED)
        self.cal = {n: calibration.Calibrator() for n in self.names}
        self.win = collections.deque(maxlen=WINDOW)
        self.rows = []
        self.scores = []

    def run(self, data):
        """Return the alert flag per sample."""
        alerts = np.zeros(len(data), dtype=bool)
        for i, x in enumerate(data):
            self.win.append(x)
            self.rows.append(x)
            if len(self.rows) <= WARMUP:
                if len(self.rows) == WARMUP:
                    self._fit()
                continue
            window = np.array(self.win)
            tilde = []
            for name in self.names:
                tilde.append(self.cal[name].push(name, self.dets[name].score(window)))
            self.scores.append(tilde)
            if float(np.mean(tilde)) > THR:
                alerts[i] = True
        return alerts

    def _fit(self):
        rows = np.array(self.rows)
        for name in self.names:
            self.dets[name].refit(rows)


def cadr_run(scenario):
    pipe = Pipeline(scenario=scenario, seed=SEED, n=N)
    alerts = np.zeros(N, dtype=bool)
    steps = []
    while True:
        step = pipe.step()
        if step is None:
            break
        steps.append(step)
        if step["alert"]:
            alerts[step["t"]] = True
    return pipe, alerts, steps


def score(alerts, label):
    """Precision, recall and F1 against the scenario labels."""
    attack = np.isin(label, ATTACK)
    tp = int((alerts & attack).sum())
    fp = int((alerts & ~attack).sum())
    fn = int((~alerts & attack).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return tp, fp, fn, precision, recall, f1


def table(rows):
    head = ("system", "alerts", "TP", "FP", "recall", "F1", "cost/step", "saved", "shift FAs")
    widths = [22, 7, 6, 6, 7, 6, 10, 7, 10]
    line = "  ".join("%-*s" % (w, h) for w, h in zip(widths, head))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join("%-*s" % (w, v) for w, v in zip(widths, r)))


def main():
    labels = {}
    streams = {}
    for scenario in SCENARIOS:
        _, data, label = make_stream(n=N, scenario=scenario, seed=SEED)
        streams[scenario] = data
        labels[scenario] = label

    rows = []

    # CADR, the full router
    cadr = {}
    for scenario in SCENARIOS:
        pipe, alerts, steps = cadr_run(scenario)
        cadr[scenario] = (pipe, alerts, steps)
    tp = fp = fn = 0
    shift_fas = 0
    cost = 0.0
    for scenario in SCENARIOS:
        pipe, alerts, steps = cadr[scenario]
        a, b, c, p, r, f = score(alerts, labels[scenario])
        tp += a
        fp += b
        fn += c
        cost += pipe.cost_sum / max(pipe.cost_steps, 1)
        planned = labels[scenario] == 1
        shift_fas += int((alerts & planned).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    saved = 100.0 * (1.0 - (cost / len(SCENARIOS)) / router.FULL_COST)
    rows.append(("CADR (router)", tp + fp, tp, fp, "%.3f" % recall, "%.3f" % f1,
                 "%.1f" % (cost / len(SCENARIOS)), "%.0f%%" % saved, shift_fas))

    # one fixed detector, always on
    best = None
    for name in ("zscore", "pca", "iforest", "autoencoder"):
        runner = Runner([name])
        t = f = n = 0
        fas = 0
        c = 0.0
        for scenario in SCENARIOS:
            alerts = runner.run(streams[scenario])
            a, b, cc, p, r, ff = score(alerts, labels[scenario])
            t += a
            f += b
            n += cc
            fas += int((alerts & (labels[scenario] == 1)).sum())
            c += det.build_detectors()[name].cost
        pr = t / (t + f) if t + f else 0.0
        rc = t / (t + n) if t + n else 0.0
        f1s = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        saved = 100.0 * (1.0 - (c / len(SCENARIOS)) / router.FULL_COST)
        rows.append(("single: %s" % name, t + f, t, f, "%.3f" % rc, "%.3f" % f1s,
                     "%.1f" % (c / len(SCENARIOS)), "%.0f%%" % saved, fas))
        if best is None or f1s > best[0]:
            best = (f1s, name, t + f, t, f, rc, f1s, c / len(SCENARIOS), saved, fas)

    # always on full ensemble
    runner = Runner(["zscore", "pca", "iforest", "autoencoder"])
    t = f = n = 0
    fas = 0
    for scenario in SCENARIOS:
        alerts = runner.run(streams[scenario])
        a, b, cc, p, r, ff = score(alerts, labels[scenario])
        t += a
        f += b
        n += cc
        fas += int((alerts & (labels[scenario] == 1)).sum())
    pr = t / (t + f) if t + f else 0.0
    rc = t / (t + n) if t + n else 0.0
    f1s = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    saved = 100.0 * (1.0 - (router.FULL_COST / router.FULL_COST))
    rows.append(("always-on ensemble", t + f, t, f, "%.3f" % rc, "%.3f" % f1s,
                 "%.1f" % router.FULL_COST, "0%", fas))

    print()
    table(rows)
    print()
    print("best single fixed detector: %s (F1 %.3f)" % (best[1], best[0]))

    print()
    print("CADR per scenario")
    print("scenario          alerts  TP  FP  modes used          cost/step")
    for scenario in SCENARIOS:
        pipe, alerts, steps = cadr[scenario]
        a, b, c, p, r, f = score(alerts, labels[scenario])
        modes = collections.Counter(s["active_mode"] for s in steps)
        spent = pipe.cost_sum / max(pipe.cost_steps, 1)
        print("%-16s %6d %3d %3d  %-20s %.1f"
              % (scenario, int(alerts.sum()), a, b,
                 " ".join("%s:%d" % (m, n) for m, n in sorted(modes.items())), spent))


if __name__ == "__main__":
    main()
