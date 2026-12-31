import time
import numpy as np
from collections import deque

from schema import make_step
from models.detectors import ZDet, PcaDet, IfDet
from engine.drift_monitor import Monitor
from engine.calibration import Calib
from engine.router import want_mode
from engine.stability import Stability
from engine.feedback import Trust

WIN = 64
THR = 3.2
THR_SINGLE = 5.0
SUSP_CREDIT = 30
CREDIT_CAP = 60
IF_CORROB = 1.2
ALL_COST = 7.0
SCALE = {"zscore": 1.0, "pca": 5.0, "iforest": 10.0}
MODE_SET = {"A": ["zscore"], "B": ["zscore", "pca"], "C": ["zscore", "pca", "iforest"]}
COOL_STEPS = 40
AUTO_STEPS = 40


class Pipeline:
    def __init__(self, seed=7, budget=50):
        self.seed = seed
        self.budget = budget
        self.z = ZDet()
        self.p = PcaDet()
        self.f = IfDet(seed)
        self.det = {"zscore": self.z, "pca": self.p, "iforest": self.f}
        self.trust = Trust()
        self.stab = Stability()
        self.reset()

    def reset(self):
        self.mon = Monitor()
        self.cal = Calib()
        self.shadow_cal = Calib()
        self.buf = deque(maxlen=WIN)
        self.mode = "A"
        self.t = 0
        self.suppressed = 0
        self.cool = 0
        self.hot = 0
        self.susp_credit = 0
        self.pending_since = None
        self.pending_active = None
        self.step_ms = 0.0

    def resolve(self, r):
        if self.pending_active:
            self.trust.update(self.pending_active, r)
        self.pending_since = None
        self.pending_active = None

    def _score_set(self, names, win, cal):
        out = {}
        for nm in names:
            raw = self.det[nm].score(win) * SCALE[nm]
            cal.add(nm, raw)
            if cal.ready(nm):
                out[nm] = cal.tilde(nm, raw)
        return out

    def step(self, x):
        t0 = time.perf_counter()
        x = np.asarray(x, dtype=float)
        self.buf.append(x)
        self.t += 1
        if self.cool > 0:
            self.cool -= 1

        if len(self.buf) < WIN:
            regime = self.mon.step(x, None)
            self.step_ms = (time.perf_counter() - t0) * 1000
            return make_step(
                t=self.t, sensors=list(x), regime=regime, active_mode="A",
                active_detectors=MODE_SET["A"], calibrated_scores={},
                combined_score=0.0, threshold=THR, alert=False,
                trust_weights=self.trust.weights(MODE_SET["A"]),
                cost_saved_pct=100 * (1 - 1 / ALL_COST),
                false_alarms_suppressed=self.suppressed,
                switches_prevented=self.stab.prevented,
                detector_costs={k: d.cost for k, d in self.det.items()},
            )

        win = np.array(self.buf)
        regime = self.mon.step(x, win)
        if regime == "Planned_Shift":
            self.mon.resync(win)
            self.cal.reset_all()
            self.cool = COOL_STEPS

        names = MODE_SET[self.mode]
        cal_done = self._score_set(names, win, self.cal)
        w = self.trust.weights([k for k in names if k in cal_done])
        s = sum(w[k] * cal_done[k] for k in cal_done) if cal_done else 0.0

        shadow = self._score_set(MODE_SET["C"], win, self.shadow_cal)
        s_shadow = sum(shadow.values()) / len(shadow) if shadow else 0.0

        self.susp_credit = max(0, min(CREDIT_CAP,
                                      self.susp_credit + (1 if regime == "Suspicious_Drift" else -1)))
        tilt_max = max(cal_done.values()) if cal_done else 0.0
        cand = (s > THR or tilt_max > THR_SINGLE
                or (self.susp_credit >= SUSP_CREDIT and self.mode == "C"
                    and cal_done.get("iforest", 0.0) > IF_CORROB))
        gated = regime == "Planned_Shift" or self.cool > 0
        if cand and not gated:
            self.hot += 1
        else:
            self.hot = 0
        alert = self.hot >= 2
        if alert and self.pending_since is None:
            self.pending_since = self.t
            self.pending_active = list(cal_done)
        if self.pending_since is not None and self.t - self.pending_since >= AUTO_STEPS:
            r = 1.0 if np.mean([cal_done[k] for k in self.pending_active if k in cal_done] or [0]) > 0 else 0.0
            self.resolve(r)
        if s_shadow > THR and not alert:
            self.suppressed += 1

        self.trust.set_drift(regime == "Suspicious_Drift")
        dis = float(np.ptp(list(cal_done.values()))) if len(cal_done) > 1 else 0.0
        want = want_mode(regime, tilt_max, dis, self.budget)
        self.mode = self.stab.step(self.mode, want)

        active_cost = sum(self.det[k].cost for k in names)
        self.step_ms = (time.perf_counter() - t0) * 1000
        return make_step(
            t=self.t, sensors=list(x), regime=regime, active_mode=self.mode,
            active_detectors=list(names), calibrated_scores=cal_done,
            combined_score=float(s), threshold=THR, alert=bool(alert),
            trust_weights=w,
            cost_saved_pct=100 * (1 - active_cost / ALL_COST),
            false_alarms_suppressed=self.suppressed,
            switches_prevented=self.stab.prevented,
            detector_costs={k: d.cost for k, d in self.det.items()},
        )
