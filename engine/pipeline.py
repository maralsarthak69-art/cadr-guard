"""The only place where modules 1 to 6 are wired together.

The pipeline walks one scenario sample by sample and returns one step-state
dict per sample, as defined in schema.py.
"""

import collections

import numpy as np

import schema
from data.generator import make_stream
from engine import calibration, drift_monitor, feedback, router, stability
from models import detectors as det

WINDOW = 40
WARMUP = 120
THR = 3.0
SETTLE = 45


class Pipeline:
    """One scenario through the router.

    step() returns the step-state dict for the next sample.
    """

    def __init__(self, scenario="normal", seed=0, n=900, budget=router.FULL_COST,
                 thr=THR, warmup=WARMUP):
        self.scenario = scenario
        self.seed = seed
        self.n = n
        self.warmup = warmup
        self.thr = thr
        self.t, self.data, self.label = make_stream(n=n, scenario=scenario, seed=seed)

        self.i = 0
        self.raw = []
        self.win = collections.deque(maxlen=WINDOW)
        self.dets = det.build_detectors(seed=seed)
        self.shadow = det.build_detectors(seed=seed)
        self.drift = drift_monitor.DriftMonitor()
        self.cal = calibration.Calibrator()
        self.shadow_cal = calibration.Calibrator(fixed=True)
        self.router = router.Router(budget=budget, thr=thr)
        self.trust = feedback.Feedback(list(self.dets.keys()))
        self.stab = stability.Stability()

        self.ready = False
        self.last_regime = "Normal"
        self._prev_cal = {}
        self.alerts = []
        self.last_alert = None
        self.cost_sum = 0.0
        self.cost_steps = 0
        self.false_suppressed = 0
        self.shift_timer = 0

    # warmup and baselines

    def _start(self):
        """Fit every detector on the warmup window and freeze the baseline."""
        rows = np.array(self.raw[:self.warmup])
        for d in list(self.dets.values()) + list(self.shadow.values()):
            d.refit(rows)
        self.drift.refit(rows)

        # reference scores for the no regime handling baseline
        ref_rows = np.array(self.raw[:self.warmup])
        for name, d in self.shadow.items():
            scores = []
            for k in range(max(self.warmup - 60, 0), self.warmup):
                window = ref_rows[max(k - WINDOW + 1, 0):k + 1]
                scores.append(d.score(window))
            self.shadow_cal.set_ref(name, scores)
        self.ready = True

    def _refit(self, rows):
        """Adopt the new baseline after a confirmed normal regime change."""
        for d in self.dets.values():
            d.refit(rows)
        self.drift.refit(rows)
        self.cal.reset()

    # one step

    def step(self):
        """Advance one sample and return the step-state dict."""
        if self.i >= self.n:
            return None

        idx = self.i
        x = self.data[self.i]
        self.i += 1
        self.raw.append(x)
        self.win.append(x)
        rows = np.array(self.win)

        feats = det.window_features(rows)
        regime, level = self.drift.update(rows, feats, x)
        self.trust.set_drift(level)

        if regime != self.last_regime:
            if regime == "Planned_Shift" and self.ready:
                # let the window fill with the new setpoint before the
                # baseline is updated, otherwise the old level stays
                self.shift_timer = SETTLE
            self.last_regime = regime

        if self.shift_timer > 0:
            self.shift_timer -= 1
            if self.shift_timer == 0:
                self._refit(rows)

        if not self.ready:
            if len(self.raw) >= self.warmup:
                self._start()
            return schema.new_step(t=idx, sensors=list(x), regime=regime,
                                   threshold=self.thr)

        # level 1 always runs the cheap tier
        cal = {}
        raw_scores = {}
        for name in router.MODE_DETECTORS["A"]:
            raw_scores[name] = self.dets[name].score(rows)
            cal[name] = self.cal.push(name, raw_scores[name])

        spread = self._spread()
        desired = self.router.decide(cal, level, regime, spread, self.stab.mode)
        weights = self.trust.weights()

        # probe the requested mode so the hysteresis has evidence to compare
        if desired != self.stab.mode:
            for name in router.MODE_DETECTORS[desired]:
                if name not in raw_scores:
                    raw_scores[name] = self.dets[name].score(rows)
                    cal[name] = self.cal.push(name, raw_scores[name])

        evidence = {m: self._evidence(m, cal, weights)
                    for m in router.MODE_DETECTORS}
        mode, _prevented = self.stab.update(desired, evidence)
        self.router.ran_deep(mode)

        # run the detectors of the mode we are really in
        for name in router.MODE_DETECTORS[mode]:
            if name not in raw_scores:
                raw_scores[name] = self.dets[name].score(rows)
                cal[name] = self.cal.push(name, raw_scores[name])

        active = [n for n in router.MODE_DETECTORS[mode] if self.cal.ready(n)]
        combined = self._fuse(active, cal, weights)
        if self.drift.drift_alarm:
            # a drift that ADWIN accepted is an alarm on its own, the detector
            # scores alone would fade once the calibration follows the drift
            combined = max(combined, self.thr * 1.2)
        alert = bool(combined > self.thr and regime != "Planned_Shift")

        raised = {n: cal.get(n, 0.0) > self.thr for n in active}
        if alert:
            self._record_alert(active, cal, raised, combined)

        # baseline without regime handling, used for the suppressed counter
        shadow_alert = self._shadow_alert(rows)
        if shadow_alert and regime == "Planned_Shift" and not alert:
            self.false_suppressed += 1

        self._prev_cal = dict(cal)

        spent = sum(self.dets[n].cost for n in raw_scores)
        self.cost_sum += spent
        self.cost_steps += 1
        saved = 100.0 * (1.0 - (self.cost_sum / self.cost_steps) / router.FULL_COST)

        cal = {n: float(np.clip(v, -20.0, 20.0)) for n, v in cal.items()}
        return schema.new_step(
            t=idx,
            sensors=list(x),
            regime=regime,
            active_mode=mode,
            active_detectors=list(active),
            calibrated_scores={n: cal[n] for n in active},
            combined_score=combined,
            threshold=self.thr,
            alert=alert,
            trust_weights=weights,
            cost_saved_pct=saved,
            false_alarms_suppressed=self.false_suppressed,
            switches_prevented=self.stab.prevented,
        )

    # helpers

    def _spread(self):
        """Disagreement between the detectors that have evidence.

        Only detectors with a real signal are compared, otherwise a quiet
        detector would look like a disagreement.
        """
        vals = [v for v in self._prev_cal.values() if v > 1.0]
        if len(vals) < 2:
            return 0.0
        return max(vals) - min(vals)

    def _evidence(self, mode, cal, weights):
        """Trust weighted confidence of a mode."""
        names = [n for n in router.MODE_DETECTORS[mode]]
        num = sum(weights[n] * cal.get(n, 0.0) for n in names)
        den = sum(weights[n] for n in names)
        return num / den if den > 0 else 0.0

    def _fuse(self, active, cal, weights):
        """S = sum(w * score_tilde) over the detectors that are running."""
        num = sum(weights[n] * cal[n] for n in active)
        den = sum(weights[n] for n in active)
        return num / den if den > 0 else 0.0

    def _record_alert(self, active, cal, raised, combined=0.0):
        rec = {"t": self.i, "active": list(active), "scores": dict(cal),
               "raised": dict(raised), "score": combined}
        self.alerts.append(rec)
        self.last_alert = rec
        self.trust.update(active, cal, raised, verdict=None)

    def _shadow_alert(self, rows):
        """Always-on ensemble without regime handling."""
        if not self.shadow_cal.ref:
            return False
        vals = []
        for name, d in self.shadow.items():
            vals.append(self.shadow_cal.tilde(name, d.score(rows)))
        if not vals:
            return False
        return bool(sum(vals) / len(vals) > self.thr)

    def apply_verdict(self, verdict):
        """Analyst feedback on the alert that is on screen.

        verdict 1 means a confirmed attack, 0 means a false alarm. Only the
        detectors that were active at that alert are touched.
        """
        if self.last_alert is None:
            return False
        self.trust.update(self.last_alert["active"], self.last_alert["scores"],
                          self.last_alert["raised"], verdict=verdict)
        self.last_alert["verdict"] = verdict
        return True
