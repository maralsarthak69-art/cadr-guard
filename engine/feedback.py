"""Trust weights from analyst feedback and label free proxies."""

import numpy as np

A_BASE = 0.05
A_MAX = 0.35
DRIFT_BOOST = 3.0
LAMBDA = 0.6
EPS = 1e-9


class Feedback:
    """J = (1 - a) * J_prev + a * r, only for detectors active at the alert.

    Without a label the reward comes from a proxy: a detector that agrees
    with the strongest signal keeps its trust, an outlier loses it.
    """

    def __init__(self, names, a_base=A_BASE):
        self.J = {n: 0.5 for n in names}
        self.a = a_base
        self.level = 0.0

    def set_drift(self, level):
        """Learning rate rises under drift and decays when the stream is stable."""
        self.level = level
        if level > 0.05:
            self.a = min(A_MAX, A_BASE * (1.0 + DRIFT_BOOST * level))
        else:
            self.a = max(A_BASE, self.a * 0.98)

    def update(self, active, scores, raised, verdict=None):
        """Apply one feedback round on the detectors that were active.

        verdict is None for proxy mode, 1 for a confirmed attack and 0 for a
        false alarm.
        """
        if not active:
            return
        if verdict is None:
            best = max(active, key=lambda n: scores.get(n, 0.0))
            top = scores.get(best, 0.0)
            for n in active:
                r = 1.0 if scores.get(n, 0.0) >= 0.75 * top else 0.0
                self._apply(n, r)
        else:
            for n in active:
                r = 1.0 if bool(raised.get(n, False)) == bool(verdict) else 0.0
                self._apply(n, r)

    def _apply(self, name, r):
        prev = self.J.get(name, 0.5)
        self.J[name] = float(np.clip((1.0 - self.a) * prev + self.a * r, 0.0, 1.0))

    def weights(self):
        """Fusion weights: trust based, non negative, sum to one."""
        names = list(self.J)
        base = 1.0 / len(names)
        j = np.array([self.J[n] for n in names])
        total = max(float(j.sum()), EPS)
        mix = (1.0 - LAMBDA) * base + LAMBDA * (j / total)
        mix = np.clip(mix, 0.0, None)
        mix = mix / mix.sum()
        return {n: float(w) for n, w in zip(names, mix)}
