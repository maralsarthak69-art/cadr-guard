"""Rolling median / IQR calibration of raw detector scores."""

import collections

import numpy as np

EPS = 1e-6
MIN_SAMPLES = 20


class Calibrator:
    """score_tilde = (score - median) / IQR over a rolling window.

    With fixed=True the reference comes from the warmup window and is never
    updated. That is the behaviour of a baseline without regime handling.
    """

    def __init__(self, win=120, fixed=False):
        self.win = win
        self.fixed = fixed
        self.bufs = {}
        self.ref = {}

    def push(self, name, score):
        """Add a raw score and return its calibrated value."""
        buf = self.bufs.setdefault(name, collections.deque(maxlen=self.win))
        buf.append(float(score))
        if not self.fixed and len(buf) >= MIN_SAMPLES:
            arr = np.asarray(buf)
            self.ref[name] = (float(np.median(arr)), self._iqr(arr))
        return self.tilde(name, score)

    def set_ref(self, name, scores):
        """Freeze the reference for one detector."""
        arr = np.asarray(scores, dtype=float)
        if arr.size == 0:
            return
        self.ref[name] = (float(np.median(arr)), self._iqr(arr))

    def tilde(self, name, score):
        if name not in self.ref:
            return 0.0
        med, iqr = self.ref[name]
        return (float(score) - med) / iqr

    def ready(self, name):
        return name in self.ref

    def reset(self):
        """Drop the history after a confirmed regime change."""
        self.bufs.clear()
        self.ref.clear()

    def _iqr(self, arr):
        iqr = float(np.subtract(*np.percentile(arr, [75, 25])))
        return iqr if iqr > EPS else EPS
