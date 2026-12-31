"""Regime monitor: planned shift, drift and correlation shift detection.

The regime is read from the data with ADWIN, no scenario label is used
here, so the same code works on the synthetic stream and on a real slice.
"""

import numpy as np
from river import drift as river_drift

SHIFT_THR = 1.0
DRIFT_THR = 0.80
CORR_THR = 0.15
COHERENT_THR = 0.8
SAMPLE_THR = 1.0
JUMP_THR = 1.2
CORR_ALARM_THR = 0.35
MIN_BASELINE = 30


def _make_adwin():
    """ADWIN with the keywords of the installed river version."""
    try:
        return river_drift.ADWIN(delta=0.002, clock=32, max_buckets=5,
                                  min_window_length=20, grace_period=10)
    except TypeError:
        return river_drift.ADWIN(delta=0.002, clock=32, max_window=512,
                                 min_window=20, grace_period=10)


class DriftMonitor:
    """Classify each window as Normal, Planned_Shift or Suspicious_Drift."""

    def __init__(self, shift_thr=SHIFT_THR, drift_thr=DRIFT_THR, corr_thr=CORR_THR,
                 coherent_thr=COHERENT_THR, sample_thr=SAMPLE_THR,
                 jump_thr=JUMP_THR, corr_alarm_thr=CORR_ALARM_THR):
        self.shift_thr = shift_thr
        self.drift_thr = drift_thr
        self.corr_thr = corr_thr
        self.coherent_thr = coherent_thr
        self.sample_thr = sample_thr
        self.jump_thr = jump_thr
        self.corr_alarm_thr = corr_alarm_thr
        self.adwin_level = _make_adwin()
        self.adwin_corr = _make_adwin()
        self.base_mean = None
        self.base_std = None
        self.base_corr = None
        self.cum = None
        self.cum_n = 0
        self.corr_ema = 0.0
        self.win_level = 0.0
        self.latch_corr = False
        self.latch_level = False
        self.planned = False
        self.shifting = False
        self.prev_x = None
        self.latched = False
        self.drift_alarm = False
        self.regime = "Normal"
        self.level = 0.0
        self.corr_shift = 0.0

    def refit(self, rows):
        """Adopt new baseline rows after a confirmed normal regime change."""
        rows = np.asarray(rows, dtype=float)
        self.base_mean = rows.mean(axis=0)
        self.base_std = rows.std(axis=0) + 0.05
        corr = np.corrcoef(rows, rowvar=False)
        self.base_corr = np.nan_to_num(corr, nan=0.0)
        self.cum = rows.sum(axis=0)
        self.cum_n = rows.shape[0]
        self.corr_ema = 0.0
        self.latched = False
        self.shifting = False

    def update(self, win, feats, x):
        """Return (regime, level) for the current window and sample."""
        rows = np.asarray(win, dtype=float)
        if self.base_mean is None:
            # no baseline yet, the warmup rows are too short to judge
            if rows.shape[0] < MIN_BASELINE:
                return self.regime, 0.0
            self.refit(rows)
            return self.regime, 0.0

        # the running mean is a stable level signal, a rolling window mean
        # would drift with the phase of the signal and look like a change
        x = np.asarray(x, dtype=float)
        self.cum = self.cum + x
        self.cum_n += 1
        mean = self.cum / self.cum_n
        dev = (mean - self.base_mean) / self.base_std
        level = float(np.mean(np.abs(dev)))
        coherent = self._coherent(dev, self.coherent_thr)

        # the window mean moves fast, it tells a jump apart from a drift that
        # only changes the relation between the sensors
        win_dev = (rows.mean(axis=0) - self.base_mean) / self.base_std
        self.win_level = float(np.mean(np.abs(win_dev)))

        # a setpoint step is a jump on every sensor at once, ordinary
        # oscillation is slow, so the jump test keeps them apart
        sample_dev = (x - self.base_mean) / self.base_std
        if self.prev_x is None:
            jump = np.zeros(len(x))
        else:
            jump = np.abs(x - self.prev_x) / self.base_std
        self.prev_x = x
        sample_step = (self._coherent(sample_dev, self.sample_thr)
                       and self._coherent(jump, self.jump_thr))

        corr = feats["corr"]
        s = len(corr)
        pairs = [(corr[i, j], self.base_corr[i, j])
                 for i in range(s) for j in range(i + 1, s)]
        change = float(np.mean([abs(a - b) for a, b in pairs])) if pairs else 0.0
        self.corr_ema = 0.92 * self.corr_ema + 0.08 * change
        self.corr_shift = self.corr_ema

        changed_level = self._update(self.adwin_level, level)
        changed_corr = self._update(self.adwin_corr, self.corr_shift)

        # a change that ADWIN accepted stays latched until the stream settles
        if changed_corr and self.corr_shift > self.corr_thr:
            self.latch_corr = True
        if changed_level and level > self.drift_thr:
            self.latch_level = True
        if self.corr_shift < self.corr_thr * 0.5 and level < self.drift_thr * 0.5:
            self.latch_corr = False
            self.latch_level = False
        self.latched = self.latch_corr or self.latch_level

        if (coherent and level > self.shift_thr) or sample_step:
            self.regime = "Planned_Shift"
            self.planned = True
            self.shifting = True
        elif self.shifting:
            # the baseline is still being updated, stay in the planned state
            self.regime = "Planned_Shift"
        elif self.planned and not self.latched and level < self.shift_thr:
            # the new setpoint is the normal from here on
            self.regime = "Planned_Shift"
        elif self.latched:
            self.regime = "Suspicious_Drift"
            self.planned = False
        else:
            self.regime = "Normal"
            self.planned = False

        # only a structural drift raises the alarm on its own, a jump or a
        # spike is already visible in the detector scores
        self.drift_alarm = (self.latch_corr
                            and self.corr_shift > self.corr_alarm_thr
                            and self.win_level < self.drift_thr)
        self.level = level
        return self.regime, level

    def _coherent(self, dev, thr):
        """True when most sensors moved the same way by a clear margin."""
        big = np.abs(dev) > thr
        need = max(2, int(np.ceil(0.6 * len(dev))))
        if int(big.sum()) < need:
            return False
        signs = np.sign(dev[big])
        return bool(np.all(signs == signs[0]))

    def _update(self, adwin, value):
        out = adwin.update(float(value))
        if isinstance(out, bool):
            return out
        return bool(getattr(adwin, "drift_detected", False))
