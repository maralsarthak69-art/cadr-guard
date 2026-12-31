"""Mode A / B / C selection and the escalation triggers."""

import numpy as np

MODE_DETECTORS = {
    "A": ("zscore",),
    "B": ("zscore", "pca", "iforest"),
    "C": ("zscore", "pca", "iforest", "autoencoder"),
}

MODE_COST = {"A": 1, "B": 7, "C": 15}

FULL_COST = MODE_COST["C"]

COLD_GAP = 35
DEEP_BURST = 5
QUIET_GAP = 15


class Router:
    """Pick the mode for the next step.

    The compute budget shifts the escalation thresholds, so a small budget
    needs stronger evidence before the router spends more compute.
    """

    def __init__(self, budget=FULL_COST, thr=3.0, dis_thr=2.0, drift_thr=0.8,
                 cold_gap=COLD_GAP, deep_burst=DEEP_BURST):
        self.budget = budget
        self.thr = thr
        self.dis_thr = dis_thr
        self.drift_thr = drift_thr
        self.cold_gap = cold_gap
        self.deep_burst = deep_burst
        self.deep_left = 0
        self.since_deep = 0
        self.quiet = 0

    def norm(self):
        """0 at the cheapest budget, 1 at the full ensemble budget."""
        lo = MODE_COST["A"]
        hi = MODE_COST["C"]
        return float(np.clip((self.budget - lo) / (hi - lo), 0.0, 1.0))

    def decide(self, cal, level, regime, spread, current_mode):
        """Return the mode the router asks for on this step."""
        budget_norm = self.norm()
        thr_esc = self.thr * (0.75 + 0.25 * (1.0 - budget_norm))
        dis_esc = self.dis_thr * (1.0 + 0.8 * (1.0 - budget_norm))
        drift_esc = self.drift_thr * (1.0 + 0.5 * (1.0 - budget_norm))

        top = max(cal.values()) if cal else 0.0
        fired = (top > thr_esc or spread > dis_esc or level > drift_esc
                 or regime == "Suspicious_Drift")
        strong = top > thr_esc * 1.8

        if strong:
            want = "C"
        elif fired:
            want = "B"
        elif self.quiet >= QUIET_GAP:
            # nothing is going on, the cheap mode is enough again
            want = "A"
        else:
            want = current_mode

        self.quiet = 0 if (fired or strong) else self.quiet + 1

        # periodic deep check so a stealthy change cannot hide in the cheap tier
        if self.deep_left > 0:
            self.deep_left -= 1
            want = "C"
        elif self.since_deep >= self.cold_gap:
            self.deep_left = self.deep_burst - 1
            want = "C"

        if MODE_COST[want] > self.budget:
            want = current_mode if MODE_COST[current_mode] <= self.budget else "A"
        return want

    def ran_deep(self, mode):
        """Track the time since the last full ensemble check."""
        if mode == "C":
            self.since_deep = 0
        else:
            self.since_deep += 1
