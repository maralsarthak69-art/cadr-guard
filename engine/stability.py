"""Hysteresis on mode switches.

FR9: a switch from the current mode to the requested mode is applied only
when the requested mode is the more trusted one by delta, for N windows in
a row. The trust enters through the J weights, so the evidence of a mode is
its trust weighted fused score.

Going up needs stronger evidence than coming down. That asymmetry is what
keeps the router from flapping between two modes.
"""

from engine.router import MODE_COST

DELTA_UP = 0.30
DELTA_DOWN = 0.10
CONSEC = 3


class Stability:
    """Hold back a mode switch until the evidence stays on one side."""

    def __init__(self, delta_up=DELTA_UP, delta_down=DELTA_DOWN, consec=CONSEC, mode="A"):
        self.delta_up = delta_up
        self.delta_down = delta_down
        self.consec = consec
        self.mode = mode
        self.pending = None
        self.streak = 0
        self.prevented = 0

    def update(self, desired, evidence):
        """Return (mode, prevented_switch) for this step."""
        if desired == self.mode:
            self.pending = None
            self.streak = 0
            return self.mode, False

        if self.pending != desired:
            self.pending = desired
            self.streak = 0
            self.prevented += 1

        new = evidence.get(desired, 0.0)
        cur = evidence.get(self.mode, 0.0)
        if MODE_COST[desired] > MODE_COST[self.mode]:
            ok = new > cur + self.delta_up
        else:
            ok = new >= cur - self.delta_down

        if ok:
            self.streak += 1
        else:
            self.streak = 0

        if self.streak >= self.consec:
            self.mode = desired
            self.pending = None
            self.streak = 0
            return self.mode, False

        return self.mode, True
