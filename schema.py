"""CADR-Guard step-state contract. Frozen after Phase 1 day 1.

Every module hands over the same dict, so no hidden globals are shared
between modules. engine/pipeline.py builds it, ui/app.py only reads it.
"""

REGIMES = ("Normal", "Planned_Shift", "Suspicious_Drift")
MODES = ("A", "B", "C")

STEP_KEYS = (
    "t",
    "sensors",
    "regime",
    "active_mode",
    "active_detectors",
    "calibrated_scores",
    "combined_score",
    "threshold",
    "alert",
    "trust_weights",
    "cost_saved_pct",
    "false_alarms_suppressed",
    "switches_prevented",
)


def new_step(**kw):
    """Build one step-state dict. The keys are fixed by STEP_KEYS."""
    step = {
        "t": 0,
        "sensors": [],
        "regime": REGIMES[0],
        "active_mode": MODES[0],
        "active_detectors": [],
        "calibrated_scores": {},
        "combined_score": 0.0,
        "threshold": 0.0,
        "alert": False,
        "trust_weights": {},
        "cost_saved_pct": 0.0,
        "false_alarms_suppressed": 0,
        "switches_prevented": 0,
    }
    step.update(kw)
    return {k: step[k] for k in STEP_KEYS}
