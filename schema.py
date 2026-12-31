STEP_KEYS = (
    "t", "sensors", "regime", "active_mode", "active_detectors",
    "calibrated_scores", "combined_score", "threshold", "alert",
    "trust_weights", "cost_saved_pct", "false_alarms_suppressed",
    "switches_prevented", "detector_costs",
)


def make_step(**kw):
    return {k: kw[k] for k in STEP_KEYS}
