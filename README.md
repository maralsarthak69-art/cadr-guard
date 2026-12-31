# CADR-Guard

Cost-Aware Adaptive Intrusion and Anomaly Router — a lightweight routing layer in front of
free anomaly detectors for industrial telemetry (Innerve 11.0, Cybersecurity / ICS track).

Cheap detectors run by default; heavier ones are escalated only when drift, uncertainty or
detector disagreement demands it. Planned operational shifts are recognised and absorbed
instead of flooding the analyst, and delayed analyst feedback re-weights the detectors.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run ui/app.py
```

Pick a scenario in the sidebar, press Play. Same seed always reproduces the same stream
and pipeline output.

## Scenarios (seeded, deterministic)

| Scenario | What happens | Expected outcome |
| --- | --- | --- |
| Normal | 4 correlated sinusoidal sensors, noise only | no alerts, Mode A |
| Planned Shift | coordinated setpoint step at t=250 | no alert, False Alarms Suppressed rises |
| Sensor Spike | +6.0 spike on s1 at t=300 | alert in Mode A within a few steps |
| Stealthy Drift | slow correlated ramp from t=150 | cheap detectors stay quiet, router escalates to C, alert fires late via drift + Isolation Forest |

## Repo map

- `schema.py` — frozen step-state contract (every step emits exactly these keys)
- `data/generator.py` — seeded stream generator, `make_stream(n, scenario, start, seed)`
- `models/detectors.py` — Z-score (cost 1), PCA reconstruction error (cost 2), Isolation Forest (cost 4)
- `engine/drift_monitor.py` — residual monitor: fits each sensor's dominant sinusoids on a
  quiet baseline, classifies Normal / Planned_Shift / Suspicious_Drift
- `engine/calibration.py` — rolling (score − median) / IQR
- `engine/router.py` — Mode A/B/C from drift, calibrated scores, disagreement, budget slider
- `engine/feedback.py` — trust J = (1 − a)·J + a·r, only for detectors active at the alert
- `engine/stability.py` — hysteresis: mode switches need sustained intent, flaps counted
- `engine/pipeline.py` — the only module connecting everything; emits step-state dicts
- `ui/app.py` — Streamlit + Plotly single-page dashboard
- `tests/eval_baselines.py` — CADR vs single fixed detectors vs always-on ensemble

## Design notes (the "why")

- The sensors are strongly oscillatory, so raw level thresholds cannot separate a real shift
  from the sine wander. The drift monitor therefore fits each sensor's dominant sinusoids
  (golden-section-refined frequency + least-squares amplitude) on a baseline buffer and works
  on residuals: a 3-unit coordinated step is ~10 residual-σ, sine wander is ~1σ.
- A sustained slow ramp cannot be seen by any window-local detector (the window adapts), so
  the monitor watches the baseline mean drift rate — an un-absorbable drift signal. The noise
  floor sigma is measured as the scatter of the baseline residuals around their own
  least-squares trend line: a ramp lands on the line, so drift cannot inflate the scale it is
  judged by. This is the Phase 1 stand-in for ADWIN (Phase 2 replaces it per the PRD).
- Alert rules: fused calibrated score > threshold (PRD FR7), or a single calibrated score
  above a strong-detector bar (so a spike is not diluted by quiet detectors), or sustained
  drift credit while escalated with Isolation Forest corroboration. Alerts need 2 consecutive
  candidate steps (debounce). Planned shifts gate alerts and reset calibration (FR6).
- The always-on "shadow" ensemble runs every step with its own calibration and no regime
  handling; its alerts that CADR did not raise count as False Alarms Suppressed.

## Baselines

```bash
python tests/eval_baselines.py
```

prints the comparison table (cost per step, saved %, attack caught, false alarms during
planned shift / normal, mode switches with vs without hysteresis). Numbers quoted anywhere
(pitch deck, README) must come from this script's output — do not invent them.

## Phase 2 (per PRD)

Replace the heuristic drift monitor with river's ADWIN, add `eval_baselines.py` charts,
optional pre-trained autoencoder/LSTM detector, optional SWaT slice.
