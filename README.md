# CADR-Guard

Cost aware adaptive routing for industrial telemetry. A lightweight router that
sits in front of free anomaly detectors, runs the cheap ones by default and
escalates to the heavy ones only when the stream asks for it.

It is not a SIEM and it does not replace one. It decides **which detectors
should run on the next sample** and it learns from analyst feedback.

## Quick start

    pip install -r requirements.txt
    streamlit run ui/app.py

The dashboard opens with the scenario selector, the compute budget slider and
Play in the sidebar. The baselines are printed by

    python3 tests/eval_baselines.py

## What it does

1. **Data** - `data/generator.py` builds a stream of 4 correlated sinusoidal
   sensors with four labelled scenarios: normal, planned shift, sensor spike
   and stealthy drift.
2. **Context** - `models/detectors.py` turns every rolling window into mean,
   variance, skew, kurtosis, trend, autocorrelation, entropy and cross
   correlation features.
3. **Regime** - `engine/drift_monitor.py` reads the regime from the data with
   ADWIN, on the level of the running mean and on the change of the
   correlation between the sensors. A coherent step on every sensor at once is
   a planned shift, a correlation change without a level change is a drift.
4. **Routing** - `engine/router.py` picks Mode A (z score), Mode B (z score,
   PCA, isolation forest) or Mode C (all four detectors). The compute budget
   slider shifts the escalation thresholds, so a small budget needs stronger
   evidence before the router spends more compute.
5. **Detection** - every detector returns a raw score, the latency is measured
   by the caller and the cost is fixed per detector.
6. **Calibration** - `engine/calibration.py` maps a raw score to
   `(score - median) / IQR` over a rolling window and resets after a confirmed
   regime change.
7. **Fusion** - `S = sum(w_k * score_tilde_k)`, weights non negative and
   summing to one, alert when `S` crosses the threshold.
8. **Feedback** - `engine/feedback.py` updates the trust
   `J = (1 - a) * J_prev + a * r` only for the detectors that were active when
   the alert was raised. Without a label the reward comes from a proxy, a
   detector that agrees with the strongest signal keeps its trust.
9. **Stability** - `engine/stability.py` holds a mode switch back until the
   new mode is the more trusted one by delta for three windows in a row, and
   counts the switches it prevented.

`engine/pipeline.py` is the only place where these modules meet. It returns
one step-state dict per sample, exactly as defined in `schema.py`, and
`ui/app.py` only reads those dicts.

## Detector tiers

| detector        | cost | what it sees                                    |
|-----------------|------|-------------------------------------------------|
| z score         | 1    | one sensor against the baseline, cheap and blind to the joint structure |
| PCA             | 2    | reconstruction error, catches a change off the baseline subspace |
| isolation forest| 4    | context features, density in the feature space  |
| autoencoder     | 8    | pretrained numpy autoencoder, the deep tier    |

The full ensemble costs 15 units per sample.

## Measured results

From `python3 tests/eval_baselines.py`, seed 0, 900 samples per scenario.
Recall and F1 are against the scenario labels, *shift FAs* counts the false
alarms during the planned shift.

    system                  alerts   TP      FP      recall   F1      cost/step   saved    shift FAs
    -------------------------------------------------------------------------------------
    CADR (router)           581      577     4       0.895    0.941   7.9         47%      0
    single: zscore          47       17      30      0.026    0.049   1.0         93%      30
    single: pca             104      62      42      0.096    0.166   2.0         87%      32
    single: iforest         14       0       14      0.000    0.000   4.0         73%      14
    single: autoencoder     159      83      76      0.129    0.206   8.0         47%      36
    always-on ensemble      105      58      47      0.090    0.155   15.0        0%       32

    best single fixed detector: autoencoder (F1 0.206)

Per scenario, CADR only:

    scenario          alerts  TP  FP  modes used          cost/step
    normal                0   0   0  A:798 C:102          7.4
    planned               0   0   0  A:740 B:18 C:142     6.5
    spike                19  15   4  A:766 B:27 C:107     7.6
    stealth             562 562   0  A:283 B:521 C:96    10.1

Read it like this:

* **Compute**: 47 percent saved against an always-on full ensemble, inside the
  40 to 70 percent target.
* **Stealth attack**: the cheap z score tier misses it almost completely
  (recall 0.026, 17 true positives out of 659 attack samples). CADR reaches
  0.895 because the correlation monitor sees the joint structure change and
  the router escalates to the tier that carries the evidence.
* **Planned shift**: zero false alarms. The always-on ensemble raises 32 of
  them in the same window, because it has no regime handling.
* **Stable switching**: the hysteresis counter is visible on the dashboard and
  the router stays in Mode A for most of the quiet stream.

## Demo script, about 90 seconds

1. Open the dashboard: Mode A, high compute saved.
2. Planned Shift: the sensors move together, no alert, *False alarms
   suppressed* climbs.
3. Sensor Spike: the z score alerts in Mode A on the first sample.
4. Stealthy Drift: the cheap tier stays quiet, the router escalates to Mode B
   and the alert fires.
5. Drag the budget slider: the escalation thresholds move with it.
6. Click *Confirm attack*: the trust weights shift towards the detector that
   carried the alert.
7. Reset and replay.

## Screenshots

Planned shift, Mode A, no alert and the suppressed counter climbing:

![planned shift](docs/dashboard_planned_shift.png)

Stealthy drift, the router escalated to Mode B and the alert banner is open:

![stealthy drift](docs/dashboard_stealth_drift.png)

A screen recording of the same two scenarios is in `docs/demo_video.webm`.

## Repo layout

    schema.py                     step state contract, frozen
    data/generator.py             synthetic stream and labels
    models/detectors.py           detector wrappers and window features
    engine/drift_monitor.py       window features, ADWIN, regime
    engine/calibration.py         rolling median and IQR
    engine/router.py              mode selection and escalation triggers
    engine/feedback.py            trust weights and the learning rate
    engine/stability.py           hysteresis on mode switches
    engine/pipeline.py            the only place the modules meet
    ui/app.py                     streamlit dashboard
    tests/eval_baselines.py       baseline comparison
    models/weights/               pretrained autoencoder weights
    docs/                         dashboard screenshots, demo video, pitch deck

## Design notes

* The deep tier is a small numpy autoencoder with pretrained weights, not an
  LSTM. The PRD allows either, and numpy keeps the install small and the
  demo fast. Retrain the weights with `python3 models/detectors.py`.
* The fused score is computed over the detectors that are running, with the
  weights renormalised over that set. Without it a step in Mode A would be
  compared against a step in Mode C on different scales.
* A sustained drift also raises the alert on its own, because the rolling
  calibration follows a drift and the detector scores fade once the baseline
  has moved. The detector fusion still raises the alert on a spike.
* Going up a mode needs stronger evidence than coming down, that asymmetry is
  what keeps the router from flapping.
* *False alarms suppressed* compares against an always-on ensemble without
  regime handling, which is the baseline from the evaluation table.

## Reproducibility

Everything is seeded. The same seed gives the same stream and the same step
states, the autoencoder weights are stored in the repo.

    python3 -c "
    import sys; sys.path.insert(0, '.')
    from engine.pipeline import Pipeline
    a = Pipeline(scenario='stealth', seed=7, n=300)
    b = Pipeline(scenario='stealth', seed=7, n=300)
    print(all(a.step() == b.step() for _ in range(300)))"
