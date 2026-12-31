"""Synthetic correlated sensor stream with four labelled scenarios.

Labels follow the team cheat sheet: 0 normal, 1 planned shift, 2 spike,
3 stealthy drift.
"""

import numpy as np

LABEL_NORMAL = 0
LABEL_PLANNED = 1
LABEL_SPIKE = 2
LABEL_STEALTH = 3

SCENARIOS = ("normal", "planned", "spike", "stealth")

SAMPLE_RATE = 1.0
BASE_FREQ = 0.05
NOISE = 0.15
RAMP = 2


def _components(n_sensors, rng):
    """Per sensor phase, amplitude and weight of the shared factor.

    All sensors run on the same frequency. With different frequencies the
    correlation of a short window swings with the beat between two sensors,
    which would drown the correlation shift we want to see.
    """
    freq = np.full(n_sensors, BASE_FREQ)
    phase = rng.random(n_sensors) * 2 * np.pi
    amp = 1.0 + 0.6 * rng.random(n_sensors)
    weight = 0.4 + 0.5 * rng.random(n_sensors)
    return freq, phase, amp, weight


def _build(t, freq, phase, amp, weight, shift=None):
    """Correlated sinusoids. shift is a per sensor phase offset, scalar or array."""
    common = np.sin(2 * np.pi * BASE_FREQ * t)
    out = np.empty((t.size, len(amp)))
    for s in range(len(amp)):
        off = 0.0 if shift is None else shift[s]
        out[:, s] = amp[s] * np.sin(2 * np.pi * freq[s] * t + phase[s] + off)
        out[:, s] += weight[s] * common
    return out


def make_stream(n=900, scenario="normal", start=0, seed=0, n_sensors=4):
    """Return (t, data, label).

    data shape (n, n_sensors), label shape (n,) with the cheat sheet codes.
    Same seed plus same scenario gives the same stream.
    """
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario: %s" % scenario)

    rng = np.random.default_rng(seed)
    t = start + np.arange(n) / SAMPLE_RATE
    freq, phase, amp, weight = _components(n_sensors, rng)
    data = _build(t, freq, phase, amp, weight)
    label = np.zeros(n, dtype=int)

    if scenario == "planned":
        # Setpoint change: every sensor steps together, so a per sensor z score
        # alone cannot tell it apart from an attack.
        k = int(n * 0.45)
        step = 7.0 + 1.0 * rng.random(n_sensors)
        for i in range(k, min(n, k + RAMP)):
            data[i] += (i - k + 1) / RAMP * step
        if n > k + RAMP:
            data[k + RAMP:] += step
        label[k:] = LABEL_PLANNED

    elif scenario == "spike":
        # One sensor jumps hard for a short burst, everything else stays put.
        k = int(n * 0.6)
        burst = 15
        data[k:k + burst, 0] += 5.5
        label[k:k + burst] = LABEL_SPIKE

    elif scenario == "stealth":
        # Slow opposite phase drift per sensor. Each sensor keeps its own
        # marginal distribution, so a per sensor z score stays blind, but the
        # joint relation between the sensors changes.
        k = int(n * 0.3)
        span = max(int(n * 0.3), 1)
        ramp = np.clip((np.arange(n) - k) / span, 0, 1)
        shift = np.zeros((n_sensors, n))
        for s in range(n_sensors):
            direction = 1.0 if s % 2 == 0 else -1.0
            shift[s] = direction * np.pi * ramp
        data = _build(t, freq, phase, amp, weight, shift=shift)
        # slow amplitude change on top, still inside the per sensor envelope
        for s in range(n_sensors):
            direction = 1.0 if s % 2 == 0 else -1.0
            data[:, s] += direction * 0.35 * ramp * np.sin(2 * np.pi * freq[s] * t + phase[s])
        label[k:] = LABEL_STEALTH

    data = data + rng.normal(0.0, NOISE, data.shape)
    return t, data, label
