import numpy as np

N_SENS = 4
AMP = np.array([1.3, 1.1, 1.2, 1.0])
FREQ = np.array([0.021, 0.034, 0.013, 0.027])
PHASE = np.array([0.5, 2.1, 4.2, 1.3])
NOISE = np.array([0.20, 0.18, 0.22, 0.19])
COMMON_FREQ = 0.008
COMMON_AMP = 0.4
SHIFT_OFF = 3.0
SPIKE_SIZE = 6.0
SPIKE_LEN = 8
DRIFT_SLOPE = 0.020


def make_stream(n, scenario, start, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    common = COMMON_AMP * np.sin(2 * np.pi * COMMON_FREQ * t)
    data = np.zeros((n, N_SENS))
    for i in range(N_SENS):
        data[:, i] = AMP[i] * np.sin(2 * np.pi * FREQ[i] * t + PHASE[i]) + common * (0.3 + 0.1 * i) + rng.normal(0, NOISE[i], n)
    label = np.zeros(n, dtype=int)
    if scenario == "Planned_Shift":
        data[start:, :] += SHIFT_OFF
        label[start:] = 1
    elif scenario == "Spike":
        data[start:start + SPIKE_LEN, 0] += SPIKE_SIZE
        label[start:start + SPIKE_LEN] = 2
    elif scenario == "Stealthy":
        data[start:, :] += DRIFT_SLOPE * np.arange(n - start)[:, None]
        label[start:] = 3
    return t, data, label
