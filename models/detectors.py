"""Detector wrappers.

Every detector exposes the same interface: score(win) returns a float,
plus attributes name and cost. Higher score means more anomalous.
Latency is measured by the caller, not here.
"""

import collections
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights", "autoencoder.npz")

EPS = 1e-9
SMOOTH = 5
DEEP_SMOOTH = 20


def window_features(win):
    """Context features for one window: per sensor stats plus cross correlation."""
    win = np.asarray(win, dtype=float)
    n, s = win.shape
    mean = win.mean(axis=0)
    std = win.std(axis=0) + EPS
    centred = win - mean

    skew = (centred ** 3).mean(axis=0) / std ** 3
    kurt = (centred ** 4).mean(axis=0) / std ** 4 - 3.0

    trend = np.zeros(s)
    ac1 = np.zeros(s)
    for i in range(s):
        x = centred[:, i]
        slope = (x * (np.arange(n) - (n - 1) / 2.0)).sum()
        denom = ((np.arange(n) - (n - 1) / 2.0) ** 2).sum() + EPS
        trend[i] = slope / denom
        if n > 1:
            ac1[i] = (x[:-1] * x[1:]).sum() / (x * x).sum() + EPS

    entropy = np.zeros(s)
    for i in range(s):
        counts, _ = np.histogram(win[:, i], bins=8)
        p = counts / max(counts.sum(), 1)
        p = p[p > 0]
        entropy[i] = float(-(p * np.log(p)).sum())

    if n < 3:
        corr = np.eye(s)
    else:
        corr = np.corrcoef(win, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)

    return {
        "mean": mean,
        "std": std,
        "skew": skew,
        "kurt": kurt,
        "trend": trend,
        "ac1": ac1,
        "entropy": entropy,
        "corr": corr,
    }


def feature_vector(feats):
    """Flat feature vector used to train the isolation forest."""
    parts = [feats["mean"], feats["std"], feats["skew"], feats["kurt"],
             feats["trend"], feats["ac1"], feats["entropy"]]
    s = len(feats["mean"])
    pairs = [feats["corr"][i, j] for i in range(s) for j in range(i + 1, s)]
    parts.append(np.array(pairs) if pairs else np.zeros(0))
    return np.concatenate([np.atleast_1d(p) for p in parts])


class Detector:
    """Base detector. score(win) takes the raw rolling window."""

    name = "base"
    cost = 1

    def score(self, win):
        raise NotImplementedError

    def refit(self, rows):
        """Adopt new baseline rows. Called after a confirmed regime change."""
        pass


class ZScore(Detector):
    """Per sensor robust z score against the baseline. Cheapest tier."""

    name = "zscore"
    cost = 1

    def __init__(self, thr=3.0):
        self.thr = thr
        self.med = None
        self.scale = None

    def refit(self, rows):
        rows = np.asarray(rows, dtype=float)
        self.med = np.median(rows, axis=0)
        mad = np.median(np.abs(rows - self.med), axis=0)
        # small floor so a flat sensor does not explode the z score
        self.scale = 1.4826 * mad + 0.05

    def score(self, win):
        x = np.asarray(win, dtype=float)[-1]
        z = np.sort(np.abs((x - self.med) / self.scale))[::-1]
        if z.size == 1:
            return float(z[0])
        # mean of the two largest: one sensor still stands out, but the score
        # is far less spiky than a plain max
        return float((z[0] + z[1]) / 2.0)


class PCARecon(Detector):
    """Reconstruction error of the current row under a baseline PCA."""

    name = "pca"
    cost = 2

    def __init__(self, n_comp=2):
        self.n_comp = n_comp
        self.pca = PCA(n_components=n_comp)
        self.ready = False

    def refit(self, rows):
        rows = np.asarray(rows, dtype=float)
        self.pca = PCA(n_components=min(self.n_comp, rows.shape[0], rows.shape[1]))
        self.pca.fit(rows)
        self.ready = True

    def score(self, win):
        win = np.asarray(win, dtype=float)
        errs = []
        for row in win[-SMOOTH:]:
            rec = self.pca.inverse_transform(self.pca.transform(row.reshape(1, -1)))[0]
            errs.append(np.mean((row - rec) ** 2))
        return float(np.mean(errs))


class IsoForest(Detector):
    """Isolation forest over window context features."""

    name = "iforest"
    cost = 4

    def __init__(self, n_estimators=100, seed=0, contamination=0.02):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed,
                                    contamination=contamination)
        self.ready = False

    def refit(self, rows):
        feats = [feature_vector(window_features(rows[i:i + 40]))
                 for i in range(0, len(rows) - 39)]
        if not feats:
            return
        self.model.fit(np.array(feats))
        self.ready = True

    def score(self, win):
        vec = feature_vector(window_features(win)).reshape(1, -1)
        return float(-self.model.score_samples(vec)[0])


def train_autoencoder(rows, hidden=6, steps=900, lr=0.05, seed=0):
    """Fit a tiny numpy autoencoder on baseline rows and return its weights."""
    x = np.asarray(rows, dtype=float)
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    xs = (x - mean) / std
    rng = np.random.default_rng(seed)
    s, h = xs.shape[1], hidden
    W1 = rng.normal(0.0, 0.3, (s, h))
    b1 = np.zeros(h)
    W2 = rng.normal(0.0, 0.3, (h, s))
    b2 = np.zeros(s)
    params = [W1, b1, W2, b2]
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]

    for step in range(1, steps + 1):
        hidden_out = np.tanh(xs @ W1 + b1)
        rec = hidden_out @ W2 + b2
        err = rec - xs
        d2 = 2.0 * err / xs.size
        dW2 = hidden_out.T @ d2
        db2 = d2.sum(axis=0)
        dhidden = (d2 @ W2.T) * (1.0 - hidden_out ** 2)
        dW1 = xs.T @ dhidden
        db1 = dhidden.sum(axis=0)
        for i, (p, g) in enumerate(zip(params, [dW1, db1, dW2, db2])):
            mom[i] = 0.9 * mom[i] + 0.1 * g
            vel[i] = 0.999 * vel[i] + 0.001 * g * g
            p -= lr * (mom[i] / (1 - 0.9 ** step)) / (np.sqrt(vel[i] / (1 - 0.999 ** step)) + 1e-8)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "mean": mean, "std": std}


class Autoencoder(Detector):
    """Deep tier: pretrained numpy autoencoder, input standardised at runtime."""

    name = "autoencoder"
    cost = 8

    def __init__(self, hidden=6, weights=None):
        self.hidden = hidden
        self.w = weights if weights is not None else self._load()
        self.mean = None
        self.std = None
        self.ready = False

    def _load(self):
        if not os.path.exists(WEIGHTS_PATH):
            return None
        data = np.load(WEIGHTS_PATH)
        return {k: data[k] for k in ("W1", "b1", "W2", "b2")}

    def refit(self, rows):
        """Only the input normalisation follows the baseline, weights are fixed."""
        rows = np.asarray(rows, dtype=float)
        self.mean = rows.mean(axis=0)
        self.std = rows.std(axis=0) + 1e-6
        self.ready = self.w is not None

    def score(self, win):
        if self.w is None or not self.ready:
            return 0.0
        win = np.asarray(win, dtype=float)
        errs = []
        for row in win[-DEEP_SMOOTH:]:
            xs = (row - self.mean) / self.std
            hidden_out = np.tanh(xs @ self.w["W1"] + self.w["b1"])
            rec = hidden_out @ self.w["W2"] + self.w["b2"]
            errs.append(np.mean((rec - xs) ** 2))
        return float(np.mean(errs))


def build_detectors(seed=0):
    """One instance of every detector, cheap tier first."""
    return {
        "zscore": ZScore(),
        "pca": PCARecon(),
        "iforest": IsoForest(seed=seed),
        "autoencoder": Autoencoder(),
    }


if __name__ == "__main__":
    # Trains the deep tier once and stores the weights next to this file.
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
    from generator import make_stream

    _, data, _ = make_stream(n=900, scenario="normal", seed=0)
    w = train_autoencoder(data[:600], hidden=4, steps=1500)
    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    np.savez(WEIGHTS_PATH, **w)
    print("saved", WEIGHTS_PATH)
