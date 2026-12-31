import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

STD_FLOOR = 1e-6
N_TREES = 30
TAIL = 16


class ZDet:
    def __init__(self):
        self.name = "zscore"
        self.cost = 1

    def score(self, win):
        mu = win.mean(0)
        sd = win.std(0) + STD_FLOOR
        z = np.abs((win[-1] - mu) / sd)
        return float(z.max())


class PcaDet:
    def __init__(self):
        self.name = "pca"
        self.cost = 2

    def score(self, win):
        x = win - win.mean(0)
        p = PCA(n_components=2).fit(x)
        back = p.inverse_transform(p.transform(x[-1:]))[0]
        r = x[-1] - back
        return float(r @ r)


class IfDet:
    def __init__(self, seed):
        self.name = "iforest"
        self.cost = 4
        self.seed = seed

    def score(self, win):
        m = IsolationForest(n_estimators=N_TREES, random_state=self.seed)
        m.fit(win[:-TAIL])
        return float(-m.decision_function(win[-TAIL:]).mean())
