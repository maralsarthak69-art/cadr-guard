BASE_RATE = 0.3
DRIFT_RATE = 0.45
J_FLOOR = 0.05


class Trust:
    def __init__(self):
        self.j = {"zscore": 0.5, "pca": 0.5, "iforest": 0.5}
        self.rate = BASE_RATE

    def set_drift(self, drift):
        self.rate = DRIFT_RATE if drift else BASE_RATE

    def update(self, active, r):
        for k in active:
            self.j[k] = (1 - self.rate) * self.j[k] + self.rate * r

    def weights(self, active):
        vals = {k: max(self.j[k], J_FLOOR) for k in active}
        s = sum(vals.values())
        return {k: v / s for k, v in vals.items()}
