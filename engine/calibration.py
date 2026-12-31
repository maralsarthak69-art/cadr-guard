import numpy as np
from collections import deque

CAL_WIN = 200
MIN_HIST = 30
IQR_FLOOR = 1e-6


class Calib:
    def __init__(self):
        self.buf = {}

    def add(self, name, s):
        if name not in self.buf:
            self.buf[name] = deque(maxlen=CAL_WIN)
        self.buf[name].append(s)

    def ready(self, name):
        return len(self.buf.get(name, ())) >= MIN_HIST

    def tilde(self, name, s):
        arr = np.array(self.buf[name])
        med = np.median(arr)
        iqr = np.percentile(arr, 75) - np.percentile(arr, 25)
        return float((s - med) / (iqr + IQR_FLOOR))

    def reset(self, name):
        self.buf.pop(name, None)

    def reset_all(self):
        self.buf.clear()
