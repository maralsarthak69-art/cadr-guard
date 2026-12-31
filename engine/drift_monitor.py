import numpy as np
from collections import deque

BASE_WIN = 480
RECENT = 4
MIN_FIT = 128
REFIT_EVERY = 2
LAG = 8
TOPK = 3
GAP_SUSP = 3.5
SHIFT_SUSP = 3.0
GAP_PLAN = 3.5
JUMP_PLAN = 0.8
COORD_N = 3
ACCEPT = 2.0
RESID_SD_FLOOR = 0.35
QUIET_N = 5
RAMP_MU = 0.03
MU_H = 40
N_SENS = 4


class Monitor:
    def __init__(self):
        self.base = deque(maxlen=BASE_WIN)
        self.gap_lag = deque(maxlen=LAG)
        self.t_seen = 0
        self.last_resync = -99
        self.mu_h = deque(maxlen=MU_H)
        self.mu = None
        self.comp = None
        self.resid_sd = None
        self.n_fit = 0
        self.t0_fit = 0
        self.since_fit = 0
        self.latch = False
        self.quiet = 0

    def resync(self, win):
        self.base.clear()
        for row in win[-RECENT:]:
            self.base.append(row)
        self.gap_lag.clear()
        self.mu = None
        self.comp = None
        self.resid_sd = None
        self.n_fit = 0
        self.since_fit = 0
        self.latch = False
        self.quiet = 0
        self.mu_h.clear()
        self.last_resync = self.t_seen

    def features(self, win):
        m = win.mean(0)
        v = win.var(0)
        sd = win.std(0) + 1e-9
        z = (win - m) / sd
        sk = (z ** 3).mean(0)
        ku = (z ** 4).mean(0) - 3.0
        tt = np.arange(len(win)) - (len(win) - 1) / 2
        slope = (tt[:, None] * (win - m)).sum(0) / (tt ** 2).sum()
        ac = float(np.mean([np.corrcoef(win[:-1, i], win[1:, i])[0, 1] for i in range(win.shape[1])]))
        cm = np.corrcoef(win.T)
        cc = float(np.abs(cm - np.eye(win.shape[1])).max())
        ent = 0.0
        for i in range(win.shape[1]):
            h, _ = np.histogram(win[:, i], bins=12)
            p = h / h.sum()
            p = p[p > 0]
            ent += float(-(p * np.log(p)).sum() / np.log(12))
        ent /= win.shape[1]
        return {"mean": m, "var": v, "skew": sk, "kurt": ku,
                "trend": slope, "autocorr": ac, "entropy": ent, "crosscorr": cc}

    def _fit(self):
        b = np.array(self.base)
        n = len(b)
        self.mu = b.mean(0)
        self.t0_fit = self.t_seen - n + 1
        tt = np.arange(n)
        self.comp = []
        for i in range(b.shape[1]):
            res = b[:, i] - self.mu[i]
            comps = []
            for _ in range(TOPK):
                spec = np.abs(np.fft.rfft(res))
                spec[:4] = 0.0
                k = int(np.argmax(spec))
                if spec[k] <= 1e-9:
                    break
                d = 0.5 * (spec[k - 1] - spec[k + 1]) / (spec[k - 1] - 2 * spec[k] + spec[k + 1] + 1e-12) if 0 < k < len(spec) - 1 else 0.0
                f0 = (k + d) / n
                f = self._refine(res, tt, f0 - 2.0 / n, f0 + 2.0 / n)
                c = np.cos(2 * np.pi * f * tt)
                s = np.sin(2 * np.pi * f * tt)
                a = 2.0 / n * (res * c).sum()
                bb = 2.0 / n * (res * s).sum()
                res = res - a * c - bb * s
                comps.append((f, a, bb))
            self.comp.append(comps)
        self.n_fit = n
        # scatter of residuals around their own least-squares line: a slow ramp
        # lands on the line, so drift cannot inflate the scale it is judged by
        r = self._resid(b, self.t0_fit)
        slope = (n * (tt[:, None] * r).sum(0) - tt.sum() * r.sum(0)) / (n * (tt ** 2).sum() - tt.sum() ** 2)
        icept = (r.sum(0) - slope * tt.sum()) / n
        det = r - icept - slope * tt[:, None]
        self.resid_sd = np.maximum(det.std(0), RESID_SD_FLOOR) + 1e-6
        self.since_fit = 0

    def _refine(self, res, tt, lo, hi):
        gr = (np.sqrt(5) - 1) / 2
        obj = lambda f: -((res * np.cos(2 * np.pi * f * tt)).sum() ** 2
                          + (res * np.sin(2 * np.pi * f * tt)).sum() ** 2)
        a, b = lo, hi
        c, d = b - gr * (b - a), a + gr * (b - a)
        fc, fd = obj(c), obj(d)
        for _ in range(40):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = obj(c)
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = obj(d)
        return (a + b) / 2

    def _resid(self, rows, t_start):
        rows = np.atleast_2d(rows)
        j = np.arange(t_start, t_start + len(rows)) - self.t0_fit
        rec = np.zeros((len(rows), rows.shape[1]))
        for i in range(rows.shape[1]):
            for (f, a, bb) in self.comp[i]:
                rec[:, i] += a * np.cos(2 * np.pi * f * j) + bb * np.sin(2 * np.pi * f * j)
        return rows - self.mu - rec

    def _gap(self, resid):
        return np.abs(resid.mean(0)) / self.resid_sd

    def step(self, x, win):
        self.t_seen += 1
        t = self.t_seen
        if win is None or len(win) < 8 or not self.model_ok():
            reg = "Normal"
            self.base.append(np.asarray(x, float))
            self.since_fit += 1
            if len(self.base) >= MIN_FIT and self.since_fit >= REFIT_EVERY:
                self._fit()
            return reg
        resid_win = self._resid(win, t - len(win) + 1)
        gap = self._gap(resid_win[-RECENT:])
        shift = self._gap(resid_win)
        jump = gap.max() - max(self.gap_lag) if self.gap_lag else 0.0
        self.gap_lag.append(float(gap.max()))
        mu_now = np.array(self.base).mean(0)
        self.mu_h.append(mu_now)
        ramp_mu = np.zeros(N_SENS)
        if len(self.mu_h) >= 10:
            ramp_mu = np.abs(mu_now - self.mu_h[0]) / (len(self.mu_h) - 1) / self.resid_sd
        if gap.max() > GAP_SUSP or shift.max() > SHIFT_SUSP:
            self.latch = True
            self.quiet = 0
        elif gap.max() < ACCEPT and ramp_mu.max() < RAMP_MU:
            self.quiet += 1
            if self.quiet >= QUIET_N:
                self.latch = False
        else:
            self.quiet = 0
        if (gap > GAP_PLAN).sum() >= COORD_N and jump > JUMP_PLAN:
            reg = "Planned_Shift"
        elif gap.max() > GAP_SUSP or shift.max() > SHIFT_SUSP or ramp_mu.max() > RAMP_MU:
            reg = "Suspicious_Drift"
        else:
            reg = "Normal"
        if not self.latch:
            self.base.append(np.asarray(x, float))
            self.since_fit += 1
            if len(self.base) >= MIN_FIT and self.since_fit >= REFIT_EVERY:
                self._fit()
        return reg

    def model_ok(self):
        return self.resid_sd is not None
