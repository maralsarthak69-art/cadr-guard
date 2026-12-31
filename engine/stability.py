HYST_N = 3


class Stability:
    def __init__(self):
        self.want = None
        self.n = 0
        self.prevented = 0

    def step(self, cur, want):
        if want == cur:
            if self.n > 0:
                self.prevented += 1
            self.n = 0
            return cur
        if want == self.want:
            self.n += 1
        else:
            self.want = want
            self.n = 1
        if self.n >= HYST_N:
            self.n = 0
            return want
        return cur
