"""Cart-pole of Barto, Sutton & Anderson (1983), with CartPole-v1 constants and limits."""
import math
import numpy as np

G, M_CART, M_POLE, HALF_LEN = 9.8, 1.0, 0.1, 0.5
X_LIM, TH_LIM = 2.4, 12 * math.pi / 180


class CartPole:
    def __init__(self, rng, dt=0.02, max_steps=500):
        self.rng, self.dt, self.max_steps = rng, dt, max_steps
        self.half_len, self.m_pole, self.force_scale = HALF_LEN, M_POLE, 1.0   # for robustness tests
        self.reset()

    def reset(self):
        self.s = self.rng.uniform(-0.05, 0.05, 4)
        self.t = 0
        return self.s.copy()

    def step(self, force):
        """Returns state, failed, done. `done` without `failed` means the time limit."""
        x, xd, th, thd = self.s
        m, l, force = self.m_pole, self.half_len, force * self.force_scale
        total = M_CART + m
        c, s = math.cos(th), math.sin(th)
        tmp = (force + m * l * thd ** 2 * s) / total
        thacc = (G * s - c * tmp) / (l * (4 / 3 - m * c * c / total))
        xacc = tmp - m * l * thacc * c / total
        self.s = np.array([x + self.dt * xd, xd + self.dt * xacc,
                           th + self.dt * thd, thd + self.dt * thacc])
        self.t += 1
        failed = abs(self.s[0]) > X_LIM or abs(self.s[2]) > TH_LIM
        return self.s.copy(), failed, failed or self.t >= self.max_steps
