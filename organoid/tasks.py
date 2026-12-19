"""Tasks the organoid can be trained on. All of them share one small interface.

A task tells the organoid what it senses, receives its push, and scores it:

    channels, scale, n_out          names of the inputs, the value mapped to full scale, number of outputs
    score_range                     (worst or chance, best) score of one episode
    reset()                         -> observation
    advance(u)                      -> observation, reward, terminal, done
    score()                         -> score of the episode so far
    testing                         set by Experiment: True whenever learning is off

`u` is the decoder's output, between -1 and 1 for each output (times Config.force_max).
To add a task, subclass Task and register it in TASKS. For recorded data use TimeSeries,
or the one-line front end in organoid/api.py.
"""
import math

import numpy as np

from .cartpole import CartPole


class Task:
    channels, scale, n_out, score_range = (), np.array([]), 1, (0.0, 1.0)
    testing = False

    def __init__(self, rng, dt=0.02, max_steps=500):
        self.rng, self.dt, self.max_steps, self.t = rng, dt, max_steps, 0


class CartPoleTask(CartPole, Task):
    """The original task. Score: steps balanced."""
    channels = ("cart position", "cart velocity", "pole angle", "pole angular velocity")
    scale = np.array([2.4, 1.5, 0.12, 1.0])

    @property
    def score_range(self):
        return 0.0, float(self.max_steps)

    def advance(self, u):
        s, failed, done = self.step(u)
        return s, -1.0 if failed else 0.0, failed, done

    def score(self):
        return self.t


class Tracking(Task):
    """Keep a pointer on a target that wanders smoothly along a line. The push sets its velocity.

    Score: share of the time spent within 0.15 of the target (the line is 2 units long).
    """
    channels = ("target relative to pointer", "target velocity", "pointer position", "pointer velocity")
    scale = np.array([0.3, 1.5, 1.0, 2.0])
    vmax, lag, tol, speed = 3.0, 0.05, 0.15, 1.0

    def target(self, t):
        w = 2 * math.pi * self.f * self.speed
        return float((self.a * np.sin(w * t + self.p)).sum()), float((self.a * w * np.cos(w * t + self.p)).sum())

    def reset(self):
        r = self.rng
        self.f, self.p = r.uniform(0.1, 0.6, 3), r.uniform(0, 2 * math.pi, 3)
        self.a = r.dirichlet(np.ones(3)) * 0.9
        self.t, self.hits = 0, 0
        self.pos, self.vel = float(r.uniform(-0.9, 0.9)), 0.0
        return self.obs()

    def obs(self):
        self.g, gv = self.target(self.t * self.dt)
        return np.array([self.g - self.pos, gv, self.pos, self.vel])

    def advance(self, u):
        self.vel += self.dt / self.lag * (self.vmax * u - self.vel)
        self.pos = min(1.2, max(-1.2, self.pos + self.dt * self.vel))
        self.t += 1
        s = self.obs()
        self.hits += abs(s[0]) < self.tol
        return s, -min(1.0, abs(s[0])), False, self.t >= self.max_steps

    def score(self):
        return self.hits / max(1, self.t)

    @staticmethod
    def controller(s):
        return np.clip(3.0 * s[0] + s[1] / 3.0, -1, 1)


class Pong(Task):
    """One paddle against a wall. Score: returns before the first miss, at most 10."""
    channels = ("ball relative to paddle", "ball velocity", "ball distance", "paddle position")
    scale = np.array([0.3, 1.5, 1.0, 1.0])
    score_range = (0.0, 10.0)
    ball, vmax, half, speed = 2.0, 2.5, 0.2, 1.0
    hit_reward = 1.0

    def reset(self):
        r = self.rng
        self.t, self.hits, self.y = 0, 0, float(r.uniform(-0.8, 0.8))
        self.bx, self.vx = 1.0, -self.ball * self.speed            # starts at the far wall
        self.by, self.vy = float(r.uniform(-0.9, 0.9)), float(r.uniform(-1.5, 1.5)) * self.speed
        return self.obs()

    def obs(self):
        return np.array([self.by - self.y, self.vy, 2 * self.bx - 1, self.y])

    def advance(self, u):
        dt = self.dt
        self.y = min(1 - self.half, max(self.half - 1, self.y + dt * self.vmax * u))
        self.bx += dt * self.vx; self.by += dt * self.vy
        self.t += 1
        if abs(self.by) > 1:
            self.by, self.vy = math.copysign(2 - abs(self.by), self.by), -self.vy
        missed, reward = False, 0.0
        if self.bx >= 1:
            self.bx, self.vx = 2 - self.bx, -abs(self.vx)
        elif self.bx <= 0:
            if abs(self.by - self.y) <= self.half:
                self.hits += 1
                reward = self.hit_reward
                self.bx, self.vx = -self.bx, abs(self.vx)
                self.vy = float(self.rng.uniform(-1.5, 1.5)) * self.speed
            else:
                missed, reward = True, -1.0
        return self.obs(), reward, missed, missed or self.hits >= 10 or self.t >= 2 * self.max_steps

    def score(self):
        return self.hits

    @staticmethod
    def controller(s):
        return np.clip(8.0 * s[0], -1, 1)


class Robot(Task):
    """A robot that always drives forward. The push steers it: reach lights, never touch a wall or pillar.

    Two light sensors and two distance sensors look 45 and 30 degrees to either side.
    Score: lights reached in 10 s; the episode ends at the first collision.
    """
    channels = ("light, left", "light, right", "obstacle, left", "obstacle, right")
    scale = np.ones(4)
    score_range = (0.0, 8.0)
    v, turn, body, reach, sight, n_pillars = 0.8, 5.0, 0.05, 0.15, 0.6, 2
    crash_reward = -3.0

    def free(self, margin):
        while True:
            q = self.rng.uniform(-0.85, 0.85, 2)
            if all(math.hypot(*(q - c)) > 0.12 + margin for c in self.pillars):
                return q

    def reset(self):
        self.t, self.hits, self.pillars = 0, 0, []
        for _ in range(self.n_pillars):
            self.pillars.append(self.rng.uniform(-0.6, 0.6, 2))
        self.q = self.free(0.3) * 0.7 if not self.pillars else self.free(0.3)
        self.h = math.atan2(-self.q[1], -self.q[0]) + float(self.rng.uniform(-1, 1))   # roughly inwards
        self.light = self.free(0.15)
        self.d = math.hypot(*(self.light - self.q))
        return self.obs()

    def ray(self, a):
        """Distance to the nearest wall or pillar in direction a."""
        dx, dy = math.cos(a), math.sin(a)
        d = min(((math.copysign(1, c) - p) / c) for c, p in ((dx, self.q[0]), (dy, self.q[1])) if abs(c) > 1e-9)
        for c in self.pillars:
            rx, ry = c - self.q
            along, off = rx * dx + ry * dy, abs(rx * dy - ry * dx)
            if along > 0 and off < 0.12:
                d = min(d, along - math.sqrt(0.12 ** 2 - off ** 2))
        return d

    def obs(self):
        b = math.atan2(*(self.light - self.q)[::-1]) - self.h        # positive = light to the left
        near = [1 - 2 * min(1.0, max(0.0, self.ray(self.h + s * math.pi / 6) / self.sight)) for s in (1, -1)]
        return np.array([math.cos(b - math.pi / 4), math.cos(b + math.pi / 4), near[0], near[1]])

    def advance(self, u):
        self.h -= self.dt * self.turn * u                            # positive push turns right
        self.q = self.q + self.dt * self.v * np.array([math.cos(self.h), math.sin(self.h)])
        self.t += 1
        crash = np.abs(self.q).max() > 1 - self.body or \
            any(math.hypot(*(self.q - c)) < 0.12 + self.body for c in self.pillars)
        d = math.hypot(*(self.light - self.q))
        r = (self.d - d) / (self.dt * self.v)                        # +1 straight at the light, -1 away
        if d < self.reach:
            self.hits += 1
            self.light = self.free(0.15)
            d = math.hypot(*(self.light - self.q))
        self.d = d
        return self.obs(), self.crash_reward if crash else 0.3 * r, crash, crash or self.t >= self.max_steps

    def score(self):
        return self.hits

    @staticmethod
    def controller(s):
        near = np.clip((s[2:] + 1) / 2, 0, 1)
        if near.max() > 0.5:
            return 1.0 if near[0] > near[1] else -1.0
        return np.clip(2 * (s[1] - s[0]), -1, 1)


class TimeSeries(Task):
    """Learn an output from recorded or generated time series.

    kind="regress":  X [time, channels], y [time] or [time, outputs]. Reproduce y while X plays.
                     Score: 1 - squared error / variance of y (1 = perfect, 0 = no better than the mean).
    kind="classify": X [trials, time, channels], y one label per trial. The output during the last
                     `respond` samples is the answer. Score: 1 if right, else 0.

    Each sample is held for one control step (20 ms). Scaling uses the training part only. The last
    `held_out` share of a recording (or a random share of the trials) is kept for testing and is
    never shown while learning is on.
    """

    def __init__(self, rng, X, y, kind, respond=3, held_out=0.25, max_steps=250, split_seed=0, names=None,
                 dt=0.02):
        super().__init__(rng, dt, max_steps)
        X, y = np.asarray(X, float), np.asarray(y)
        if kind not in ("regress", "classify"):
            raise ValueError("kind must be 'regress' or 'classify'")
        want = 2 if kind == "regress" else 3
        if X.ndim == want - 1:
            X = X[..., None]
        if X.ndim != want or len(X) != len(y):
            raise ValueError(f"{kind}: X needs {want} dimensions and as many rows as y; got {X.shape} and {y.shape}")
        if not np.isfinite(X).all() or (kind == "regress" and not np.isfinite(y.astype(float)).all()):
            raise ValueError("the data contain missing or infinite values; fill or remove them first")
        self.raw = dict(X=X, y=y, kind=kind, respond=respond, held_out=held_out, max_steps=max_steps,
                        split_seed=split_seed, names=np.array(names if names is not None else []))
        self.kind, self.respond, n = kind, respond, len(X)
        cut = n - int(round(held_out * n))
        if kind == "regress":
            self.train_idx, self.test_idx = np.arange(cut), np.arange(cut, n)
            self.length = min(max_steps, cut, max(n - cut, 1))
            if self.length < 10:
                raise ValueError("too little data: the training and test parts need at least 10 samples each")
        else:
            perm = np.random.default_rng(split_seed).permutation(n)
            self.train_idx, self.test_idx = perm[:cut], perm[cut:]
            self.length = X.shape[1]
            if not 0 < respond <= self.length:
                raise ValueError("respond must be between 1 and the trial length")
        ref = X[self.train_idx].reshape(-1, X.shape[-1])
        self.mean, self.half = ref.mean(0), 2 * ref.std(0)
        self.half[self.half == 0] = 1.0
        self.X = (X - self.mean) / self.half                          # +-2 s.d. fill the electrodes' range
        self.channels = tuple(names) if names is not None else tuple(f"channel {i + 1}" for i in range(X.shape[-1]))
        self.scale = np.ones(X.shape[-1])
        if kind == "regress":
            y = y.astype(float).reshape(n, -1)
            t = y[self.train_idx]
            self.ymean, self.yhalf = t.mean(0), np.maximum(2 * t.std(0), 1e-12)
            self.y = np.clip((y - self.ymean) / self.yhalf, -1, 1)
            self.yz = (y - self.ymean) / self.yhalf                   # unclipped: what it is scored against
            self.yvar = self.yz[self.train_idx].var(0).mean()
            self.n_out, self.score_range = y.shape[1], (0.0, 1.0)
        else:
            self.classes, lab = np.unique(y, return_inverse=True)
            k = len(self.classes)
            if k < 2:
                raise ValueError("classify needs at least two different labels")
            self.labels = lab
            # two classes share one push-pull output; more classes get one output each
            self.n_out = 1 if k == 2 else k
            self.y = (2.0 * lab - 1)[:, None] if k == 2 else 2.0 * np.eye(k)[lab] - 1
            self.score_range = (float(np.bincount(lab).max() / n), 1.0)
        self.testing, self.force_test = False, None

    def reset(self):
        pool = self.test_idx if self.testing else self.train_idx
        self.t, self.out = 0, []
        if self.kind == "classify":
            self.i = int(self.rng.choice(pool)) if self.force_test is None else self.force_test
        else:
            self.i = int(pool[0] + self.rng.integers(len(pool) - self.length + 1))
        return self.obs()

    def obs(self):
        t = min(self.t, self.length - 1)
        return (self.X[self.i, t] if self.kind == "classify" else self.X[self.i + t]).copy()

    def advance(self, u):
        u = np.atleast_1d(np.asarray(u, float))
        self.out.append(u)
        if self.kind == "classify":
            r = float((u * self.y[self.i]).mean()) if self.t >= self.length - self.respond else 0.0
        else:
            r = -float(((u - self.y[self.i + self.t]) ** 2).mean())
        self.t += 1
        return self.obs(), r, False, self.t >= self.length

    def answer(self):
        """Index of the class given by the output in the response window."""
        a = np.mean(self.out[-self.respond:], 0)
        return int(a[0] > 0) if len(self.classes) == 2 else int(np.argmax(a))

    def score(self):
        if self.kind == "classify":
            return float(self.answer() == self.labels[self.i])
        z = self.yz[self.i: self.i + self.t]
        return 1.0 - float(((np.array(self.out) - z) ** 2).mean() / self.yvar)

    def save(self, path):
        np.savez_compressed(path, **self.raw)

    @classmethod
    def load(cls, path, rng):
        d = np.load(path, allow_pickle=False)
        kw = {k: d[k].item() for k in ("kind", "respond", "held_out", "max_steps", "split_seed")}
        return cls(rng, d["X"], d["y"], names=[str(v) for v in d["names"]] or None, **kw)


# Silent control steps (20 ms) between the second pulse and the answer. At -3 the answer is given
# while the second pulse is still on, so no memory is needed. The untrained tissue's activity
# carries the answer for about 40 ms after the pulse and no longer.
DELAYS = (-3, 0, 2, 5)


def pulse_order_trials(per_delay=250, seed=0, pulse=3, gap=2, respond=3, delays=DELAYS, lead=0):
    """Pulse A then B (label 1) or B then A (label 0), then silence, then the answer is read."""
    rng = np.random.default_rng(seed)
    T = lead + 2 * pulse + gap + max(delays) + respond
    X, y, delay = [], [], []
    for d in delays:
        for i in range(per_delay):
            x, first = np.zeros((T, 2)), i % 2             # first = 0: A comes first
            start = lead + max(delays) - d                   # so that every trial ends with the answer
            x[start: start + pulse, first] = 1.0
            x[start + pulse + gap: start + 2 * pulse + gap, 1 - first] = 1.0
            X.append(x); y.append(1 - first); delay.append(d)
    p = rng.permutation(len(X))
    return np.array(X)[p], np.array(y)[p], np.array(delay)[p]


class PulseOrder(TimeSeries):
    """Which of two pulses came last? Nothing on the electrodes says so once the pulses are over."""
    delays = DELAYS
    lead = 0

    def __init__(self, rng, dt=0.02, max_steps=500):
        X, y, self.delay = pulse_order_trials(delays=self.delays, lead=self.lead)
        super().__init__(rng, X, y, "classify", names=("pulse A", "pulse B"), dt=dt)
        # Pulses are rare, so +-2 s.d. is a poor range: map off and on to the two ends instead.
        self.X, self.mean, self.half = 2 * X - 1, np.full(2, 0.5), np.full(2, 0.5)


class PulseOrderLong(PulseOrder):
    """The same with longer silences, 0, 100 and 200 ms, for tissue that should remember for longer."""
    delays = (-3, 0, 5, 10)


class PulseOrderPadded(PulseOrderLong):
    """PulseOrderLong with one silent sample first. Each episode holds its first sample for 100 ms to
    settle, so without it the first pulse of the 200 ms trials lasted 160 ms instead of 60."""
    lead = 1


TASKS = {"cartpole": CartPoleTask, "tracking": Tracking, "pong": Pong, "robot": Robot, "pulse_order": PulseOrder,
         "pulse_order_long": PulseOrderLong, "pulse_order_padded": PulseOrderPadded}

# What differs from the cart-pole settings, for each task. Everything else is shared.
# Chosen on seeds 100-102 (scripts/tune_tasks.py, results/tuning.csv).
SETTINGS = {
    "cartpole": {},
    "tracking": dict(force_max=1.0, signal_rms=0.1, eta_homeo=1e-3, critic_warmup=10, gamma=0.95, gamma2=0.0),
    "pong": dict(force_max=1.0, signal_rms=0.1, eta_homeo=1e-3),
    "robot": dict(force_max=1.0, signal_rms=0.1, gamma=0.98, gamma2=0.0),
    "pulse_order": dict(force_max=1.0, signal_rms=0.1, eta_homeo=3e-4, gamma=0.0, gamma2=0.0),
    "series": dict(force_max=1.0, signal_rms=0.1, eta_homeo=1e-3, critic_warmup=10, gamma=0.0, gamma2=0.0),
}
SETTINGS["pulse_order_long"] = SETTINGS["pulse_order_padded"] = SETTINGS["pulse_order"]
