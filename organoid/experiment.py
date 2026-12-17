"""Closed loop: cart-pole -> electrodes -> tissue -> fixed readout -> cart-pole."""
import numpy as np
from .cartpole import CartPole
from .mea import Readout, Stimulator
from .network import Tissue, seed_numba
from .trainer import Critic


class Experiment:
    def __init__(self, cfg):
        if cfg.feedback != "global" and cfg.layout != "segregated":
            raise ValueError("stimulated feedback needs layout='segregated'")
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        seed_numba(cfg.seed)
        self.stim = Stimulator(cfg, cfg.n_exc + cfg.n_inh, self.rng)
        self.tissue = Tissue(cfg, self.stim.Win.shape[0], self.rng)
        self.readout = Readout(cfg, self.rng)
        self.env = CartPole(self.rng, cfg.control_ms / 1000, cfg.max_steps)
        self.critic = Critic(cfg)
        self.steps = 0                    # total training steps experienced
        self.history = []                 # steps balanced in each training episode
        self._past = []                   # past modulator values, for the yoked control

    def modulator(self, s, s2, failed):
        m = self.cfg.modulator
        if m == "none":
            return 0.0
        if m == "constant":
            return 0.1
        if m == "reward":
            return -1.0 if failed else 0.0
        delta = self.critic.td(s, s2, failed)
        if m == "yoked":
            # Same distribution of training signals, but uncorrelated with behaviour.
            self._past.append(delta)
            if len(self._past) > 5000:
                self._past.pop(0)
            return self._past[self.rng.integers(len(self._past))]
        return delta

    def explore(self, z):
        """Ornstein-Uhlenbeck fluctuation, one independent value per motor pool."""
        c = self.cfg
        k = np.exp(-c.control_ms / c.explore_tau)
        z[:] = k * z + c.explore_sd * np.sqrt(1 - k * k) * self.rng.standard_normal(2)
        cur = np.zeros(self.tissue.n)
        cur[self.readout.right], cur[self.readout.left] = z
        return cur

    def _gate(self):
        """Performance-dependent plasticity: a tissue that is doing well changes less."""
        c, h = self.cfg, self.history
        recent = np.mean(h[-20:]) if h else 0.0
        return (1.0 - recent / c.max_steps) ** c.gate

    def _learn(self, mod, gate):
        """Apply the third factor: broadcast, read from dendrites, or constant."""
        c, t = self.cfg, self.tissue
        if c.feedback == "dendrite":
            mod = t.third
        elif c.feedback == "soma":
            mod = c.soma_mod
        t.learn(gate * mod)

    def episode(self, learn=True, record=False):
        c, t = self.cfg, self.tissue
        Win, stimulated = self.stim.Win, c.feedback != "global"
        s = self.env.reset()
        t.reset_state(self.rng)
        self.critic.start()
        # Let the tissue settle on the initial state before the pole is released.
        t.run(self.stim.stim(s), Win, 100, False)
        plastic = learn and c.modulator != "none"
        log = {"state": [], "force": [], "mod": [], "raster": []}
        warm = len(self.history) < c.critic_warmup
        gate = self._gate()
        z = c.explore_sd * self.rng.standard_normal(2)
        mod, done = 0.0, False
        while not done:
            cur = self.explore(z) if learn else None
            # stimulated feedback reports on the previous step: it cannot arrive sooner
            raster = t.run(self.stim.stim(s, mod), Win, c.control_ms, plastic, cur)
            f = self.readout.force(t.r_out)
            s2, failed, done = self.env.step(f)
            if plastic:
                mod = self.modulator(s, s2, failed)
                if not warm:
                    self._learn(mod, gate)
            if record:
                log["state"].append(s); log["force"].append(f)
                log["mod"].append(mod); log["raster"].append(raster)
            s = s2
        if plastic and stimulated:        # the outcome is only known now: stimulate it
            for _ in range(c.fb_outcome_ms // c.control_ms):
                t.run(self.stim.stim(None, mod), Win, c.control_ms, True)
                if not warm:
                    self._learn(mod, gate)
        if learn:
            self.history.append(self.env.t)
            self.steps += self.env.t
        if record:
            log = {k: np.concatenate(v) if k == "raster" else np.array(v) for k, v in log.items()}
            return self.env.t, log
        return self.env.t

    def train(self, episodes):
        for _ in range(episodes):
            self.episode(learn=True)
        return np.array(self.history)

    def rest(self, minutes):
        """Spontaneous activity with no task and no stimulation, while plasticity stays on.

        With global feedback the third factor is zero, so only homeostasis and consolidation
        act. With dendritic feedback, spontaneous spikes of the feedback neurons still reach
        the dendrites and can change weights.
        """
        c, t = self.cfg, self.tissue
        off = np.zeros(self.stim.Win.shape[0])
        gate = self._gate()
        t.reset_state(self.rng)
        for _ in range(int(minutes * 60_000 / c.control_ms)):
            t.run(off, self.stim.Win, c.control_ms, True)
            self._learn(0.0, gate)

    def evaluate(self, episodes=100):
        """Performance with plasticity switched off."""
        return np.array([self.episode(learn=False) for _ in range(episodes)])
