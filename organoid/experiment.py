"""Closed loop: task -> electrodes -> tissue -> fixed readout -> task."""
import numpy as np
from .mea import Readout, Stimulator
from .network import Tissue, seed_numba
from .tasks import TASKS
from .trainer import Critic


class Experiment:
    def __init__(self, cfg, env=None):
        """env: a ready-made task (needed for recorded data); otherwise cfg.task is created."""
        if env is None and cfg.task not in TASKS:
            raise ValueError(f"unknown task {cfg.task!r}; choose from {sorted(TASKS)}, or pass env")
        if cfg.feedback != "global" and cfg.layout != "segregated":
            raise ValueError("stimulated feedback needs layout='segregated'")
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        seed_numba(cfg.seed)
        if env is None and cfg.task != "cartpole":
            env = TASKS[cfg.task](self.rng, cfg.control_ms / 1000, cfg.max_steps)
        spec = env or TASKS["cartpole"]
        self.stim = Stimulator(cfg, cfg.n_exc + cfg.n_inh, self.rng, spec.scale)
        self.tissue = Tissue(cfg, self.stim.Win.shape[0], self.rng)
        self.readout = Readout(cfg, self.rng, spec.n_out)
        self.env = env or TASKS["cartpole"](self.rng, cfg.control_ms / 1000, cfg.max_steps)
        self.env.rng = self.rng
        self.critic = Critic(cfg, spec.scale)
        self.power = cfg.signal_rms ** 2  # running mean square of the raw training signal
        self.steps = 0                    # total training steps experienced
        self.history = []                 # score of each training episode (cart-pole: steps balanced)
        self._past = []                   # past modulator values, for the yoked control
        self.ms_local = self.ms_ref = None  # per-neuron gate (local_gate), set on first use

    def modulator(self, s, s2, failed, reward=None):
        """The training signal, rescaled to a standard size if cfg.signal_rms is set."""
        raw, c = self._signal(s, s2, failed, reward), self.cfg
        if not c.signal_rms or c.modulator in ("none", "constant"):
            return raw
        self.power += 0.001 * (raw * raw - self.power)
        return float(np.clip(raw * c.signal_rms / np.sqrt(self.power + 1e-12), -1, 1))

    def _signal(self, s, s2, failed, reward):
        m = self.cfg.modulator
        if m == "none":
            return 0.0
        if m == "constant":
            return 0.1
        if m == "reward":
            return reward if reward is not None else -1.0 if failed else 0.0
        delta = self.critic.td(s, s2, failed, reward=reward)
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
        z[:] = k * z + c.explore_sd * np.sqrt(1 - k * k) * self.rng.standard_normal(z.size)
        cur = np.zeros(self.tissue.n)
        for i, (r, l) in enumerate(zip(np.atleast_2d(self.readout.right), np.atleast_2d(self.readout.left))):
            cur[r], cur[l] = z[2 * i], z[2 * i + 1]
        return cur

    def _gate(self):
        """Performance-dependent plasticity: a tissue that is doing well changes less."""
        c, h = self.cfg, self.history
        low, high = self.env.score_range
        recent = (np.mean(h[-20:]) - low) / (high - low) if h else 0.0
        return (1.0 - min(1.0, max(0.0, recent))) ** c.gate

    def _learn(self, mod, gate):
        """Apply the third factor: broadcast, read from dendrites, or constant."""
        c, t = self.cfg, self.tissue
        if c.feedback == "dendrite":
            mod = t.third
            if c.local_gate > 0:
                gate = self._local_gate(mod)
        elif c.feedback == "soma":
            mod = c.soma_mod
        t.learn(gate * mod)

    def _local_gate(self, m):
        """Each neuron's own gate, in place of the global one: (recent / largest) mean-square reading.

        Large readings are frequent while the tissue fails often and rarer as it improves, so this
        stands in for performance using only what the neuron receives.
        """
        c = self.cfg
        if self.ms_local is None:
            self.ms_local, self.ms_ref = m * m, m * m + 1e-12
        self.ms_local = self.ms_local + (m * m - self.ms_local) / c.tau_local_gate
        self.ms_ref = np.maximum(self.ms_ref, self.ms_local)
        return (self.ms_local / self.ms_ref) ** (c.local_gate / 2)

    def episode(self, learn=True, record=False):
        c, t = self.cfg, self.tissue
        Win, stimulated = self.stim.Win, c.feedback != "global"
        self.env.testing = not learn
        s = self.env.reset()
        t.reset_state(self.rng)
        self.critic.start()
        # Let the tissue settle on the initial state before the pole is released.
        t.run(self.stim.stim(s), Win, 100, False)
        plastic = learn and c.modulator != "none"
        log = {"state": [], "force": [], "mod": [], "raster": []}
        warm = len(self.history) < c.critic_warmup
        gate = self._gate()
        z = c.explore_sd * self.rng.standard_normal(2 * self.env.n_out)
        mod, done = 0.0, False
        while not done:
            cur = self.explore(z) if learn else None
            # stimulated feedback reports on the previous step: it cannot arrive sooner
            raster = t.run(self.stim.stim(s, mod), Win, c.control_ms, plastic, cur)
            f = self.readout.force(t.r_out)
            s2, reward, failed, done = self.env.advance(f)
            if plastic:
                mod = self.modulator(s, s2, failed, None if c.task == "cartpole" else reward)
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
            self.history.append(self.env.score())
            self.steps += self.env.t
        if record:
            log = {k: np.concatenate(v) if k == "raster" else np.array(v) for k, v in log.items()}
            return self.env.score(), log
        return self.env.score()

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
