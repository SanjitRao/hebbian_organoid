"""Electrode array: state -> stimulation pulses, and spikes -> force. Nothing here learns."""
import numpy as np

# Values of (x, xdot, theta, thetadot) mapped to +-1 on the tuned electrodes.
STATE_SCALE = np.array([2.4, 1.5, 0.12, 1.0])


class Stimulator:
    """Each state variable drives a bank of electrodes with overlapping tuning curves.

    Electrodes sit on a square grid over the sheet that holds the neurons. Pulse amplitude
    falls off with distance as 1/(1 + (d/d0)^2), times per-neuron variability, so an
    electrode reaches every neuron but mostly drives its neighbours. `coverage` < 1 cuts
    each electrode off from a random subset; amplitudes are then rescaled by 1/coverage
    so that the total injected drive is unchanged.
    """

    def __init__(self, cfg, n, rng):
        self.cfg = cfg
        self.vars = np.array([0, 1, 2, 3] if cfg.observe == "full" else [0, 2])
        k = cfg.electrodes_per_var
        self.centers = np.linspace(-1, 1, k)
        self.width = cfg.tuning_width * 2.0 / (k - 1)
        self.n_electrodes = k * self.vars.size
        side = int(np.ceil(np.sqrt(self.n_electrodes)))
        g = (np.arange(side) + 0.5) / side
        sites = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        self.sites = sites[rng.permutation(len(sites))[: self.n_electrodes]]
        self.pos = rng.random((n, 2))
        d = np.linalg.norm(self.pos[:, None] - self.sites[None], axis=-1)
        field = 1.0 / (1.0 + (d / cfg.field_radius) ** 2)
        amp = cfg.stim_gain * field * rng.gamma(4.0, 0.25, d.shape)
        mask = rng.random(d.shape) < cfg.coverage
        Win = amp * mask / cfg.coverage
        if cfg.layout == "segregated":
            Win[:cfg.n_feedback] = 0.0                       # feedback neurons
            Win[cfg.n_feedback + cfg.n_sensory:] = 0.0       # motor and inhibitory neurons
        if cfg.feedback != "global":                         # one more electrode: feedback
            fb = np.zeros((n, 1))
            fb[:cfg.n_feedback] = cfg.fb_amp
            Win = np.hstack([Win, fb])
        self.Win = np.ascontiguousarray(Win.T).astype(np.float64)     # [electrode, neuron]

    def stim(self, state, signal=0.0):
        """Pulse rates of every electrode. `signal` is the training signal, if it is stimulated.

        state=None means no sensory stimulation (between episodes).
        """
        r = np.zeros(self.n_electrodes) if state is None else self.rates(state)
        if self.cfg.feedback == "global":
            return r
        c = self.cfg
        return np.append(r, c.fb_rate * np.clip(1.0 + c.fb_gain * signal, 0.0, 2.0))

    def rates(self, state):
        s = np.clip(state[self.vars] / STATE_SCALE[self.vars], -1, 1)
        act = np.exp(-0.5 * ((s[:, None] - self.centers) / self.width) ** 2)
        return (act * self.cfg.stim_rate).ravel()


class Readout:
    """Fixed push-pull decoder: force = F_max * clip(gain * (rate_right - rate_left))."""

    def __init__(self, cfg, rng):
        first = cfg.n_feedback + cfg.n_sensory if cfg.layout == "segregated" else 0
        half = min(cfg.n_motor, (cfg.n_exc - first) // 2)
        idx = first + rng.permutation(cfg.n_exc - first)[: 2 * half]
        self.right, self.left = idx[:half], idx[half:]
        self.gain, self.fmax = cfg.readout_gain, cfg.force_max

    def force(self, r_out):
        d = r_out[self.right].mean() - r_out[self.left].mean()
        return self.fmax * float(np.clip(self.gain * d, -1, 1))
