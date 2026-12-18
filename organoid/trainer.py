"""The trainer: turns task outcome into ONE scalar per control step.

It stands in for the computer of a closed-loop rig. It never sees spikes or weights and
never emits an action, so anything the organoid learns about *which way to push* must come
from its own Hebbian eligibility traces.
"""
import numpy as np
from .cartpole import X_LIM
from .mea import STATE_SCALE


def features(state, scale=STATE_SCALE):
    """A constant, the scaled inputs and their products (squares only, beyond 12 inputs)."""
    s = np.clip(state / scale, -1.5, 1.5)
    pairs = np.outer(s, s)[np.triu_indices(len(s))] if len(s) <= 12 else s * s
    return np.concatenate([[1.0], s, pairs])


class Critic:
    """Linear TD(lambda) on quadratic state features, with one or two horizons.

    Reward is -1 at failure, plus an optional per-step reward center_reward * (1 - (x/X)^2).
    With two discount factors the training signal is the mean of their TD errors.
    """

    def __init__(self, cfg, scale=STATE_SCALE):
        self.c, self.scale = cfg, np.asarray(scale, float)
        self.gammas = np.array([cfg.gamma] + ([cfg.gamma2] if cfg.gamma2 > 0 else []))
        self.w = np.zeros((len(self.gammas), len(features(self.scale, self.scale))))
        self.z = np.zeros_like(self.w)

    def start(self):
        self.z[:] = 0.0

    def td(self, s, s2, failed, learn=True, reward=None):
        """`reward` defaults to the cart-pole rule described above."""
        f = features(s, self.scale)
        v2 = np.zeros(len(self.gammas)) if failed else self.w @ features(s2, self.scale)
        if reward is None:
            reward = -1.0 if failed else self.c.center_reward * (1.0 - (s2[0] / X_LIM) ** 2)
        delta = reward + self.gammas * v2 - self.w @ f
        if learn:
            self.z = (self.gammas * self.c.lam)[:, None] * self.z + f
            self.w += self.c.eta_critic * delta[:, None] * self.z / (1.0 + f @ f)
        return float(delta.mean())
