"""Train an organoid on your own time series, in one call.

    import organoid
    net = organoid.fit(X, y)              # X [time, channels], y [time]: learn to output y
    net = organoid.fit(X, labels)         # X [trials, time, channels], one label per trial
    net = organoid.fit(series, forecast=5)        # learn to predict the series 5 samples ahead
    net.report(); net.predict(X_new); net.save("my_organoid")

Only synapses inside the tissue learn. The electrodes and the decoder stay as they were at the start.
"""
import json
from pathlib import Path

import numpy as np

from .config import Config
from .experiment import Experiment
from .runs import checkpoint, load_run
from .tasks import SETTINGS, TimeSeries


class TrainedOrganoid:
    def __init__(self, exp, before=None):
        self.exp, self.task, self.before = exp, exp.env, before

    def score(self, episodes=None):
        """Score on the held-out part: accuracy, or 1 - error / variance."""
        t = self.task
        if t.kind == "classify":
            out = []
            for i in t.test_idx if episodes is None else t.test_idx[:episodes]:
                t.force_test = int(i)
                out.append(self.exp.episode(learn=False))
            t.force_test = None
            return float(np.mean(out))
        return float(self.exp.evaluate(episodes or 40).mean())

    def baselines(self):
        """What is achieved on the same held-out data without an organoid."""
        t = self.task
        if t.kind == "classify":
            top = np.bincount(t.labels[t.train_idx]).argmax()
            return {"most common class": float((t.labels[t.test_idx] == top).mean())}
        A = np.c_[np.ones(len(t.X)), t.X]
        w = np.linalg.lstsq(A[t.train_idx], t.yz[t.train_idx], rcond=None)[0]
        err = ((A @ w - t.yz)[t.test_idx] ** 2).mean()
        return {"always the mean": 1 - float((t.yz[t.test_idx] ** 2).mean() / t.yvar),
                "linear regression on the current sample": 1 - float(err / t.yvar)}

    def report(self):
        s = self.score()
        print(f"held-out score {s:.3f}" + ("" if self.before is None else f"   (before training {self.before:.3f})"))
        for k, v in self.baselines().items():
            print(f"   {k}: {v:.3f}")
        return s

    def predict(self, X):
        """Outputs for new data in the original units, or labels for a batch of trials."""
        t, e = self.task, self.exp
        X = np.asarray(X, float)
        D = len(t.scale)
        if X.ndim == (1 if t.kind == "regress" else 2):
            X = X[..., None]
        if X.shape[-1] != D or X.ndim != (2 if t.kind == "regress" else 3):
            raise ValueError(f"expected {'[time' if t.kind == 'regress' else '[trials, time'}, {D}], got {X.shape}")
        Z = (X - t.mean) / t.half
        if t.kind == "regress":
            return self._play(Z) * t.yhalf + t.ymean
        ans = [self._play(z)[-t.respond:].mean(0) for z in Z]
        return t.classes[[int(a[0] > 0) if len(t.classes) == 2 else int(np.argmax(a)) for a in ans]]

    def _play(self, Z):
        e, out = self.exp, []
        e.tissue.reset_state(e.rng)
        e.tissue.run(e.stim.stim(Z[0]), e.stim.Win, 100, False)
        for z in Z:
            e.tissue.run(e.stim.stim(z), e.stim.Win, e.cfg.control_ms, False)
            out.append(np.atleast_1d(e.readout.force(e.tissue.r_out)))
        return np.array(out)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("ckpt_*.npz"):
            old.unlink()
        (folder / "config.json").write_text(json.dumps(self.exp.cfg.dict(), indent=2))
        self.task.save(folder / "data.npz")
        checkpoint(self.exp, folder)


def load(folder):
    return TrainedOrganoid(load_run(folder))


def fit(X, y=None, forecast=0, kind=None, steps=150_000, seed=0, respond=3, held_out=0.25,
        feedback="global", names=None, verbose=True, **config):
    """Train an organoid on a time series. Each sample lasts 20 ms of tissue time.

    y          the output to learn: one value (or row) per sample, or one label per trial
    forecast   instead of y: predict X this many samples ahead
    kind       "regress" or "classify"; by default, classify if X has three dimensions
    steps      training length in samples shown; 150,000 is what the paper uses
    feedback   "global", or "stimulation" to deliver the training signal through neurons
    config     any other field of organoid/config.py
    """
    X = np.asarray(X, float)
    if (y is None) == (forecast == 0):
        raise ValueError("give either y or forecast")
    if forecast:
        if X.ndim > 2:
            raise ValueError("forecast needs one continuous recording: [time] or [time, channels]")
        X, y = X[:-forecast], X[forecast:]
    kind = kind or ("classify" if X.ndim == 3 else "regress")
    cfg = Config(task="series", seed=seed).but(**SETTINGS["series"])
    if feedback == "stimulation":
        cfg = cfg.but(layout="segregated", feedback="dendrite", eta=0.6)
    elif feedback != "global":
        raise ValueError("feedback must be 'global' or 'stimulation'")
    if kind == "regress":                 # the raw output is scored, so use a smoother fixed decoder
        cfg = cfg.but(tau_readout=100.0, readout_gain=0.1)
    cfg = cfg.but(**config)
    env = TimeSeries(np.random.default_rng(seed), X, y, kind, respond, held_out, names=names)
    net = TrainedOrganoid(Experiment(cfg, env))
    net.before = net.score()
    for k in range(1, 11):
        while net.exp.steps < steps * k / 10:
            net.exp.episode(learn=True)
        if verbose:
            h = net.exp.history[-100:]
            print(f"{net.exp.steps:8d} steps   recent training score {np.mean(h):.3f}", flush=True)
    return net
