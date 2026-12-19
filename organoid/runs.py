"""Save and reload training runs.

A run directory holds:
    config.json            every parameter
    history.csv            steps balanced, per training episode
    evals.csv              performance with learning off, at each checkpoint
    ckpt_<steps>.npz       everything that changed during training, at that point
"""
import csv
import json
from pathlib import Path

import numpy as np

from .config import Config
from .experiment import Experiment
from .tasks import TimeSeries


def checkpoint(exp, folder):
    t = exp.tissue
    path = Path(folder) / f"ckpt_{exp.steps:08d}.npz"
    np.savez_compressed(path, W=t.W, W_slow=t.W_slow, r_slow=t.r_slow, x_mean=t.x_mean, d_mean=t.d_mean,
                        critic=exp.critic.w, steps=exp.steps, history=np.array(exp.history), power=exp.power,
                        **({} if exp.ms_local is None else dict(ms_local=exp.ms_local, ms_ref=exp.ms_ref)))
    return path


def train_run(cfg, folder, steps, n_ckpt=10, eval_episodes=50, verbose=True, env=None):
    """Train for a fixed amount of experience (control steps), checkpointing evenly.

    env: a TimeSeries holding your own data, when cfg.task is "series"; it is saved with the run.
    """
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty; choose another name or delete it")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg.dict(), indent=2))
    exp = Experiment(cfg, env)
    if cfg.task == "series":
        env.save(folder / "data.npz")
    best = exp.env.score_range[1]
    rows = []
    for k in range(n_ckpt + 1):
        while exp.steps < steps * k / n_ckpt:
            exp.episode(learn=True)
        checkpoint(exp, folder)
        ev = exp.evaluate(eval_episodes)
        rate = float(exp.tissue.r_slow[: cfg.n_exc].mean())
        rows.append([exp.steps, len(exp.history), ev.mean(), np.median(ev),
                     (ev >= best).mean(), rate])
        if verbose:
            print(f"{folder.name}: steps {exp.steps:7d}  episodes {len(exp.history):5d}  "
                  f"{'balanced' if cfg.task == 'cartpole' else 'score'} {ev.mean():6.{1 if cfg.task == 'cartpole' else 3}f}  rate {rate:5.1f} Hz", flush=True)
        with open(folder / "evals.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["steps", "episodes", "mean", "median", "frac_full", "exc_rate_hz"])
            w.writerows(rows)
        with open(folder / "history.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "steps_balanced" if cfg.task == "cartpole" else "score"])
            w.writerows(enumerate(exp.history, 1))
    return exp


def checkpoints(folder):
    return sorted(Path(folder).glob("ckpt_*.npz"))


def load_run(folder, at=None):
    """Rebuild a run at the checkpoint nearest to `at` training steps (default: the last).

    The seed in config.json regenerates the fixed wiring (electrodes, motor pools).
    """
    folder = Path(folder)
    files = checkpoints(folder)
    if not files:
        raise FileNotFoundError(f"no checkpoints in {folder}")
    if at is None:
        path = files[-1]
    else:
        path = min(files, key=lambda p: abs(int(p.stem.split("_")[1]) - at))
    kw = json.loads((folder / "config.json").read_text())
    kw.setdefault("gamma2", 0.0)            # runs saved before this option existed
    env = TimeSeries.load(folder / "data.npz", np.random.default_rng()) if kw.get("task") == "series" else None
    exp = Experiment(Config(**kw), env)
    d = np.load(path)
    t = exp.tissue
    t.W[:], t.W_slow[:] = d["W"], d["W_slow"]
    t.r_slow[:], t.x_mean[:] = d["r_slow"], d["x_mean"]
    if "d_mean" in d:
        t.d_mean[:] = d["d_mean"]
    exp.critic.w[:] = d["critic"].reshape(exp.critic.w.shape)
    exp.steps, exp.history = int(d["steps"]), d["history"].tolist()
    if "power" in d:
        exp.power = float(d["power"])
    if "ms_local" in d:
        exp.ms_local, exp.ms_ref = d["ms_local"].copy(), d["ms_ref"].copy()
    return exp
