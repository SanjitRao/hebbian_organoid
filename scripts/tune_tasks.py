"""Tuning for the tasks beyond cart-pole. Uses seeds 100-102 only, never the reported ones.

    python scripts/tune_tasks.py round1 --workers 7

Appends to results/tuning.csv.
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np                          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid import Config, Experiment      # noqa: E402
from organoid.tasks import SETTINGS, TASKS          # noqa: E402

STIM = dict(layout="segregated", feedback="dendrite", eta=0.6)
ROUNDS = {
    "round1": {
        "tracking": [{}, dict(gamma=0.0), dict(gamma=0.98), dict(signal_rms=0.1)],
        "pong": [{}, dict(gamma2=0.0), dict(gamma=0.95, gamma2=0.0), dict(signal_rms=0.1)],
        "robot": [{}, dict(gamma=0.0), dict(gamma=0.98), dict(signal_rms=0.1)],
        "pulse_order": [{}, dict(signal_rms=0.1), dict(signal_rms=0.2), dict(tau_elig=150.0)],
    },
    # keys starting with "_" change the task itself, not the organoid
    "round2": {
        "tracking": [dict(signal_rms=0.2), dict(signal_rms=0.1, gamma=0.95), dict(signal_rms=0.2, eta_homeo=3e-4)],
        "pong": [dict(signal_rms=0.1, _hit_reward=1.0), dict(signal_rms=0.2, _hit_reward=1.0),
                 dict(signal_rms=0.2, _hit_reward=1.0, gamma=0.95, gamma2=0.0),
                 dict(signal_rms=0.2, _hit_reward=1.0, _scale=[0.4, 1.5, 1.0, 1.0])],
        "robot": [dict(signal_rms=0.1, _crash_reward=-3.0), dict(signal_rms=0.2, _crash_reward=-3.0),
                  dict(signal_rms=0.2, _crash_reward=-3.0, gamma=0.95)],
    },
    # pulse order with a memory-free condition added, and a smoother decoder for raw outputs
    "round3": {
        "pulse_order": [{}, dict(signal_rms=0.1), dict(signal_rms=0.1, eta_homeo=3e-4),
                        dict(signal_rms=0.1, readout_gain=0.2)],
    },
    "round4": {
        "tracking": [dict(signal_rms=0.1, gamma=0.95, eta_homeo=1e-3),
                     dict(signal_rms=0.1, gamma=0.95, _scale=[0.3, 1.5, 1.0, 2.0]),
                     dict(signal_rms=0.1, gamma=0.95, eta_homeo=1e-3, _scale=[0.3, 1.5, 1.0, 2.0])],
        "pong": [dict(signal_rms=0.1, _hit_reward=1.0, _scale=[0.4, 1.5, 1.0, 1.0]),
                 dict(signal_rms=0.1, _hit_reward=1.0, _scale=[0.4, 1.5, 1.0, 1.0], eta_homeo=1e-3),
                 dict(signal_rms=0.2, _hit_reward=1.0, _scale=[0.4, 1.5, 1.0, 1.0], eta_homeo=1e-3),
                 dict(signal_rms=0.2, _hit_reward=1.0, _scale=[0.25, 1.5, 1.0, 1.0], eta_homeo=1e-3)],
        "robot": [dict(signal_rms=0.1, _crash_reward=-3.0, gamma=0.98),
                  dict(signal_rms=0.1, _crash_reward=-3.0, gamma=0.98, eta_homeo=1e-3),
                  dict(signal_rms=0.1, _crash_reward=-3.0, gamma=0.95, eta_homeo=1e-3)],
    },
    # the chosen settings, with feedback by stimulation; and the last open choices
    "round5": {
        "tracking": [dict(STIM, signal_rms=0.1, gamma=0.95, eta_homeo=1e-3, _scale=[0.3, 1.5, 1.0, 2.0])],
        "pong": [dict(STIM, signal_rms=0.1, _hit_reward=1.0, _scale=[0.3, 1.5, 1.0, 1.0], eta_homeo=1e-3),
                 dict(signal_rms=0.1, _hit_reward=1.0, _scale=[0.3, 1.5, 1.0, 1.0], eta_homeo=1e-3)],
        "robot": [dict(STIM, signal_rms=0.1, _crash_reward=-3.0, gamma=0.98, eta_homeo=1e-3)],
        "pulse_order": [dict(signal_rms=0.1, eta_homeo=1e-3),
                        dict(STIM, signal_rms=0.1, eta_homeo=1e-3)],
    },
}
N_EVAL = {"tracking": 20, "pong": 40, "robot": 40, "pulse_order": 250}


def job(a):
    rnd, task, change, seed, steps = a
    for k in [k for k in change if k[0] == "_"]:
        setattr(TASKS[task], k[1:], np.array(change[k]) if k == "_scale" else change[k])
    own = {k: v for k, v in change.items() if k[0] != "_"}
    cfg = Config(task=task, seed=seed).but(**{**SETTINGS[task], **own})
    e, out = Experiment(cfg), []
    for k in range(1, 4):
        while e.steps < steps * k / 3:
            e.episode(learn=True)
        out.append(round(float(e.evaluate(N_EVAL[task]).mean()), 3))
    return [rnd, task, repr(change), seed, steps, *out, round(float(e.tissue.r_slow[:cfg.n_exc].mean()), 1)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("round", choices=ROUNDS)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--steps", type=int, default=60_000)
    a = ap.parse_args()
    jobs = [(a.round, t, c, s, a.steps) for t, cs in ROUNDS[a.round].items() for c in cs for s in (100, 101, 102)]
    path, new = ROOT / "results" / "tuning.csv", not (ROOT / "results" / "tuning.csv").exists()
    with Pool(a.workers, maxtasksperchild=1) as p, open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["round", "task", "change", "seed", "steps", "score_1", "score_2", "score_3", "rate_hz"])
        for r in p.imap(job, jobs, chunksize=1):
            w.writerow(r); f.flush(); print(*r, flush=True)
