"""Retention and robustness on the tasks beyond cart-pole (learning off during every test).

    python scripts/stress_tasks.py --workers 7        # writes results/tasks_stress.csv
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np                                    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from organoid.runs import load_run                    # noqa: E402
from rest_test import rest                            # noqa: E402
from run_tasks import N_EVAL, TASK_NAMES              # noqa: E402
from stress_test import lesion                        # noqa: E402

COMMON = {
    "baseline": lambda e: None,
    "10% of neurons lost": lambda e: lesion(e, 0.10),
    "25% of neurons lost": lambda e: lesion(e, 0.25),
    "10 min rest": lambda e: rest(e, "normal"),
    "10 min rest, steady feedback stimulation": lambda e: rest(e, "tonic"),
}
OWN = {
    "tracking": {"target 1.5x faster": lambda e: setattr(e.env, "speed", 1.5),
                 "motor 25% weaker": lambda e: setattr(e.readout, "fmax", 0.75)},
    "pong": {"ball 1.5x faster": lambda e: setattr(e.env, "speed", 1.5),
             "motor 25% weaker": lambda e: setattr(e.readout, "fmax", 0.75)},
    "robot": {"twice as many pillars": lambda e: setattr(e.env, "n_pillars", 4),
              "motor 25% weaker": lambda e: setattr(e.readout, "fmax", 0.75)},
    "pulse_order": {},
}


def job(a):
    task, cond, seed, test = a
    e = load_run(ROOT / "results" / "tasks" / task / f"{cond}_s{seed}")
    e.rng = e.env.rng = np.random.default_rng(12345)
    {**COMMON, **OWN[task]}[test](e)
    if task == "pulse_order" and test == "baseline":          # also: accuracy at each delay
        out = []
        for d in np.unique(e.env.delay):
            ok = []
            for i in [i for i in e.env.test_idx if e.env.delay[i] == d]:
                e.env.force_test = int(i)
                ok += [e.episode(learn=False) for _ in range(3)]
            out.append((task, cond, seed, f"delay {20 * d} ms", float(np.mean(ok))))
        e.env.force_test = None
        return out + [(task, cond, seed, test, float(e.evaluate(N_EVAL[task]).mean()))]
    return [(task, cond, seed, test, float(e.evaluate(N_EVAL[task]).mean()))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    jobs = [(t, c, s, k) for t in TASK_NAMES for c in ("feedback", "seg_stim") for s in range(10, 22)
            for k in {**COMMON, **OWN[t]} if not (c == "feedback" and "steady" in k)]
    jobs += [("pulse_order", "yoked", s, "baseline") for s in range(10, 22)]
    with Pool(a.workers) as p, open(ROOT / "results" / "tasks_stress.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "condition", "seed", "test", "score"])
        for rows in p.imap(job, jobs, chunksize=1):
            w.writerows(rows); f.flush()
