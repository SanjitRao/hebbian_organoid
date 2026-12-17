"""Retention and robustness of trained organoids (learning off during every test).

    python scripts/stress_test.py feedback seg_stim --workers 7

Writes results/stress.csv with one row per run and test.
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np                           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid.runs import load_run           # noqa: E402

N = 40


def lesion(exp, frac):
    """Silence a random fraction of excitatory neurons by cutting their output."""
    ne = exp.cfg.n_exc
    dead = exp.rng.permutation(ne)[: int(frac * ne)]
    exp.tissue.W[:, dead] = 0.0
    keep = np.ones(ne, bool)
    keep[dead] = False
    r = exp.readout
    r.right, r.left = r.right[keep[r.right]], r.left[keep[r.left]]


TESTS = {
    "baseline": lambda e: None,
    "pole half length": lambda e: setattr(e.env, "half_len", 0.25),
    "pole double length": lambda e: setattr(e.env, "half_len", 1.0),
    "pole mass x3": lambda e: setattr(e.env, "m_pole", 0.3),
    "motor 25% weaker": lambda e: setattr(e.env, "force_scale", 0.75),
    "10% of neurons lost": lambda e: lesion(e, 0.1),
    "25% of neurons lost": lambda e: lesion(e, 0.25),
    "10 min rest": lambda e: e.rest(10),
    "45 min rest": lambda e: e.rest(45),
}


def job(a):
    folder, test = a
    e = load_run(folder)
    e.rng = e.env.rng = np.random.default_rng(12345)
    TESTS[test](e)
    v = e.evaluate(N)
    cond, seed = folder.name.rsplit("_s", 1)
    return cond, int(seed), test, float(v.mean()), float((v >= e.cfg.max_steps).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conditions", nargs="+")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    runs = [d for c in a.conditions for d in sorted((ROOT / "results" / "runs").glob(f"{c}_s[0-9]*"))
            if (d / "DONE").exists()]
    with Pool(a.workers) as p:
        rows = p.map(job, [(d, t) for d in runs for t in TESTS], chunksize=1)
    with open(ROOT / "results" / "stress.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "test", "mean", "frac_full"])
        w.writerows(rows)
    for c in a.conditions:
        print(c)
        for t in TESTS:
            v = [r[3] for r in rows if r[0] == c and r[2] == t]
            print(f"   {t:22s} {np.mean(v):6.0f} +- {np.std(v, ddof=1):4.0f}")
