"""Why does stimulation-trained tissue forget at rest? Ten minutes of rest, four ways.

    python scripts/rest_test.py

Writes results/rest.csv. Learning is off during the test episodes that follow.
"""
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

MODES = {"no rest": None,
         "rest": "normal",                                  # as in stress_test.py
         "rest, third factor blocked": "blocked",           # homeostasis and consolidation only
         "rest, steady feedback stimulation": "tonic"}      # feedback electrode at its zero-signal rate


def rest(e, how, minutes=10):
    c, t = e.cfg, e.tissue
    gate = e._gate()
    t.reset_state(e.rng)
    drive = e.stim.stim(None, 0.0) if how == "tonic" else np.zeros(e.stim.Win.shape[0])
    for _ in range(int(minutes * 60_000 / c.control_ms)):
        t.run(drive, e.stim.Win, c.control_ms, True)
        if how == "blocked":
            t.learn(0.0)
        else:
            e._learn(0.0, gate)


def job(a):
    folder, mode = a
    e = load_run(folder)
    e.rng = e.env.rng = np.random.default_rng(12345)
    if MODES[mode]:
        rest(e, MODES[mode])
    cond, seed = folder.name.rsplit("_s", 1)
    return cond, int(seed), mode, float(e.evaluate(40).mean())


if __name__ == "__main__":
    runs = sorted((ROOT / "results" / "runs").glob("seg_stim_s[0-9]*"))
    with Pool(7) as p:
        rows = p.map(job, [(d, m) for d in runs for m in MODES], chunksize=1)
    with open(ROOT / "results" / "rest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "mode", "mean"])
        w.writerows(rows)
    for m in MODES:
        v = [r[3] for r in rows if r[2] == m]
        print(f"{m:36s} {np.mean(v):6.1f} +- {np.std(v, ddof=1):5.1f}  {np.round(v).astype(int)}")
