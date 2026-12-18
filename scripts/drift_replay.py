"""Why does the cart drift? Hold a trained culture at fixed cart-pole states and read its force.

    python scripts/drift_replay.py          # needs results/runs; writes results/drift_replay.csv

Balancing without drift needs a force that RISES with all four state variables: pushing further in
the direction the cart moves tips the pole back. A typical stabilising controller is
force = 1.5 x + 2.5 v + 30 angle + 5 angular velocity (tests/test_organoid.py).
Slopes are per full range of each input (2.4 m, 1.5 m/s, 0.12 rad, 1 rad/s), in newtons.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid.mea import STATE_SCALE          # noqa: E402
from organoid.runs import load_run            # noqa: E402

VARS = ["cart position", "cart velocity", "pole angle", "pole angular velocity"]
LEVELS, REPS = np.array([-0.6, -0.3, 0.0, 0.3, 0.6]), 12
IDEAL = np.array([1.5, 2.5, 30.0, 5.0]) * STATE_SCALE


def response(e):
    """Mean force at each level of each variable, the others zero."""
    out = np.zeros((4, len(LEVELS)))
    for k in range(4):
        for j, v in enumerate(LEVELS):
            s = np.zeros(4)
            s[k] = v * STATE_SCALE[k]
            rates = e.stim.stim(s)
            for _ in range(REPS):
                e.tissue.reset_state(e.rng)
                e.tissue.run(rates, e.stim.Win, 100, False)
                for _ in range(10):
                    e.tissue.run(rates, e.stim.Win, 20, False)
                    out[k, j] += e.readout.force(e.tissue.r_out) / (10 * REPS)
    return out


if __name__ == "__main__":
    rows = []
    for cond in ("feedback", "seg_stim"):
        for seed in range(10, 22):
            for at in (0, None):
                e = load_run(ROOT / "results" / "runs" / f"{cond}_s{seed}", at)
                slope = np.polyfit(LEVELS, response(e).T, 1)[0]
                rows += [[cond, seed, "untrained" if at == 0 else "trained", v, round(float(x), 3)]
                         for v, x in zip(VARS, slope)]
    with open(ROOT / "results" / "drift_replay.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "stage", "input", "slope_N_per_range"])
        w.writerows(rows)
    print("needed:", dict(zip(VARS, IDEAL.round(1))))
    for cond in ("feedback", "seg_stim"):
        for stage in ("untrained", "trained"):
            for v in VARS:
                x = np.array([r[4] for r in rows if r[0] == cond and r[2] == stage and r[3] == v])
                print(f"{cond:9} {stage:9} {v:22} {x.mean():+6.2f} +- {x.std(ddof=1):.2f}   right sign {(x > 0).sum()}/12")
