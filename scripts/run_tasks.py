"""Every condition on every task beyond cart-pole: the same design as run_experiments.py.

    python scripts/run_tasks.py --workers 7          # finished runs are skipped

Twelve seeds (10-21), 150,000 control steps, scores at seven checkpoints with learning off.
Runs are saved as results/tasks/<task>/<condition>_s<seed>.
"""
import argparse
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid import Config                    # noqa: E402
from organoid.runs import checkpoints, train_run            # noqa: E402
from organoid.tasks import SETTINGS            # noqa: E402

TASK_NAMES = ["tracking", "pong", "robot", "pulse_order"]
SEG = dict(layout="segregated", eta=0.6)
CONDITIONS = {                                 # the same changes as for cart-pole
    "feedback": {},
    "seg_stim": dict(SEG, feedback="dendrite"),
    "yoked": dict(modulator="yoked"),
    "seg_stim_yoked": dict(SEG, feedback="dendrite", modulator="yoked"),
    "seg_global": dict(SEG),
    "reward_only": dict(modulator="reward"),
    "constant": dict(modulator="constant"),
    "rule_cov": dict(rule="cov", eta=0.06, eta_homeo=1e-3),
    "rule_stdp": dict(rule="stdp", eta=0.02, eta_homeo=1e-3),
}
SEEDS = range(10, 22)                          # tuning used seeds 100-102 only
STEPS, N_CKPT = 150_000, 6
N_EVAL = {"tracking": 40, "pong": 40, "robot": 40, "pulse_order": 250}


def config(task, cond, seed):
    return Config(task=task, seed=seed).but(**{**SETTINGS[task], **CONDITIONS[cond]})


def job(a):
    task, cond, seed = a
    out = ROOT / "results" / "tasks" / task / f"{cond}_s{seed}"
    if (out / "DONE").exists():
        return
    if out.exists():
        shutil.rmtree(out)
    train_run(config(task, cond, seed), out, STEPS, N_CKPT, N_EVAL[task])
    for p in checkpoints(out)[1:-1]:           # keep the first and last: about 1 MB each
        p.unlink()
    (out / "DONE").touch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    # the main comparisons first, over all tasks, then the remaining controls
    jobs = [(t, c, s) for c in CONDITIONS for t in TASK_NAMES for s in SEEDS]
    with Pool(a.workers) as p:
        for _ in p.imap_unordered(job, jobs, chunksize=1):
            pass
