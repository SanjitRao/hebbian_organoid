"""Follow-up, chosen AFTER seeing the main robot results: the robot with stronger homeostasis.

    python scripts/run_robot_followup.py --workers 7     # finished runs are skipped

In the main runs (eta_homeo 1e-4) broadcast feedback in the divided tissue led to runaway firing.
Here eta_homeo is 1e-3, the value tracking and Pong already use, on twelve fresh seeds (22-33).
Everything else is as in run_tasks.py. Report these separately from the main results.
Runs are saved as results/tasks_followup/robot/<condition>_s<seed>.
"""
import argparse
import shutil
from multiprocessing import Pool

from run_tasks import N_CKPT, N_EVAL, ROOT, STEPS, config
from organoid.runs import checkpoints, train_run

CONDITIONS = ["seg_global", "seg_stim", "feedback"]
SEEDS = range(22, 34)


def followup_config(cond, seed):
    return config("robot", cond, seed).but(eta_homeo=1e-3)


def job(a):
    cond, seed = a
    out = ROOT / "results" / "tasks_followup" / "robot" / f"{cond}_s{seed}"
    if (out / "DONE").exists():
        return
    if out.exists():
        shutil.rmtree(out)
    train_run(followup_config(cond, seed), out, STEPS, N_CKPT, N_EVAL["robot"])
    for p in checkpoints(out)[1:-1]:
        p.unlink()
    (out / "DONE").touch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        for _ in p.imap_unordered(job, [(c, s) for c in CONDITIONS for s in SEEDS], chunksize=1):
            pass
