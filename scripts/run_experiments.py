"""Run every condition reported in the paper. Finished runs are skipped.

    python scripts/run_experiments.py --workers 6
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
from organoid import Config               # noqa: E402
from organoid.runs import train_run       # noqa: E402

SEG = dict(layout="segregated", eta=0.6)         # separate sensory, feedback, motor neurons
CONDITIONS = {
    # every electrode reaches every neuron; training signal broadcast to all synapses
    "feedback": {},                              # the full model
    "yoked": dict(modulator="yoked"),            # same signals, shuffled in time
    "one_horizon": dict(gamma2=0.0),             # without the long-horizon critic
    "coverage_25": dict(coverage=0.25),          # electrodes reach a random quarter
    "constant": dict(modulator="constant"),      # Hebbian learning without feedback
    "reward_only": dict(modulator="reward"),     # failure signal only, no critic
    "rule_cov": dict(rule="cov", eta=0.06, eta_homeo=1e-3),     # tuned separately
    "rule_stdp": dict(rule="stdp", eta=0.02, eta_homeo=1e-3),   # tuned separately
    # 25% sensory neurons, another 25% feedback neurons, separate motor neurons
    "seg_global": dict(SEG),                                        # broadcast signal
    "seg_stim": dict(SEG, feedback="dendrite"),                     # signal only as stimulation
    "seg_stim_yoked": dict(SEG, feedback="dendrite", modulator="yoked"),
    "seg_stim_soma": dict(SEG, feedback="soma", eta=0.2, soma_mod=0.01),  # no dendrites
}
SEEDS = range(10, 22)                            # tuning used seeds 100-103 only
STEPS, N_CKPT, N_EVAL = 150_000, 6, 40


def job(a):
    cond, seed = a
    out = ROOT / "results" / "runs" / f"{cond}_s{seed}"
    if (out / "DONE").exists():
        return
    if out.exists():                             # left over from an interrupted run
        shutil.rmtree(out)
    train_run(Config(seed=seed).but(**CONDITIONS[cond]), out, STEPS, N_CKPT, N_EVAL)
    (out / "DONE").touch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    n = ap.parse_args().workers
    with Pool(n) as p:
        for _ in p.imap_unordered(job, [(c, s) for c in CONDITIONS for s in SEEDS], chunksize=1):
            pass
