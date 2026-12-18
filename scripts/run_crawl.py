"""The "crawl" changes: small steps towards a more realistic tissue, less cart drift and longer memory.

    python scripts/run_crawl.py --workers 7        # tune, choose, confirm; finished runs are skipped

1. tune     seeds 100-102: each change on its own, on the task it is meant to help
2. choose   by a rule fixed before any of these runs: the change with the best mean final score, among
            those that keep the mean firing rate below 25 Hz -> results/crawl_choice.json
3. confirm  seeds 22-33, never used for the choice: unchanged tissue, the chosen changes alone and
            together, and shuffled-feedback controls. The choice is confirmed even if it did not beat
            the unchanged tissue in tuning; crawl_choice.json records whether it did.

All runs use broadcast feedback in the undivided tissue and 150,000 control steps.
Runs are saved as results/crawl/<stage>/<task>/<condition>_s<seed>.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np                                             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from organoid import Config                                    # noqa: E402
from organoid.cartpole import X_LIM                            # noqa: E402
from organoid.runs import checkpoints, load_run, train_run     # noqa: E402
from organoid.tasks import SETTINGS                            # noqa: E402

OUT = ROOT / "results" / "crawl"
STEPS, N_CKPT, MAX_RATE = 150_000, 6, 25.0
N_EVAL = {"cartpole": 40, "pulse_order_long": 250}
# Cart drift: learning slows less near good performance, and being near the centre is rewarded a little.
DRIFT = {
    "gate_1": dict(gate=1.0),
    "gate_0.5": dict(gate=0.5),
    "centre_0.005": dict(center_reward=0.005),
    "centre_0.02": dict(center_reward=0.02),
    "gate_1_centre_0.005": dict(gate=1.0, center_reward=0.005),
    "gate_1_centre_0.02": dict(gate=1.0, center_reward=0.02),
}
# Memory: slow synapses (between neurons only, or also where electrodes drive them) and varied neurons.
VARIED = dict(hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.5)
MEMORY = {
    "slow_30": dict(nmda_frac=0.3),
    "slow_30_el": dict(nmda_frac=0.3, nmda_stim=True),
    "slow_50_el": dict(nmda_frac=0.5, nmda_stim=True),
    "varied": VARIED,
    "slow_30_el_varied": dict(VARIED, nmda_frac=0.3, nmda_stim=True),
}
YOKED = dict(modulator="yoked")


def job(a):
    stage, task, name, change, seed = a
    out = OUT / stage / task / f"{name}_s{seed}"
    if (out / "DONE").exists():
        return
    if out.exists():
        shutil.rmtree(out)
    train_run(Config(task=task, seed=seed).but(**{**SETTINGS[task], **change}), out, STEPS, N_CKPT, N_EVAL[task])
    for p in checkpoints(out)[1:-1]:
        p.unlink()
    (out / "extra.json").write_text(json.dumps(extra(out, task), indent=1))
    (out / "DONE").touch()


def extra(out, task):
    """What the score hides: how episodes end and the push per input (cart-pole), or accuracy per silence."""
    e = load_run(out)
    if task == "cartpole":
        from drift_replay import LEVELS, VARS, response
        ends = []
        for _ in range(60):
            e.episode(learn=False)
            ends.append("full" if e.env.t >= e.env.max_steps else "rail" if abs(e.env.s[0]) > X_LIM else "pole")
        slope = np.polyfit(LEVELS, response(e).T, 1)[0]
        return dict({k: ends.count(k) / len(ends) for k in ("full", "rail", "pole")},
                    slope=dict(zip(VARS, slope.round(3).tolist())))
    acc = {}
    for d in np.unique(e.env.delay):
        ok = []
        for i in [i for i in e.env.test_idx if e.env.delay[i] == d]:
            e.env.force_test = int(i)
            ok += [e.episode(learn=False) for _ in range(3)]
        acc[str(int(20 * d))] = float(np.mean(ok))
    return dict(accuracy_by_silence_ms=acc)


def final(stage, task, name, seeds):
    rows = []
    for s in seeds:
        with open(OUT / stage / task / f"{name}_s{s}" / "evals.csv") as f:
            r = list(csv.DictReader(f))[-1]
        rows.append((float(r["mean"]), float(r["exc_rate_hz"])))
    return np.array(rows)


def choose():
    pick = {}
    for key, task, options in (("drift", "cartpole", DRIFT), ("memory", "pulse_order_long", MEMORY)):
        res = {n: final("tune", task, n, TUNE).mean(0).tolist() for n in ["unchanged", *options]}
        ok = [n for n in options if res[n][1] < MAX_RATE] or list(options)
        best = max(ok, key=lambda n: res[n][0])
        pick[key] = dict(name=best, change=options[best], beat_unchanged_in_tuning=res[best][0] > res["unchanged"][0],
                         mean_score_and_rate=res)
    (ROOT / "results" / "crawl_choice.json").write_text(json.dumps(pick, indent=1))
    print("chosen:", {k: (v["name"], v["beat_unchanged_in_tuning"]) for k, v in pick.items()}, flush=True)
    return pick["drift"]["change"], pick["memory"]["change"]


TUNE, CONFIRM = range(100, 103), range(22, 34)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        def run(jobs):
            for _ in p.imap_unordered(job, jobs, chunksize=1):
                pass
        run([("tune", t, n, c, s) for t, o in (("cartpole", DRIFT), ("pulse_order_long", MEMORY))
             for n, c in {"unchanged": {}, **o}.items() for s in TUNE])
        drift, memory = choose()
        both = {**drift, **memory}
        conditions = [("cartpole", "unchanged", {}), ("cartpole", "drift", drift),
                      ("pulse_order_long", "unchanged", {}), ("pulse_order_long", "memory", memory),
                      ("cartpole", "both", both), ("cartpole", "memory", memory),
                      ("cartpole", "both_yoked", dict(both, **YOKED)),
                      ("pulse_order_long", "memory_yoked", dict(memory, **YOKED))]
        run([("confirm", t, n, c, s) for t, n, c in conditions for s in CONFIRM])
