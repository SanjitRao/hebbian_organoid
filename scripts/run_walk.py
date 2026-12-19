"""The "walk" changes (v3), each tested on its own against the crawl model (v2).

    python scripts/run_walk.py --workers 7        # tune, choose, confirm; finished runs are skipped

Versions:
    v1   the original organoid (every option off)
    v2   the crawl model: gate=1, centre reward 0.005 (cart-pole only), varied neurons
    v3   v2 plus ONE walk change:
         elig       a second, slower eligibility trace            target: cart drift
         stf        short-term facilitation                       target: memory (pulse order)
         inh        plasticity of inhibitory synapses             target: runaway firing (robot, broadcast, divided tissue)
         deadzone   small dendritic readings ignored              target: forgetting at rest (stimulation)
         localgate  each neuron gates its own learning            target: no global signal (stimulation)

1. tune     seeds 100-102: v2 and two settings of each change, on the task it targets
2. choose   by a rule fixed before any run: the setting with the best mean target measure, among those
            keeping the mean rate below 25 Hz -> results/walk_choice.json. The target measure is the
            final score, except for deadzone: the score after ten minutes of rest.
3. confirm  seeds 34-45, never used before: v1, v2 and each v3 change separately on the tasks it applies
            to, and a shuffled-feedback control for each change on its target task.

Pulse order uses pulse_order_padded (silences 0, 100, 200 ms, with a silent first sample).
Runs are saved as results/walk/<stage>/<task>_<tissue>/<condition>_s<seed>; 150,000 steps each.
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
from organoid.runs import checkpoints, train_run               # noqa: E402
from organoid.tasks import SETTINGS                            # noqa: E402
from run_crawl import extra as crawl_extra                     # noqa: E402

OUT = ROOT / "results" / "walk"
STEPS, N_CKPT, MAX_RATE, REST_MIN = 150_000, 6, 25.0, 10
N_EVAL = {"cartpole": 40, "pulse_order_padded": 250, "robot": 40}

V1 = {}
V2 = dict(gate=1.0, center_reward=0.005, hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.5)
TISSUE = {"mixed": {}, "segstim": dict(layout="segregated", eta=0.6, feedback="dendrite"),
          "segglobal": dict(layout="segregated", eta=0.6)}
YOKED = dict(modulator="yoked")
# Each change: its target (task, tissue) and the two settings tried in tuning.
WALK = {
    "elig": (("cartpole", "mixed"), {"elig_500": dict(elig_slow_mix=0.5, tau_elig_slow=500.0),
                                     "elig_1000": dict(elig_slow_mix=0.5, tau_elig_slow=1000.0)}),
    "stf": (("pulse_order_padded", "mixed"), {"stf_0.05": dict(stf_u=0.05), "stf_0.1": dict(stf_u=0.1)}),
    "inh": (("robot", "segglobal"), {"inh_3e-4": dict(eta_inh=3e-4), "inh_1.5e-3": dict(eta_inh=1.5e-3)}),
    "deadzone": (("cartpole", "segstim"), {"dz_0.03": dict(fb_deadzone=0.03), "dz_0.06": dict(fb_deadzone=0.06)}),
    "localgate": (("cartpole", "segstim"), {"lg_1": dict(local_gate=1.0), "lg_2": dict(local_gate=2.0)}),
}
# Where each change is confirmed, besides its target.
ALSO = {"elig": [("pulse_order_padded", "mixed")], "stf": [("cartpole", "mixed")],
        "inh": [("cartpole", "mixed"), ("pulse_order_padded", "mixed")], "deadzone": [], "localgate": []}
TUNE, CONFIRM = range(100, 103), range(34, 46)


def folder(stage, task, tissue, name, seed):
    return OUT / stage / f"{task}_{tissue}" / f"{name}_s{seed}"


def job(a):
    stage, task, tissue, name, change, seed = a
    out = folder(stage, task, tissue, name, seed)
    if (out / "DONE").exists():
        return
    if out.exists():
        shutil.rmtree(out)
    cfg = Config(task=task, seed=seed).but(**{**SETTINGS[task], **TISSUE[tissue], **change})
    exp = train_run(cfg, out, STEPS, N_CKPT, N_EVAL[task])
    for p in checkpoints(out)[1:-1]:
        p.unlink()
    ex = {}
    if task == "cartpole" and tissue == "mixed":
        ex = crawl_extra(out, "cartpole")
    elif task == "pulse_order_padded":
        ex = crawl_extra(out, task)
    if tissue == "segstim" and "yoked" not in name:
        before = float(exp.evaluate(N_EVAL[task]).mean())
        exp.rest(REST_MIN)
        ex.update(before_rest=before, after_rest=float(exp.evaluate(N_EVAL[task]).mean()),
                  rate_after_rest=float(exp.tissue.r_slow[: cfg.n_exc].mean()))
    (out / "extra.json").write_text(json.dumps(ex, indent=1))
    (out / "DONE").touch()


def measure(stage, task, tissue, name, seeds, after_rest=False):
    rows = []
    for s in seeds:
        d = folder(stage, task, tissue, name, s)
        with open(d / "evals.csv") as f:
            r = list(csv.DictReader(f))[-1]
        score = json.loads((d / "extra.json").read_text())["after_rest"] if after_rest else float(r["mean"])
        rows.append((score, float(r["exc_rate_hz"])))
    return np.array(rows).mean(0).tolist()


def choose():
    pick = {}
    for item, ((task, tissue), options) in WALK.items():
        rest = item == "deadzone"
        res = {n: measure("tune", task, tissue, n, TUNE, rest) for n in ["v2", *options]}
        ok = [n for n in options if res[n][1] < MAX_RATE] or list(options)
        best = max(ok, key=lambda n: res[n][0])
        pick[item] = dict(name=best, change=options[best], target=f"{task}_{tissue}",
                          measure="score after rest" if rest else "final score",
                          beat_v2_in_tuning=res[best][0] > res["v2"][0], mean_measure_and_rate=res)
    (ROOT / "results" / "walk_choice.json").write_text(json.dumps(pick, indent=1))
    print("chosen:", {k: (v["name"], v["beat_v2_in_tuning"]) for k, v in pick.items()}, flush=True)
    return {k: v["change"] for k, v in pick.items()}


def tune_jobs():
    jobs = []
    for item, ((task, tissue), options) in WALK.items():
        for n, ch in {"v2": {}, **options}.items():
            jobs += [("tune", task, tissue, n, {**V2, **ch}, s) for s in TUNE]
    return list(dict.fromkeys((j[:4] + (json.dumps(j[4], sort_keys=True), j[5]) for j in jobs)))


def confirm_jobs(chosen):
    cond = []
    for t in [("cartpole", "mixed"), ("pulse_order_padded", "mixed")]:
        cond += [(*t, "v1", V1), (*t, "v2", V2)]
    cond += [("cartpole", "segstim", "v2", V2), ("robot", "segglobal", "v2", V2)]
    for item, ((task, tissue), _) in WALK.items():
        for t in [(task, tissue), *ALSO[item]]:
            cond.append((*t, f"v3_{item}", {**V2, **chosen[item]}))
    yoked = [(task, tissue, f"v3_{item}_yoked", {**V2, **chosen[item], **YOKED})
             for item, ((task, tissue), _) in WALK.items()]
    return [("confirm", *c, s) for c in cond + yoked for s in CONFIRM]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        def run(jobs):
            for _ in p.imap_unordered(job, jobs, chunksize=1):
                pass
        run([j[:4] + (json.loads(j[4]), j[5]) for j in tune_jobs()])
        run(confirm_jobs(choose()))
