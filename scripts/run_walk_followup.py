"""Follow-up to the walk runs: why v2 breaks the stimulated tissue, and a combined v3.

    python scripts/run_walk_followup.py --workers 7     # finished runs are skipped

1. diagnose  Cart-pole, divided tissue, feedback by stimulation, seeds 34-45 (the walk confirmation
             seeds, so the existing v2 runs there are the comparison). v1, and v1 plus each v2 change
             alone:
                 v1_gate     gate=1 (learning slows less as performance improves)
                 v1_centre   centre reward 0.005
                 v1_varied   varied neurons (hetero_sd=0.4, half the excitatory cells adapting slowly)

2. tune      The combined v3 = v2 + inhibitory plasticity (eta_inh=3e-4) + dead zone 0.06. The dead
             zone only acts with feedback by stimulation. Inhibitory plasticity held neurons below its
             15 Hz target in the walk runs (7-14 Hz) and hurt pulse order, so its target rate is tuned
             on seeds 100-102: 15, 20 or 25 Hz, on pulse order (undivided) and robot steering (divided,
             broadcast). Rule fixed before any run: rank the three by mean score on each task; the
             lowest total rank wins, among those with mean rate below 25 Hz; ties go to the lower target.
             -> results/walk_followup_choice.json

3. confirm   Seeds 34-45: the combined v3 on the four walk groups (v1/v2/single-change v3 runs there
             already exist), plus shuffled-feedback controls on both cart-pole tissues. Where the combined v3
             is exactly the walk run v3_inh (see same_as_inh), that run is reused instead of repeated.

Runs are saved beside the walk runs: results/walk/<stage>/<task>_<tissue>/<condition>_s<seed>.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np                                             # noqa: E402
from run_walk import V1, V2, YOKED, CONFIRM, TUNE, MAX_RATE, job, measure  # noqa: E402
from organoid import Config                                    # noqa: E402

V2_PARTS = {"v1_gate": dict(gate=1.0), "v1_centre": dict(center_reward=0.005),
            "v1_varied": dict(hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.5)}
COMBINED = {**V2, "eta_inh": 3e-4, "fb_deadzone": 0.06}
TARGETS = {"comb_t15": 15.0, "comb_t20": 20.0, "comb_t25": 25.0}
TUNE_ON = [("pulse_order_padded", "mixed"), ("robot", "segglobal")]
GROUPS = [("cartpole", "mixed"), ("pulse_order_padded", "mixed"), ("cartpole", "segstim"),
          ("robot", "segglobal")]


def diagnose_jobs():
    cond = {"v1": V1, **V2_PARTS}
    return [("confirm", "cartpole", "segstim", n, ch, s) for n, ch in cond.items() for s in CONFIRM]


def tune_jobs():
    return [("tune", t, ts, n, {**COMBINED, "inh_target": hz}, s)
            for t, ts in TUNE_ON for n, hz in TARGETS.items() for s in TUNE]


def choose():
    res = {f"{t}_{ts}": {n: measure("tune", t, ts, n, TUNE) for n in TARGETS} for t, ts in TUNE_ON}
    names = list(TARGETS)
    rank = {n: 0 for n in names}
    for r in res.values():
        order = sorted(names, key=lambda n: (-r[n][0], TARGETS[n]))
        for i, n in enumerate(order):
            rank[n] += i
    rates = {n: float(np.mean([r[n][1] for r in res.values()])) for n in names}
    ok = [n for n in names if rates[n] < MAX_RATE] or names
    best = min(ok, key=lambda n: (rank[n], TARGETS[n]))
    out = dict(name=best, inh_target=TARGETS[best], total_rank=rank, mean_rate=rates,
               mean_score_and_rate=res, combined={**COMBINED, "inh_target": TARGETS[best]})
    (ROOT / "results" / "walk_followup_choice.json").write_text(json.dumps(out, indent=1))
    print("chosen:", best, rank, flush=True)
    return out["combined"]


def same_as_inh(tissue, combined):
    """Without stimulated feedback the dead zone does nothing, and a target of r_target is the default, so the
    combined v3 is then exactly the walk run v3_inh (checked: identical scores on 13 seeds). Those runs are reused."""
    return tissue != "segstim" and combined["inh_target"] in (0.0, Config().r_target)


def confirm_jobs(combined):
    cond = [(t, ts, "v3_combined", combined) for t, ts in GROUPS if not same_as_inh(ts, combined)]
    cond += [("cartpole", ts, "v3_combined_yoked", {**combined, **YOKED}) for ts in ("mixed", "segstim")]
    return [("confirm", *c, s) for c in cond for s in CONFIRM]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        def run(jobs):
            for _ in p.imap_unordered(job, jobs, chunksize=1):
                pass
        run(diagnose_jobs() + tune_jobs())
        run(confirm_jobs(choose()))
