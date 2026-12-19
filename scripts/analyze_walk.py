"""Statistics, table and figure for the walk changes (v3) against the crawl model (v2), from results/walk/confirm.

    python scripts/analyze_walk.py

Confirmation seeds 34-45 only. Exact paired sign-flip tests over seeds on the final score:
    v3 change vs v2     Holm-adjusted within each task and tissue (the main question)
    v2 vs v1            Holm-adjusted over the two tasks where both ran
    v3 change vs shuffled feedback, on its target task: Holm-adjusted over the five changes
Secondary measures (cart-velocity slope, rail endings, accuracy per silence, score after rest, firing rate)
are reported with unadjusted p values.
Writes results/walk_summary.json, docs/walk_table.md and paper/figures/walk.{png,pdf}.
"""
import csv
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from analyze import BLUE, GREY, GRID, INK, ORANGE, ROOT, holm, save, sign_flip_p

RUNS = ROOT / "results" / "walk" / "confirm"
SEEDS = range(34, 46)
ITEMS = ["elig", "stf", "inh", "deadzone", "localgate"]
ITEM_NAME = {"elig": "slow eligibility trace", "stf": "short-term facilitation", "inh": "inhibitory plasticity",
             "deadzone": "feedback dead zone", "localgate": "per-neuron gate"}
GROUP = {"cartpole_mixed": "Cart-pole, undivided tissue (steps balanced)",
         "pulse_order_padded_mixed": "Pulse order, 0-200 ms silences (share correct)",
         "cartpole_segstim": "Cart-pole, feedback by stimulation (steps balanced)",
         "robot_segglobal": "Robot, divided tissue, broadcast feedback (lights reached)"}


def label(cond):
    if cond in ("v1", "v2"):
        return cond
    item = cond.split("_")[1]
    return f"v3 {ITEM_NAME[item]}" + (", shuffled" if cond.endswith("yoked") else "")


def load(group, cond):
    out = {}
    for s in SEEDS:
        d = RUNS / group / f"{cond}_s{s}"
        if (d / "DONE").exists():
            with open(d / "evals.csv") as f:
                r = list(csv.DictReader(f))
            out[s] = dict(score=float(r[-1]["mean"]), rate=float(r[-1]["exc_rate_hz"]),
                          peak_rate=max(float(x["exc_rate_hz"]) for x in r),
                          **json.loads((d / "extra.json").read_text()))
    return out


def conditions(group):
    names = sorted({p.name.rsplit("_s", 1)[0] for p in (RUNS / group).glob("*_s*")})
    # the follow-up runs (analyze_walk_followup.py) share these folders; keep only this analysis's conditions
    names = [c for c in names if c in ("v1", "v2") or (c.startswith("v3_") and c.split("_")[1] in ITEMS)]
    order = lambda c: (c != "v1", c != "v2", c.endswith("yoked"), ITEMS.index(c.split("_")[1]) if c[:2] == "v3" else 0)
    return sorted(names, key=order)


def paired(a, b, key):
    s = sorted(set(a) & set(b))
    d = np.array([key(a[i]) - key(b[i]) for i in s])
    return dict(n=len(s), diff=float(d.mean()), wins=int((d > 0).sum()), p=sign_flip_p(d)) if len(s) > 1 else None


def main():
    data = {g: {c: load(g, c) for c in conditions(g)} for g in GROUP if (RUNS / g).exists()}
    score = lambda r: r["score"]
    out = dict(groups={}, tests=[], secondary_unadjusted=[])
    for g, conds in data.items():
        out["groups"][g] = {}
        for c, runs in conds.items():
            if not runs:
                continue
            row = dict(n=len(runs), score=float(np.mean([r["score"] for r in runs.values()])),
                       sd=float(np.std([r["score"] for r in runs.values()], ddof=1)) if len(runs) > 1 else 0.0,
                       rate=float(np.mean([r["rate"] for r in runs.values()])),
                       peak_rate=float(np.mean([r["peak_rate"] for r in runs.values()])))
            one = next(iter(runs.values()))
            for k in ("full", "rail", "before_rest", "after_rest"):
                if k in one:
                    row[k] = float(np.mean([r[k] for r in runs.values()]))
            if "slope" in one:
                row["velocity_slope"] = float(np.mean([r["slope"]["cart velocity"] for r in runs.values()]))
            if "accuracy_by_silence_ms" in one:
                row["accuracy_by_silence_ms"] = {m: float(np.mean([r["accuracy_by_silence_ms"][m] for r in runs.values()]))
                                                 for m in one["accuracy_by_silence_ms"]}
            out["groups"][g][c] = row

    def family(name, pairs):
        res = [(g, a, b, paired(data[g][a], data[g][b], score)) for g, a, b in pairs
               if g in data and a in data[g] and b in data[g]]
        res = [r for r in res if r[3]]
        for (g, a, b, r), adj in zip(res, holm([r[3]["p"] for r in res]) if res else []):
            out["tests"].append(dict(r, family=name, group=g, comparison=f"{label(a)} vs {label(b)}", p_holm=float(adj)))

    for g in data:
        family(f"v3 vs v2: {g}", [(g, c, "v2") for c in data[g] if c.startswith("v3") and not c.endswith("yoked")])
    family("v2 vs v1", [(g, "v2", "v1") for g in data if "v1" in data[g]])
    family("v3 vs shuffled", [(g, c[:-6], c) for g in data for c in data[g] if c.endswith("_yoked")])

    def secondary(g, a, b, what, key):
        if g in data and a in data[g] and b in data[g]:
            r = paired(data[g][a], data[g][b], key)
            if r:
                out["secondary_unadjusted"].append(dict(r, group=g, comparison=f"{what}: {label(a)} vs {label(b)}"))

    for g in data:
        for c in [c for c in data[g] if c.startswith("v3") and not c.endswith("yoked")] + ["v2"]:
            base = "v1" if c == "v2" else "v2"
            if g == "cartpole_mixed":
                secondary(g, c, base, "cart-velocity slope", lambda r: r["slope"]["cart velocity"])
                secondary(g, c, base, "share ending at the rail", lambda r: r["rail"])
            if g == "pulse_order_padded_mixed" and data[g].get(c):
                for m in next(iter(data[g][c].values()))["accuracy_by_silence_ms"]:
                    secondary(g, c, base, f"accuracy at {m} ms", lambda r, m=m: r["accuracy_by_silence_ms"][m])
            if g == "cartpole_segstim":
                secondary(g, c, base, "score after 10 min rest", lambda r: r["after_rest"])
            secondary(g, c, base, "firing rate", lambda r: r["rate"])
    (ROOT / "results" / "walk_summary.json").write_text(json.dumps(out, indent=1))
    table(out)
    figure(data)
    for t in out["tests"]:
        print(f"{t['family'][:28]:28s} {t['comparison']:52s} {t['diff']:+8.3f} {t['wins']:2d}/{t['n']} p={t['p']:.3f} holm={t['p_holm']:.3f}")


def table(out):
    choice = json.loads((ROOT / "results" / "walk_choice.json").read_text())
    L = ["# Walk changes (v3) against the crawl model (v2): confirmation on seeds 34-45", "",
         "v1 = original organoid. v2 = crawl model (`gate=1`, `center_reward=0.005` on cart-pole, varied neurons). "
         "Each v3 is v2 plus ONE change, set on seeds 100-102 (`results/walk_choice.json`):", ""]
    for k, v in choice.items():
        L.append(f"- **{ITEM_NAME[k]}**: `{v['change']}` (target {v['target']}, chosen by {v['measure']})")
    ms = lambda m: "during" if int(m) < 0 else f"{m} ms"
    for g, conds in out["groups"].items():
        L += ["", f"## {GROUP[g]}", ""]
        one = next(iter(conds.values()))
        cols = ["Condition", "Score (mean ± SD)", "Rate (Hz)", "Peak rate (Hz)"]
        if "velocity_slope" in one:
            cols += ["Full episodes", "Ended at rail", "Cart-velocity slope (should be +)"]
        if "accuracy_by_silence_ms" in one:
            cols += [ms(m) for m in one["accuracy_by_silence_ms"]]
        if "after_rest" in one:
            cols += ["Before rest", "After 10 min rest"]
        L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for c, r in conds.items():
            v = [label(c), f"{r['score']:.3g} ± {r['sd']:.2g}", f"{r['rate']:.1f}", f"{r['peak_rate']:.1f}"]
            if "velocity_slope" in one:
                v += [f"{r.get('full', float('nan')):.0%}", f"{r.get('rail', float('nan')):.0%}", f"{r.get('velocity_slope', float('nan')):+.2f}"]
            if "accuracy_by_silence_ms" in one:
                v += [f"{r['accuracy_by_silence_ms'][m]:.2f}" for m in one["accuracy_by_silence_ms"]]
            if "after_rest" in one:
                v += [f"{r['before_rest']:.0f}", f"{r['after_rest']:.0f}"] if "after_rest" in r else ["–", "–"]
            L.append("| " + " | ".join(v) + " |")
    L += ["", "## Tests on the final score (exact paired sign flip, Holm within family)", "",
          "| Family | Comparison | Mean difference | Seeds better | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for t in out["tests"]:
        L.append(f"| {t['family']} | {t['comparison']} | {t['diff']:+.3g} | {t['wins']}/{t['n']} | {t['p']:.3f} | {t['p_holm']:.3f} |")
    L += ["", "## Secondary measures (unadjusted)", "", "| Task | Comparison | Mean difference | Seeds higher | p |",
          "|---|---|---|---|---|"]
    for t in out["secondary_unadjusted"]:
        L.append(f"| {t['group']} | {t['comparison']} | {t['diff']:+.3g} | {t['wins']}/{t['n']} | {t['p']:.3f} |")
    (ROOT / "docs" / "walk_table.md").write_text("\n".join(L) + "\n")


def colour(c):
    return GREY if c == "v1" else BLUE if c == "v2" else "#c8c8c8" if c.endswith("yoked") else ORANGE


def short(c):
    if c in ("v1", "v2"):
        return c
    return {"elig": "slow\ntrace", "stf": "facili-\ntation", "inh": "inhib.\nplast.", "deadzone": "dead\nzone",
            "localgate": "local\ngate"}[c.split("_")[1]] + ("\nshuffled" if c.endswith("yoked") else "")


def dots(ax, data, g, key, title):
    rng = np.random.default_rng(0)
    conds = [c for c in data[g] if data[g][c]]
    for i, c in enumerate(conds):
        v = np.array([key(r) for r in data[g][c].values()])
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=colour(c), alpha=0.7, lw=0)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=2)
    ax.set_xticks(range(len(conds)), [short(c) for c in conds], fontsize=6.5)
    ax.set_title(title, fontsize=8.5, color=INK)


def figure(data):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    ax = axes.ravel()
    if "cartpole_mixed" in data:
        dots(ax[0], data, "cartpole_mixed", lambda r: r["score"], "Cart-pole: steps balanced")
        dots(ax[1], data, "cartpole_mixed", lambda r: r["slope"]["cart velocity"], "Cart-pole: push per unit cart velocity")
        ax[1].axhline(0, color=GREY, lw=0.8, ls="--")
    g = "pulse_order_padded_mixed"
    if g in data:
        dots(ax[2], data, g, lambda r: r["score"], "Pulse order: share correct")
        for c, runs in data[g].items():
            if not runs or c.endswith("yoked"):
                continue
            ms = list(next(iter(runs.values()))["accuracy_by_silence_ms"])
            acc = np.array([[r["accuracy_by_silence_ms"][m] for m in ms] for r in runs.values()])
            ax[3].plot(range(len(ms)), acc.mean(0), marker="o", ms=3.5, lw=1.6, color=colour(c),
                       label=label(c), ls="-" if c in ("v1", "v2") else ["-", "--", ":"][ITEMS.index(c.split("_")[1]) % 3])
        ax[3].set_xticks(range(len(ms)), ["during" if int(m) < 0 else m for m in ms])
        ax[3].axhline(0.5, color=GREY, lw=0.8, ls="--")
        ax[3].set_xlabel("silence between the pulses (ms)", fontsize=8)
        ax[3].set_title("Pulse order: share correct by silence", fontsize=8.5, color=INK)
        ax[3].legend(fontsize=6.5, frameon=False)
    g = "cartpole_segstim"
    if g in data:
        conds = [c for c in data[g] if data[g][c] and not c.endswith("yoked")]
        for i, c in enumerate(conds):
            r = list(data[g][c].values())
            b, a = np.mean([x["before_rest"] for x in r]), np.mean([x["after_rest"] for x in r])
            ax[4].bar(i - 0.18, b, 0.34, color=colour(c))
            ax[4].bar(i + 0.18, a, 0.34, color=colour(c), alpha=0.45)
        ax[4].set_xticks(range(len(conds)), [short(c) for c in conds], fontsize=6.5)
        ax[4].set_title("Stimulation: steps balanced before (solid) and\nafter (pale) 10 min rest", fontsize=8.5, color=INK)
    if "robot_segglobal" in data:
        dots(ax[5], data, "robot_segglobal", lambda r: r["score"], "Robot, divided tissue, broadcast: lights")
        for i, c in enumerate([c for c in data["robot_segglobal"] if data["robot_segglobal"][c]]):
            pk = np.mean([r["peak_rate"] for r in data["robot_segglobal"][c].values()])
            ax[5].text(i, ax[5].get_ylim()[1], f"peak\n{pk:.0f} Hz", ha="center", va="top", fontsize=6.5, color=GREY)
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "walk")


if __name__ == "__main__":
    if len(sys.argv) > 1:                     # analyse another folder, e.g. a partial or test run
        RUNS = ROOT / sys.argv[1]
    main()
