"""Statistics, table and figure for the walk follow-up (scripts/run_walk_followup.py), seeds 34-45.

    python scripts/analyze_walk_followup.py

Exact paired sign-flip tests over seeds on the final score:
    diagnose   cart-pole, feedback by stimulation: v2 and each v2 change alone against v1 (Holm over the four)
    combined   combined v3 against v2 in each of the four walk groups (Holm over the four)
    shuffled   combined v3 against its shuffled-feedback control, both cart-pole tissues (Holm over the two)
Firing rate, score after rest, and the combined v3 against the best single walk change are reported with
unadjusted p values. Writes results/walk_followup_summary.json, docs/walk_followup_table.md and
paper/figures/walk_followup.{png,pdf}.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from analyze import BLUE, GREY, GRID, INK, ORANGE, ROOT, holm, save
from analyze_walk import GROUP, label, load, paired
from run_walk_followup import same_as_inh

DIAG = ["v1", "v1_gate", "v1_centre", "v1_varied", "v2"]
LABEL = {"v1": "v1", "v1_gate": "v1 + slower gate", "v1_centre": "v1 + centre reward",
         "v1_varied": "v1 + varied neurons", "v2": "v2", "v3_combined": "v3 combined",
         "v3_combined_yoked": "v3 combined, shuffled"}
SINGLE = {"cartpole_mixed": ["v3_elig", "v3_stf", "v3_inh"], "pulse_order_padded_mixed": ["v3_elig", "v3_stf", "v3_inh"],
          "cartpole_segstim": ["v3_deadzone", "v3_localgate"], "robot_segglobal": ["v3_inh"]}
score, rate = (lambda r: r["score"]), (lambda r: r["rate"])


def summary(runs):
    v = lambda k: [r[k] for r in runs.values() if k in r]
    row = dict(n=len(runs), score=float(np.mean(v("score"))), sd=float(np.std(v("score"), ddof=1)),
               rate=float(np.mean(v("rate"))), peak_rate=float(np.mean(v("peak_rate"))))
    for k in ("before_rest", "after_rest"):
        if v(k):
            row[k] = float(np.mean(v(k)))
    return row


def family(name, pairs):
    tests = [dict(family=name, comparison=f"{LABEL.get(a, a)} vs {LABEL.get(b, b)}", group=g,
                  **paired(da, db, score)) for g, a, b, da, db in pairs]
    for t, p in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = p
    return tests


def main():
    seg = {c: load("cartpole_segstim", c) for c in DIAG}
    choice = json.loads((ROOT / "results" / "walk_followup_choice.json").read_text())
    comb = {g: {c: load(g, c) for c in ["v2", "v3_combined", "v3_combined_yoked", *SINGLE[g]]} for g in GROUP}
    reused = [g for g in GROUP if not g.endswith("segstim") and same_as_inh(g.rsplit("_", 1)[1], choice["combined"])]
    for g in reused:        # identical settings and seeds: the walk run v3_inh is the combined v3 here
        comb[g]["v3_combined"] = comb[g]["v3_inh"]
    out = dict(choice=choice, reused_v3_inh=reused, diagnose={c: summary(r) for c, r in seg.items()},
               combined={g: {c: summary(r) for c, r in d.items() if r} for g, d in comb.items()})
    out["tests"] = (
        family("diagnose (cart-pole, stimulation)",
               [("cartpole_segstim", c, "v1", seg[c], seg["v1"]) for c in DIAG[1:]])
        + family("combined v3 vs v2", [(g, "v3_combined", "v2", d["v3_combined"], d["v2"]) for g, d in comb.items()])
        + family("combined v3 vs shuffled", [(g, "v3_combined", "v3_combined_yoked", comb[g]["v3_combined"],
                                              comb[g]["v3_combined_yoked"]) for g in ("cartpole_mixed", "cartpole_segstim")]))
    sec = []
    for c in DIAG[1:]:
        sec.append(dict(group="cartpole_segstim", comparison=f"firing rate: {LABEL[c]} vs v1", **paired(seg[c], seg["v1"], rate)))
        sec.append(dict(group="cartpole_segstim", comparison=f"score after rest: {LABEL[c]} vs v1",
                        **paired(seg[c], seg["v1"], lambda r: r["after_rest"])))
    for g, d in comb.items():
        sec.append(dict(group=g, comparison="firing rate: v3 combined vs v2", **paired(d["v3_combined"], d["v2"], rate)))
        best = max(SINGLE[g], key=lambda c: np.mean([r["score"] for r in d[c].values()]))
        sec.append(dict(group=g, comparison=f"score: v3 combined vs best single change ({label(best)})",
                        **paired(d["v3_combined"], d[best], score)))
    sec.append(dict(group="cartpole_segstim", comparison="score after rest: v3 combined vs v3_deadzone",
                    **paired(comb["cartpole_segstim"]["v3_combined"], comb["cartpole_segstim"]["v3_deadzone"],
                             lambda r: r["after_rest"])))
    out["secondary_unadjusted"] = sec
    (ROOT / "results" / "walk_followup_summary.json").write_text(json.dumps(out, indent=1))
    table(out)
    figure(seg, comb)


def fmt(x):
    return f"{x:.3f}" if abs(x) < 2 else f"{x:.1f}"


def table(out):
    ch = out["choice"]
    L = ["# Walk follow-up: what breaks the stimulated tissue, and all walk fixes together (seeds 34-45)", "",
         "v1 = original organoid. v2 = crawl model (`gate=1`, `center_reward=0.005`, varied neurons). "
         "**v3 combined** = v2 + inhibitory plasticity (`eta_inh=3e-4`) + feedback dead zone (`fb_deadzone=0.06`, "
         f"acts only with stimulated feedback), with the inhibitory target rate set on seeds 100-102: "
         f"**{ch['inh_target']:g} Hz** (`results/walk_followup_choice.json`; total ranks {ch['total_rank']}).", "",
         *([f"With that target, and without stimulated feedback (where the dead zone does nothing), the combined v3 has "
            f"exactly the settings of the walk run *v3 inhibitory plasticity*; on 13 seeds run both ways the scores were "
            f"identical. Those runs are reused for: {', '.join(out['reused_v3_inh'])}.", ""] if out["reused_v3_inh"] else []),
         "## Which v2 change breaks the stimulated tissue? (cart-pole, feedback by stimulation)", "",
         "| Condition | Steps balanced (mean ± SD) | Rate (Hz) | Peak rate (Hz) | Before rest | After 10 min rest |",
         "|---|---|---|---|---|---|"]
    for c, r in out["diagnose"].items():
        L.append(f"| {'v2 (all three)' if c == 'v2' else LABEL[c]} | {fmt(r['score'])} ± {fmt(r['sd'])} | {r['rate']:.1f} | {r['peak_rate']:.1f} | "
                 f"{r.get('before_rest', float('nan')):.0f} | {r.get('after_rest', float('nan')):.0f} |")
    for g, conds in out["combined"].items():
        L += ["", f"## {GROUP[g]}", "", "| Condition | Score (mean ± SD) | Rate (Hz) | Peak rate (Hz) |", "|---|---|---|---|"]
        for c, r in conds.items():
            L.append(f"| {LABEL.get(c) or label(c)} | {fmt(r['score'])} ± {fmt(r['sd'])} | {r['rate']:.1f} | {r['peak_rate']:.1f} |")
    L += ["", "## Tests on the final score (exact paired sign flip, Holm within family)", "",
          "| Family | Group | Comparison | Mean difference | Seeds better | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for t in out["tests"]:
        L.append(f"| {t['family']} | {t['group']} | {t['comparison']} | {t['diff']:+.3g} | {t['wins']}/{t['n']} | "
                 f"{t['p']:.3f} | {t['p_holm']:.3f} |")
    L += ["", "## Secondary measures (unadjusted)", "", "| Group | Comparison | Mean difference | Seeds higher | p |",
          "|---|---|---|---|---|"]
    for t in out["secondary_unadjusted"]:
        L.append(f"| {t['group']} | {t['comparison']} | {t['diff']:+.3g} | {t['wins']}/{t['n']} | {t['p']:.3f} |")
    (ROOT / "docs" / "walk_followup_table.md").write_text("\n".join(L) + "\n")


def dots(ax, x, vals, color, mean_color=INK):
    vals = np.asarray(vals)
    ax.scatter(x + np.linspace(-0.15, 0.15, len(vals)), vals, s=14, color=color, alpha=0.7, lw=0, zorder=2)
    ax.plot([x - 0.28, x + 0.28], [vals.mean()] * 2, color=mean_color, lw=2, zorder=3)


def figure(seg, comb):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1.3, 2]))
    for ax, key, title in ((axes[0], score, "steps balanced"), (axes[1], rate, "firing rate (Hz)")):
        for i, c in enumerate(DIAG):
            dots(ax, i, [key(r) for r in seg[c].values()], BLUE if c == "v1" else ORANGE if c == "v2" else GREY)
        ax.set_xticks(range(len(DIAG)), ["v1", "+gate", "+centre", "+varied", "v2"])
        ax.set_title(f"Stimulated cart-pole: {title}", fontsize=10, color=INK, loc="left")
    names = list(GROUP)
    short = ["Cart-pole\nundivided", "Pulse order\nundivided", "Cart-pole\nstimulation", "Robot\ndivided, broadcast"]
    ax = axes[2]
    for i, g in enumerate(names):
        v2 = np.mean([r["score"] for r in comb[g]["v2"].values()])
        for dx, c, col in ((-0.2, "v2", ORANGE), (0.2, "v3_combined", BLUE)):
            vals = [r["score"] / v2 for r in comb[g][c].values()]
            ax.scatter(i + dx + np.linspace(-0.08, 0.08, len(vals)), vals, s=12, color=col, alpha=0.7, lw=0)
            ax.plot([i + dx - 0.12, i + dx + 0.12], [np.mean(vals)] * 2, color=INK, lw=2)
    ax.axhline(1, color=GRID, lw=1, zorder=0)
    ax.set_yscale("log")
    ticks = [0.125, 0.25, 0.5, 1, 2, 4]
    ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks(range(len(names)), short, fontsize=8)
    ax.set_title("Score relative to v2 mean: v2 (orange), v3 combined (blue)", fontsize=10, color=INK, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "walk_followup")


if __name__ == "__main__":
    main()
