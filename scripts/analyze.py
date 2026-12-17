"""Figures, tables and numbers for the paper, from the runs in results/runs.

    python scripts/analyze.py

Writes paper/figures/*.pdf (and .png), paper/table_*.tex, results/evals.csv and results/summary.json.
Needs every run of scripts/run_experiments.py, including its checkpoints.
"""
import csv
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid.cartpole import TH_LIM, X_LIM      # noqa: E402
from organoid.runs import load_run               # noqa: E402

RUNS, FIGS = ROOT / "results" / "runs", ROOT / "paper" / "figures"
INK, GREY, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NAMES = {
    "feedback": "Full model (broadcast)",
    "yoked": "Shuffled feedback",
    "one_horizon": "Short-horizon critic only",
    "coverage_25": "25% electrode coverage",
    "constant": "Constant signal",
    "reward_only": "Failure signal only",
    "rule_cov": "Covariance rule",
    "rule_stdp": "Pair STDP rule",
    "seg_global": "Broadcast signal",
    "seg_stim": "Stimulation, via dendrites",
    "seg_stim_yoked": "Stimulation, shuffled",
    "seg_stim_soma": "Stimulation, cell bodies only",
}
MIXED = [c for c in NAMES if not c.startswith("seg")]
SEG = [c for c in NAMES if c.startswith("seg")]
REFERENCE = {**{c: "feedback" for c in MIXED}, **{c: "seg_stim" for c in SEG}}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "pdf.fonttype": 42})


def load(cond):
    """evals for each finished seed: arrays [seed, checkpoint, column]."""
    seeds, out = [], []
    for d in sorted(RUNS.glob(f"{cond}_s[0-9]*")):
        if (d / "DONE").exists():
            with open(d / "evals.csv") as f:
                out.append([[float(v) for v in r.values()] for r in csv.DictReader(f)])
            seeds.append(int(d.name.rsplit("_s", 1)[1]))
    return seeds, np.array(out)


def sign_flip_p(d):
    """Exact two-sided paired permutation test on the mean difference."""
    d = np.asarray(d, float)
    obs = abs(d.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs((flips * d).mean(1)) >= obs - 1e-9).mean())


def holm(ps):
    """Holm-Bonferroni adjusted p values, in the order given."""
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.maximum.accumulate(ps[order] * (len(ps) - np.arange(len(ps))))
    out = np.empty(len(ps))
    out[order] = np.minimum(adj, 1.0)
    return out


def policy(run, at, episodes=40):
    """Force as a linear function of state, and how episodes end, at one checkpoint."""
    exp = load_run(run, at)
    S, F, ends = [], [], {"fell": 0, "rail": 0, "full": 0}
    for _ in range(episodes):
        _, log = exp.episode(learn=False, record=True)
        S.append(log["state"]); F.append(log["force"])
        s = exp.env.s
        ends["fell" if abs(s[2]) > TH_LIM else "rail" if abs(s[0]) > X_LIM else "full"] += 1
    S, F = np.concatenate(S), np.concatenate(F)
    coef = np.linalg.lstsq(np.c_[np.ones(len(S)), S], F, rcond=None)[0]
    return S, F, coef, {k: v / episodes for k, v in ends.items()}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_schematic():
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    ax.set_xlim(-1, 101); ax.set_ylim(0, 38); ax.axis("off")

    def box(x, y, w, h, title, sub, edge=GREY):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", color=INK, fontsize=9)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", color=GREY, fontsize=7.2)

    def arrow(a, b, color=GREY):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3,
                                              shrinkA=0, shrinkB=0))
    box(0, 20, 18, 13, "Cart-pole", "every 20 ms")
    box(26, 20, 18, 13, "Electrodes", "16, fixed")
    box(52, 20, 20, 13, "Spiking tissue", "320 exc. + 80 inh.", BLUE)
    box(80, 20, 20, 13, "Readout", "right − left, fixed")
    box(26, 1, 18, 11, "Critic", "sees state only")
    for a, b in (((18, 26.5), (26, 26.5)), ((44, 26.5), (52, 26.5)), ((72, 26.5), (80, 26.5))):
        arrow(a, b)
    ax.plot([90, 90, 9], [33, 36.5, 36.5], color=GREY, lw=1.3)
    arrow((9, 36.5), (9, 33))
    ax.text(50, 37, "force on the cart", ha="center", va="bottom", color=GREY, fontsize=7.5)
    ax.plot([9, 9], [20, 6.5], color=GREY, lw=1.3)
    arrow((9, 6.5), (26, 6.5))
    ax.plot([44, 62], [6.5, 6.5], color=ORANGE, lw=1.3)
    arrow((62, 6.5), (62, 20), ORANGE)
    ax.text(64, 8, "one training signal, broadcast\nto every plastic synapse", color=INK,
            fontsize=7.5, va="center")
    save(fig, "schematic")


def fig_segregated():
    """Where the training signal travels in the segregated, stimulation-only tissue."""
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.set_xlim(-1, 101); ax.set_ylim(0, 45); ax.axis("off")

    def box(x, y, w, h, title, sub, edge=GREY):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", color=INK, fontsize=9)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", color=GREY, fontsize=7.2)

    def arrow(a, b, color=GREY):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3,
                                              shrinkA=0, shrinkB=0))
    ax.add_patch(plt.Rectangle((27, 2), 50, 40, fc="#f6f6f6", ec=GREY, lw=0.8))
    ax.text(52, 39.5, "tissue: 400 neurons, recurrently connected", ha="center", va="center",
            color=GREY, fontsize=7.5)
    box(0, 25, 18, 11, "Electrodes", "cart-pole state")
    box(30, 25, 18, 11, "Sensory", "100 neurons", BLUE)
    box(56, 25, 18, 11, "Motor", "2 x 60 neurons", BLUE)
    box(83, 25, 17, 11, "Readout", "fixed")
    box(0, 5, 18, 11, "Electrode", "critic's signal")
    box(30, 5, 18, 11, "Feedback", "100 neurons", ORANGE)
    arrow((18, 30.5), (30, 30.5)); arrow((48, 30.5), (56, 30.5), BLUE)
    arrow((74, 30.5), (83, 30.5)); arrow((18, 10.5), (30, 10.5), ORANGE)
    ax.plot([48, 65], [10.5, 10.5], color=ORANGE, lw=1.3)
    arrow((65, 10.5), (65, 25), ORANGE)
    ax.text(52, 32, "plastic", ha="center", va="bottom", color=INK, fontsize=7.2)
    ax.text(63.5, 17.5, "spikes onto\ndendrites", ha="right", va="center", color=INK, fontsize=7.2)
    save(fig, "segregated")


def curves(ax, data, c, col):
    x, y = data[c][1][:, :, 0] / 1e3, data[c][1][:, :, 2]
    for a, b in zip(x, y):
        ax.plot(a, b, color=col, lw=0.8, alpha=0.3)
    ax.plot(x.mean(0), y.mean(0), color=col, lw=2.2, marker="o", ms=4)
    ax.set_title(NAMES[c], fontsize=8.5, color=INK)
    ax.set_ylim(0, 510); ax.set_xlim(-4, x.max() + 4)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def fig_curves(data, conds, name):
    fig, axes = plt.subplots(1, len(conds), figsize=(6.8, 2.4), sharey=True)
    for ax, c in zip(axes, conds):
        curves(ax, data, c, BLUE if c in ("feedback", "seg_stim") else GREY)
    for ax in axes:
        ax.set_xlabel("steps (thousands)")
        ax.title.set_fontsize(8.5 if len(conds) < 4 else 7.2)
    axes[0].set_ylabel("steps balanced (max 500)")
    fig.tight_layout()
    save(fig, name)


def fig_conditions(data):
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [len(MIXED) + 1, len(SEG) + 1]})
    for ax, conds, ref, title in ((axes[0], MIXED, "feedback", "Mixed populations"),
                                  (axes[1], SEG, "seg_stim", "Separate sensory, feedback and motor neurons")):
        rows = [("Untrained", data[ref][1][:, 0, 2], False)] + \
               [(NAMES[c], data[c][1][:, -1, 2], c == ref) for c in conds]
        for k, (name, v, hero) in enumerate(rows):
            col = BLUE if hero else GREY
            ax.plot(v, np.full(len(v), k), "o", ms=4.5, color=col, alpha=0.4, mew=0)
            ax.plot([v.mean()] * 2, [k - 0.32, k + 0.32], color=col, lw=2.4)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([q[0] for q in rows], color=INK)
        ax.invert_yaxis(); ax.set_xlim(0, 510)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[1].set_xlabel("steps balanced after training (max 500)")
    fig.tight_layout()
    save(fig, "conditions")


def fig_stress(rows):
    tests = list(dict.fromkeys(q["test"] for q in rows))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True, sharex=True)
    for ax, c in zip(axes, ("feedback", "seg_stim")):
        for k, t in enumerate(tests):
            v = np.array([float(q["mean"]) for q in rows if q["condition"] == c and q["test"] == t])
            ax.plot(v, np.full(len(v), k), "o", ms=4.5, color=GREY, alpha=0.4, mew=0)
            ax.plot([v.mean()] * 2, [k - 0.32, k + 0.32], color=BLUE, lw=2.4)
            if k == 0:
                ax.axvline(v.mean(), color=BLUE, lw=0.8, ls=":")
        ax.set_title("Broadcast, mixed" if c == "feedback" else "Stimulation, segregated",
                     fontsize=9, color=INK)
        ax.set_xlim(0, 510); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("steps balanced (max 500)")
    axes[0].set_yticks(range(len(tests)))
    axes[0].set_yticklabels(tests, color=INK)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "stress")


def fig_rest(rows):
    modes = list(dict.fromkeys(q["mode"] for q in rows))
    fig, ax = plt.subplots(figsize=(5.6, 1.9))
    for k, m in enumerate(modes):
        v = np.array([float(q["mean"]) for q in rows if q["mode"] == m])
        ax.plot(v, np.full(len(v), k), "o", ms=4.5, color=GREY, alpha=0.4, mew=0)
        ax.plot([v.mean()] * 2, [k - 0.32, k + 0.32], color=BLUE, lw=2.4)
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels(modes, color=INK)
    ax.invert_yaxis(); ax.set_xlim(0, 510)
    ax.set_xlabel("steps balanced after 10 minutes (max 500)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "rest")


def fig_policy(before, after):
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), sharey=True)
    for ax, runs, title in ((axes[0], before, "Before training"), (axes[1], after, "After training")):
        edges = np.linspace(-12, 12, 13)
        mid = (edges[1:] + edges[:-1]) / 2
        curves = []
        for S, F, _, _ in runs:
            th = np.degrees(S[:, 2])
            k = np.digitize(th, edges) - 1
            c = np.array([F[k == b].mean() if (k == b).sum() >= 20 else np.nan for b in range(12)])
            curves.append(c)
            ax.plot(mid, c, color=BLUE, lw=0.9, alpha=0.4)
        ok = np.isfinite(curves).sum(0) >= 3
        m = np.array([np.nanmean(np.array(curves)[:, b]) if ok[b] else np.nan for b in range(12)])
        ax.plot(mid, m, color=BLUE, lw=2.2, marker="o", ms=4)
        ax.axhline(0, color=GREY, lw=0.7); ax.axvline(0, color=GREY, lw=0.7)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("pole angle (deg, right positive)")
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel("mean force (N)")
    fig.tight_layout()
    save(fig, "policy")


def table(data, summary, conds, ref):
    u = data[ref][1]
    out = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"Condition & Steps balanced & Full episodes & Rate (Hz) & Adjusted $p$ \\", r"\midrule",
           rf"Untrained & ${u[:, 0, 2].mean():.0f} \pm {u[:, 0, 2].std(ddof=1):.0f}$ & "
           rf"{100 * u[:, 0, 4].mean():.0f}\% & {u[:, 0, 5].mean():.1f} & "
           rf"{fmt_p(summary[ref]['p_adj_start'])} \\"]
    for c in conds:
        s = summary[c]
        out.append(rf"{NAMES[c].replace('%', chr(92) + '%')} & ${s['mean']:.0f} \pm {s['sd']:.0f}$ & "
                   rf"{100 * s['frac_full']:.0f}\% & {s['rate']:.1f} & "
                   rf"{'--' if c == ref else fmt_p(s['p_adj'])} \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def fmt_p(p):
    return "$<0.01$" if p < 0.01 else f"{p:.2f}"


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    data = {}
    for c in NAMES:
        seeds, ev = load(c)
        if len(seeds):
            data[c] = (seeds, ev)
    with open(ROOT / "results" / "evals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "steps", "episodes", "mean", "median", "frac_full", "exc_rate_hz"])
        for c, (seeds, ev) in data.items():
            w.writerows([c, s, *(round(float(v), 4) for v in row)]
                        for s, e in zip(seeds, ev) for row in e)
    summary = {}
    for c, (seeds, ev) in data.items():
        fin = ev[:, -1, 2]
        summary[c] = dict(seeds=seeds, start=ev[:, 0, 2].tolist(), final=fin.tolist(),
                          curve=ev[:, :, 2].mean(0).tolist(), mean=fin.mean(),
                          sd=fin.std(ddof=1), frac_full=ev[:, -1, 4].mean(),
                          rate=ev[:, -1, 5].mean())
    # one family of tests per tissue: reference vs untrained, and vs each other condition
    for conds, ref in ((MIXED, "feedback"), (SEG, "seg_stim")):
        base = data[ref][1]
        others = [c for c in conds if c != ref]
        for c in others:
            assert data[c][0] == data[ref][0], f"seeds differ: {c}"
        raw = [sign_flip_p(base[:, -1, 2] - base[:, 0, 2])] + \
              [sign_flip_p(base[:, -1, 2] - data[c][1][:, -1, 2]) for c in others]
        adj = holm(raw)
        summary[ref].update(p_start=raw[0], p_adj_start=adj[0])
        for c, p0, p1 in zip(others, raw[1:], adj[1:]):
            summary[c].update(p=p0, p_adj=p1)
    pol = {}
    for c in ("feedback", "one_horizon", "seg_stim"):
        runs = [RUNS / f"{c}_s{k}" for k in data[c][0]]
        for when, at in (("before", 0), ("after", None)):
            if when == "before" and c != "feedback":
                continue
            res = pol[c, when] = [policy(q, at) for q in runs]
            summary[f"policy_{c}_{when}"] = dict(
                coef=[q[2].tolist() for q in res],
                mean_coef=np.mean([q[2] for q in res], 0).tolist(),
                ends={k: float(np.mean([q[3][k] for q in res])) for k in ("fell", "rail", "full")})
    fig_schematic(); fig_segregated(); fig_conditions(data)
    fig_curves(data, ["feedback", "one_horizon", "yoked"], "learning")
    fig_curves(data, ["seg_global", "seg_stim", "seg_stim_yoked", "seg_stim_soma"], "learning_seg")
    fig_policy(pol["feedback", "before"], pol["feedback", "after"])
    if (ROOT / "results" / "stress.csv").exists():
        with open(ROOT / "results" / "stress.csv") as f:
            rows = list(csv.DictReader(f))
        fig_stress(rows)
        for c in ("feedback", "seg_stim"):
            get = lambda t: np.array([float(q["mean"]) for q in rows     # noqa: E731
                                      if q["condition"] == c and q["test"] == t])
            tests = [t for t in dict.fromkeys(q["test"] for q in rows) if t != "baseline"]
            adj = holm([sign_flip_p(get(t) - get("baseline")) for t in tests])
            summary[f"stress_{c}"] = {"baseline": [get("baseline").mean(), None],
                                      **{t: [get(t).mean(), p] for t, p in zip(tests, adj)}}
    if (ROOT / "results" / "rest.csv").exists():        # from scripts/rest_test.py
        with open(ROOT / "results" / "rest.csv") as f:
            rows = list(csv.DictReader(f))
        fig_rest(rows)
        get = lambda m: np.array([float(q["mean"]) for q in rows if q["mode"] == m])  # noqa: E731
        modes = [m for m in dict.fromkeys(q["mode"] for q in rows) if m != "no rest"]
        adj = holm([sign_flip_p(get(m) - get("no rest")) for m in modes])
        summary["stress_rest_followup"] = {"no rest": [get("no rest").mean(), None],
                                           **{m: [get(m).mean(), p] for m, p in zip(modes, adj)}}
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "paper" / "table_results.tex").write_text(table(data, summary, MIXED, "feedback"))
    (ROOT / "paper" / "table_seg.tex").write_text(table(data, summary, SEG, "seg_stim"))
    for c in data:
        s = summary[c]
        print(f"{c:15s} {s['mean']:6.1f} +- {s['sd']:5.1f}  full {s['frac_full']:.2f}  "
              f"rate {s['rate']:5.1f}  p_adj {s.get('p_adj', s.get('p_adj_start'))}  "
              f"curve {np.round(s['curve']).astype(int)}  {np.round(s['final']).astype(int)}")
    for k, v in summary.items():
        if k.startswith("policy"):
            print(k, np.round(v["mean_coef"], 1), v["ends"],
                  "xdot signs +", sum(q[2] > 0 for q in v["coef"]), "/", len(v["coef"]))
        if k.startswith("stress"):
            print(k, {t: (round(m), p if p is None else round(p, 3)) for t, (m, p) in v.items()})


if __name__ == "__main__":
    main()
