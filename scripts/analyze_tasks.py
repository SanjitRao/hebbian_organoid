"""Figures, tables and statistics for the tasks beyond cart-pole, from results/tasks.

    python scripts/analyze_tasks.py

Same statistics as analyze.py: exact paired sign-flip tests over seeds, Holm-adjusted within each
tissue of each task. Writes results/tasks_summary.json, results/tasks_evals.csv, docs/tasks_table.md
and paper/figures/tasks_*.
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from analyze import AQUA, BLUE, GREY, GRID, INK, ROOT, holm, save, sign_flip_p
from organoid.tasks import DELAYS, TASKS
from run_tasks import TASK_NAMES

RUNS = ROOT / "results" / "tasks"
TITLE = {"tracking": "Target tracking", "pong": "Pong", "robot": "Robot steering", "pulse_order": "Pulse order"}
UNIT = {"tracking": "share of time on target", "pong": "returns before a miss (max 10)",
        "robot": "lights reached in 10 s", "pulse_order": "share of correct answers"}
TOP = {"tracking": 1.0, "pong": 10.0, "robot": 5.0, "pulse_order": 1.0}
NAMES = {"feedback": "Full model (broadcast)", "yoked": "Shuffled feedback", "constant": "Constant signal",
         "reward_only": "Raw reward, no critic", "rule_cov": "Covariance rule", "rule_stdp": "Pair STDP rule",
         "seg_stim": "Stimulation, via dendrites", "seg_stim_yoked": "Stimulation, shuffled",
         "seg_global": "Broadcast signal"}
SHORT = {"tracking": "share of time on target", "pong": "returns before a miss", "robot": "lights reached in 10 s",
         "pulse_order": "share correct"}
MIXED = ["feedback", "yoked", "constant", "reward_only", "rule_cov", "rule_stdp"]
SEG = ["seg_stim", "seg_stim_yoked", "seg_global"]


def load(task, cond):
    seeds, out = [], []
    for s in range(10, 22):
        d = RUNS / task / f"{cond}_s{s}"
        if (d / "DONE").exists():
            with open(d / "evals.csv") as f:
                out.append([[float(v) for v in r.values()] for r in csv.DictReader(f)])
            seeds.append(s)
    return seeds, np.array(out)


def controllers(n=400):
    """Scores of a simple hand-written controller and of doing nothing."""
    out = {}
    for t in TASK_NAMES:
        if t == "pulse_order":
            out[t] = dict(controller=1.0, nothing=0.5)
            continue
        out[t] = {}
        for name, f in (("controller", TASKS[t].controller), ("nothing", lambda s: 0.0)):
            env, sc = TASKS[t](np.random.default_rng(0)), []
            for _ in range(n):
                s, done = env.reset(), False
                while not done:
                    s, _, _, done = env.advance(float(f(s)))
                sc.append(env.score())
            out[t][name] = float(np.mean(sc))
    return out


def ci(d):
    h = 2.201 * d.std(ddof=1) / np.sqrt(len(d))             # t, 11 degrees of freedom
    return [d.mean(), d.mean() - h, d.mean() + h]


def fig_learning(data, ctrl):
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.3), sharex=True, sharey="col")
    for j, t in enumerate(TASK_NAMES):
        for i, (good, bad) in enumerate((("feedback", "yoked"), ("seg_stim", "seg_stim_yoked"))):
            ax = axes[i, j]
            for c, col in ((bad, GREY), (good, BLUE)):
                y, x = data[t][c][1][:, :, 2], data[t][c][1][:, :, 0] / 1e3
                ax.plot(x.T, y.T, color=col, lw=0.7, alpha=0.3)
                ax.plot(x.mean(0), y.mean(0), color=col, lw=2.2, marker="o", ms=3.5,
                        label="real feedback" if c == good else "shuffled feedback")
            ax.axhline(ctrl[t]["controller"], color=AQUA, lw=1.2, ls="--", label="hand-written controller")
            ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        axes[0, j].set_title(f"{TITLE[t]}\n", fontsize=9, color=INK)
        axes[0, j].text(0.5, 1.03, SHORT[t], transform=axes[0, j].transAxes, ha="center", fontsize=7, color=GREY)
        axes[0, j].set_ylim(0.4 if t == "pulse_order" else 0, TOP[t] * 1.04)
    axes[0, 0].set_ylabel("undivided tissue,\nbroadcast feedback", color=INK)
    axes[1, 0].set_ylabel("divided tissue,\nstimulated feedback", color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel("training steps (thousands)", fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8)
    save(fig, "tasks_learning")


def fig_conditions(data, ctrl):
    rows = [("Untrained", None)] + [(NAMES[c], c) for c in MIXED] + [("Untrained, divided", "seg0")] + \
           [(NAMES[c], c) for c in SEG]
    fig, axes = plt.subplots(1, 4, figsize=(7.8, 3.5), sharey=True)
    for ax, t in zip(axes, TASK_NAMES):
        for k, (_, c) in enumerate(rows):
            v = data[t]["feedback"][1][:, 0, 2] if c is None else data[t]["seg_stim"][1][:, 0, 2] if c == "seg0" \
                else data[t][c][1][:, -1, 2]
            col = BLUE if c in ("feedback", "seg_stim") else GREY
            ax.plot(v, np.full(len(v), k), "o", ms=4, color=col, alpha=0.4, mew=0)
            ax.plot([v.mean()] * 2, [k - 0.33, k + 0.33], color=col, lw=2.2)
        ax.axhline(len(MIXED) + 0.5, color=GREY, lw=0.6)
        ax.axvline(ctrl[t]["controller"], color=AQUA, lw=1.2, ls="--")
        ax.set_title(TITLE[t], fontsize=9, color=INK)
        ax.set_xlim(0.35 if t == "pulse_order" else -0.02 * TOP[t], TOP[t] * 1.03)
        ax.set_xlabel(UNIT[t].replace(" (", "\n("), fontsize=7.5)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows], color=INK)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "tasks_conditions")


def fig_memory(rows):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    out = {}
    x = np.arange(len(DELAYS))
    for c, col, lab in (("yoked", GREY, "shuffled feedback"), ("seg_stim", AQUA, "stimulated feedback, divided"),
                        ("feedback", BLUE, "broadcast feedback")):
        P = np.array([[float(r["score"]) for r in rows if r["task"] == "pulse_order" and r["condition"] == c
                       and r["test"] == f"delay {20 * d} ms"] for d in DELAYS]).T
        ax.plot(x, P.T, color=col, lw=0.6, alpha=0.25)
        ax.plot(x, P.mean(0), color=col, lw=2.2, marker="o", ms=4, label=lab)
        out[c] = {f"{20 * d} ms": [P[:, k].mean(), P[:, k].std(ddof=1), sign_flip_p(P[:, k] - 0.5)]
                  for k, d in enumerate(DELAYS)}
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(["during\nthe pulse"] + [f"{20 * d} ms" for d in DELAYS[1:]])
    ax.set_xlabel("silence before the answer"); ax.set_ylabel("share correct"); ax.set_ylim(0.3, 1.02)
    ax.legend(frameon=False, fontsize=7.5); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, "tasks_memory")
    return out


def fig_stress(rows):
    fig, axes = plt.subplots(1, 4, figsize=(8.4, 3.0))
    out = {}
    for ax, t in zip(axes, TASK_NAMES):
        tests = [k for k in dict.fromkeys(r["test"] for r in rows if r["task"] == t) if not k.startswith("delay")]
        for off, c, col in ((-0.17, "feedback", GREY), (0.17, "seg_stim", BLUE)):
            get = lambda k: np.array([float(r["score"]) for r in rows if r["task"] == t                # noqa: E731
                                      and r["condition"] == c and r["test"] == k])
            have = [k for k in tests if k != "baseline" and len(get(k))]
            adj = holm([sign_flip_p(get(k) - get("baseline")) for k in have])
            out[f"{t}/{c}"] = {"baseline": [get("baseline").mean(), None],
                               **{k: [get(k).mean(), float(p)] for k, p in zip(have, adj)}}
            for i, k in enumerate(tests):
                v = get(k)
                if len(v):
                    ax.plot(v, np.full(len(v), i + off), "o", ms=2.5, color=col, alpha=0.35, mew=0)
                    ax.plot([v.mean()] * 2, [i + off - 0.15, i + off + 0.15], color=col, lw=2.2,
                            label={"feedback": "broadcast, undivided", "seg_stim": "stimulated, divided"}[c] if i == 0 else None)
        ax.set_yticks(range(len(tests)))
        ax.set_yticklabels([k.replace("10 min rest, steady feedback stimulation", "rest + steady stimulation")
                            for k in tests], color=INK, fontsize=6.5)
        ax.set_ylim(6.5, -0.5); ax.set_title(TITLE[t], fontsize=8.5, color=INK)
        ax.set_xlabel(SHORT[t], fontsize=7); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6)
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=8)
    save(fig, "tasks_stress")
    return out


def main():
    data = {t: {c: load(t, c) for c in MIXED + SEG} for t in TASK_NAMES}
    ctrl, summary = controllers(), {}
    md = []
    with open(ROOT / "results" / "tasks_evals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "condition", "seed", "steps", "episodes", "mean", "median", "frac_best", "exc_rate_hz"])
        for t in TASK_NAMES:
            for c, (seeds, ev) in data[t].items():
                assert seeds == list(range(10, 22)), (t, c, seeds)
                w.writerows([t, c, s, *(round(float(v), 4) for v in row)] for s, e in zip(seeds, ev) for row in e)
    fmt = {"tracking": "{:.2f}", "pong": "{:.1f}", "robot": "{:.1f}", "pulse_order": "{:.2f}"}
    cells = {}
    for t in TASK_NAMES:
        S = summary[t] = dict(reference=ctrl[t])
        for conds, ref in ((MIXED, "feedback"), (SEG, "seg_stim")):
            base = data[t][ref][1]
            others = [c for c in conds if c != ref]
            raw = [sign_flip_p(base[:, -1, 2] - base[:, 0, 2])] + \
                  [sign_flip_p(base[:, -1, 2] - data[t][c][1][:, -1, 2]) for c in others]
            adj = holm(raw)
            S[f"untrained_{ref}"] = dict(mean=base[:, 0, 2].mean(), sd=base[:, 0, 2].std(ddof=1), p_adj=adj[0])
            for c in conds:
                v = data[t][c][1][:, -1, 2]
                S[c] = dict(mean=v.mean(), sd=v.std(ddof=1), final=v.tolist(), rate=data[t][c][1][:, -1, 5].mean(),
                            curve=data[t][c][1][:, :, 2].mean(0).tolist(),
                            p_adj=None if c == ref else adj[1 + others.index(c)],
                            lead_of_reference=None if c == ref else ci(base[:, -1, 2] - v))
        S["broadcast_undivided_minus_stimulated_divided"] = ci(
            data[t]["feedback"][1][:, -1, 2] - data[t]["seg_stim"][1][:, -1, 2])
        for k, s in S.items():
            if isinstance(s, dict) and "sd" in s:
                p = s["p_adj"]
                star = "" if p is None else " *" if p < 0.05 else ""
                cells[t, k] = f"{fmt[t].format(s['mean'])} ± {fmt[t].format(s['sd'])}{star}"
    head = "| Condition | " + " | ".join(f"{TITLE[t]} ({UNIT[t]})" for t in TASK_NAMES) + " |"
    md = [head, "|" + "---|" * 5]
    md.append("| Doing nothing | " + " | ".join(fmt[t].format(ctrl[t]["nothing"]) for t in TASK_NAMES) + " |")
    md.append("| Hand-written controller | " + " | ".join(fmt[t].format(ctrl[t]["controller"]) for t in TASK_NAMES) + " |")
    for title, ref, conds in (("Undivided tissue", "feedback", MIXED), ("Divided tissue", "seg_stim", SEG)):
        md.append(f"| **{title}** | | | | |")
        for name, k in [("Untrained", f"untrained_{ref}")] + [(NAMES[c], c) for c in conds]:
            b = "**" if k == ref else ""
            md.append(f"| {b}{name}{b} | " + " | ".join(f"{b}{cells[t, k]}{b}" for t in TASK_NAMES) + " |")
    (ROOT / "docs" / "tasks_table.md").write_text("\n".join(md) + "\n")
    fig_learning(data, ctrl); fig_conditions(data, ctrl)
    path = ROOT / "results" / "tasks_stress.csv"
    if path.exists():
        with open(path) as f:
            rows = list(csv.DictReader(f))
        summary["memory"], summary["stress"] = fig_memory(rows), fig_stress(rows)
    (ROOT / "results" / "tasks_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(md))
    for t in TASK_NAMES:
        print(t, {c: (np.round(summary[t][c]["curve"], 2).tolist(), round(summary[t][c]["rate"], 1),
                      summary[t][c]["p_adj"]) for c in MIXED + SEG})
        print("   seg_stim minus seg_global", np.round(summary[t]["seg_global"]["lead_of_reference"], 3),
              " undivided minus divided", np.round(summary[t]["broadcast_undivided_minus_stimulated_divided"], 3))
    print(json.dumps({k: summary.get(k) for k in ("memory", "stress")}, indent=1))


if __name__ == "__main__":
    main()
