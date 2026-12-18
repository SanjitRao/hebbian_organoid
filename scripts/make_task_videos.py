"""Videos of trained organoids on the tasks beyond cart-pole: tracking, Pong, robot steering, pulse order.

    python scripts/make_task_videos.py                         # the standard set, for every task
    python scripts/make_task_videos.py pong                    # the standard set, for one task
    python scripts/make_task_videos.py pong feedback_s13       # one run, before vs after training
    python scripts/make_task_videos.py pong feedback_s13 yoked_s13 --together   # two runs, side by side

Runs come from results/tasks/<task>. Videos go to results/videos_<task> (pulse order: videos_pulses).
The standard set, for each task, uses the seed with the median final score of each condition:
    <cond>_s<seed>_before_after.gif        untrained vs trained, broadcast feedback in the undivided tissue
                                           and feedback by stimulation in the divided tissue
    feedback_vs_yoked_s<seed>.gif          trained with real vs shuffled feedback (same seed)

Learning is off in every video: it shows what the tissue knew at that point. Each panel plays one
typical test attempt (the median of 20). The strip below plots the organoid's push (solid blue)
against what a hand-written controller would push in the same situation (dashed green); for pulse
order, against the right answer. The closer the two lines, the better the organoid has learned.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid.network import seed_numba                            # noqa: E402
from organoid.runs import load_run                                 # noqa: E402

INK, GREY, BLUE, RED, GREEN, GOLD = "#222222", "#9a9a9a", "#2a6fbb", "#c8432b", "#12a37f", "#e0a800"
RUNS = ROOT / "results" / "tasks"
FOLDER = {"tracking": "videos_tracking", "pong": "videos_pong", "robot": "videos_robot",
          "pulse_order": "videos_pulses"}
TITLE = {"tracking": "Target tracking", "pong": "Pong", "robot": "Robot steering", "pulse_order": "Pulse order"}
COND = {"feedback": "undivided, broadcast feedback", "seg_stim": "divided, stimulated feedback",
        "yoked": "undivided, shuffled feedback"}
N_TRIALS = 8                                                       # pulse order: trials per video


# --- playing episodes -------------------------------------------------------------------------

def snapshot(task, env):
    if task == "tracking":
        return dict(pos=env.pos, goal=env.g)
    if task == "pong":
        return dict(bx=env.bx, by=env.by, y=env.y, hits=env.hits)
    if task == "robot":
        return dict(q=env.q.copy(), h=env.h, light=env.light.copy(), hits=env.hits)
    return {}


def record(exp, task):
    """One episode with learning off, with the task's own state after every step."""
    env, frames = exp.env, []
    advance = env.advance

    def spy(u):
        out = advance(u)
        frames.append(snapshot(task, env))
        return out
    env.advance = spy
    try:
        score, log = exp.episode(learn=False, record=True)
    finally:
        del env.advance
    ideal = np.array([float(np.atleast_1d(type(env).controller(s))[0]) for s in log["state"]])
    return dict(score=score, frames=frames, push=log["force"] / exp.cfg.force_max, ideal=ideal,
                pillars=[p.copy() for p in getattr(env, "pillars", [])], n=len(frames))


def rollout(task, run, at, tries=20, seed=1):
    """The median of `tries` test attempts (pulse order: a fixed set of test trials)."""
    exp = load_run(run, at)
    exp.rng = exp.env.rng = np.random.default_rng(seed)
    seed_numba(seed)
    info = dict(name=run.name, steps=exp.steps, dt=exp.env.dt, cond=run.name.rsplit("_s", 1)[0])
    if task == "pulse_order":
        return dict(info, **pulse_trials(exp, seed))
    eps = [record(exp, task) for _ in range(tries)]
    k = np.argsort([e["score"] for e in eps], kind="stable")[len(eps) // 2]
    return dict(info, **eps[k], mean=float(np.mean([e["score"] for e in eps])))


def pulse_trials(exp, seed):
    """Two test trials at each silence, the same ones for every run with this seed."""
    env, rng = exp.env, np.random.default_rng(seed)
    pick = [int(i) for d in np.unique(env.delay)
            for i in rng.choice([i for i in env.test_idx if env.delay[i] == d], 2, replace=False)]
    rng.shuffle(pick)
    inputs, push, truth, delay, right = [], [], [], [], []
    for i in pick:
        env.force_test = i
        ok, log = exp.episode(learn=False, record=True)
        inputs.append((env.X[i] + 1) / 2)
        push.append(log["force"][:, 0] if log["force"].ndim > 1 else log["force"])
        truth.append(env.y[i, 0]); delay.append(int(env.delay[i])); right.append(ok)
    env.force_test = None
    overall = float(exp.evaluate(200).mean())     # eight trials are too few to judge a run by
    return dict(inputs=inputs, push=push, truth=truth, delay=delay, right=right,
                n=sum(len(p) for p in push), respond=env.respond, score=float(np.mean(right)),
                mean=overall)


# --- drawing ----------------------------------------------------------------------------------

def strip_axes(strip, ep, t_max, ideal_label):
    strip.set_xlim(0, t_max)
    strip.set_ylim(-1.15, 1.15)
    strip.axhline(0, color=GREY, lw=0.6)
    strip.set_yticks([-1, 0, 1])
    strip.tick_params(labelsize=7, length=2)
    strip.set_xlabel("time (s)", fontsize=8)
    for side in ("top", "right"):
        strip.spines[side].set_visible(False)
    a, = strip.plot([], [], color=BLUE, lw=1.4, label="organoid's push")
    b, = strip.plot([], [], color=GREEN, lw=1.2, ls="--", label=ideal_label)
    strip.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5, frameon=False)
    return a, b


def header(ax, ep, unit):
    when = "untrained" if ep["steps"] == 0 else f"after {ep['steps']:,} training steps"
    overall = f"right in {ep['mean']:.0%} of 200 test trials" if unit == "pulses" else \
        f"mean {unit} over 20 attempts: {ep['mean']:.2f}; this one is typical"
    ax.set_title(f"{COND.get(ep['cond'], ep['cond'])}, seed {ep['name'].rsplit('_s', 1)[1]}, {when}\n{overall}",
                 fontsize=8, color=INK)
    return ax.text(0.5, -0.03, "", transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color=INK)


def build_tracking(ax, strip, ep, t_max):
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.5, 0.5); ax.axis("off")
    ax.plot([-1.2, 1.2], [0, 0], color=GREY, lw=1.5, zorder=0)
    goal = ax.add_patch(plt.Rectangle((0, -0.12), 0.3, 0.24, color=GREEN, alpha=0.25, lw=0))
    dot, = ax.plot([], [], "o", ms=12, color=BLUE)
    label = header(ax, ep, "share on target")
    p, q = strip_axes(strip, ep, t_max, "hand-written controller")
    t = np.arange(ep["n"]) * ep["dt"]
    hits = np.cumsum([abs(f["goal"] - f["pos"]) < 0.15 for f in ep["frames"]])

    def draw(i):
        j = min(i, ep["n"] - 1)
        f = ep["frames"][j]
        goal.set_x(f["goal"] - 0.15)
        dot.set_data([f["pos"]], [0])
        label.set_text(f"{t[j]:.1f} s   on target {hits[j] / (j + 1):.0%} of the time")
        p.set_data(t[:j + 1], ep["push"][:j + 1]); q.set_data(t[:j + 1], ep["ideal"][:j + 1])
    return draw


def build_pong(ax, strip, ep, t_max):
    ax.set_xlim(-0.1, 1.05); ax.set_ylim(-1.08, 1.08); ax.set_aspect("equal"); ax.axis("off")
    ax.plot([1.0, 1.0], [-1, 1], color=GREY, lw=3)
    ax.plot([0, 1], [1, 1], color=GREY, lw=1)
    ax.plot([0, 1], [-1, -1], color=GREY, lw=1)
    paddle, = ax.plot([], [], color=BLUE, lw=6, solid_capstyle="butt")
    ball, = ax.plot([], [], "o", ms=8, color=RED)
    label = header(ax, ep, "returns")
    p, q = strip_axes(strip, ep, t_max, "hand-written controller")
    t = np.arange(ep["n"]) * ep["dt"]

    def draw(i):
        j = min(i, ep["n"] - 1)
        f = ep["frames"][j]
        paddle.set_data([-0.02, -0.02], [f["y"] - 0.2, f["y"] + 0.2])
        ball.set_data([max(f["bx"], 0)], [f["by"]])
        end = i >= ep["n"] - 1
        missed = end and f["hits"] < 10 and f["bx"] <= 0
        label.set_text(f"{t[j]:.1f} s   returns {f['hits']}" + ("   missed" if missed else ""))
        label.set_color(RED if missed else INK)
        p.set_data(t[:j + 1], ep["push"][:j + 1]); q.set_data(t[:j + 1], ep["ideal"][:j + 1])
    return draw


def build_robot(ax, strip, ep, t_max):
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, ec=GREY, lw=2))
    for c in ep["pillars"]:
        ax.add_patch(plt.Circle(c, 0.12, color=GREY))
    light, = ax.plot([], [], "*", ms=16, color=GOLD, mec="#a07800")
    trail, = ax.plot([], [], color=BLUE, lw=1, alpha=0.4)
    body = ax.add_patch(plt.Circle((0, 0), 0.05, color=BLUE))
    nose, = ax.plot([], [], color=INK, lw=2)
    label = header(ax, ep, "lights")
    p, q = strip_axes(strip, ep, t_max, "hand-written controller")
    t = np.arange(ep["n"]) * ep["dt"]
    xy = np.array([f["q"] for f in ep["frames"]])
    crashed = ep["n"] < 500

    def draw(i):
        j = min(i, ep["n"] - 1)
        f = ep["frames"][j]
        light.set_data([f["light"][0]], [f["light"][1]])
        trail.set_data(xy[max(0, j - 60):j + 1, 0], xy[max(0, j - 60):j + 1, 1])
        body.center = f["q"]
        nose.set_data([f["q"][0], f["q"][0] + 0.1 * np.cos(f["h"])], [f["q"][1], f["q"][1] + 0.1 * np.sin(f["h"])])
        end = crashed and i >= ep["n"] - 1
        label.set_text(f"{t[j]:.1f} s   lights reached {f['hits']}" + ("   crashed" if end else ""))
        label.set_color(RED if end else INK)
        p.set_data(t[:j + 1], ep["push"][:j + 1]); q.set_data(t[:j + 1], ep["ideal"][:j + 1])
    return draw


def build_pulses(ax, strip, ep, t_max):
    """Two lamps (the pulses, as the electrodes see them), then the organoid's answer.

    Eight trials are a small sample: the run's accuracy over 200 test trials is in the title."""
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.8, 0.8); ax.set_aspect("equal"); ax.axis("off")
    lamps = [ax.add_patch(plt.Circle((x, 0.25), 0.22, color=GREY)) for x in (-0.6, 0.6)]
    for x, s in ((-0.6, "A"), (0.6, "B")):
        ax.text(x, 0.25, s, ha="center", va="center", fontsize=12, color="white", weight="bold")
    answer = ax.text(0, -0.45, "", ha="center", fontsize=10, color=INK)
    label = header(ax, ep, "pulses")
    starts = np.cumsum([0] + [len(p) for p in ep["push"]])
    dt = ep["dt"]
    push = np.concatenate(ep["push"])
    truth = np.concatenate([np.where(np.arange(len(p)) >= len(p) - ep["respond"], tr, np.nan)
                            for p, tr in zip(ep["push"], ep["truth"])])
    p, q = strip_axes(strip, ep, t_max, "right answer")
    q.set_linewidth(3); q.set_linestyle("-"); q.set_alpha(0.6)
    strip.set_yticks([-1, 0, 1]); strip.set_yticklabels(["A last", "0", "B last"], fontsize=7)
    t = np.arange(len(push)) * dt
    for s in starts[1:-1]:
        strip.axvline(s * dt, color=GREY, lw=0.5, ls=":")

    def draw(i):
        j = min(i, len(push) - 1)
        k = int(np.searchsorted(starts, j, side="right") - 1)
        m = j - starts[k]
        for lamp, on in zip(lamps, ep["inputs"][k][m]):
            lamp.set_color(GOLD if on > 0.5 else GREY)
        n_done = k + (m == len(ep["push"][k]) - 1 or i >= len(push) - 1)
        d = ep["delay"][k]
        silence = "answer during the second pulse" if d < 0 else f"{20 * d} ms of silence before the answer"
        label.set_text(f"trial {k + 1} of {len(ep['push'])}: {silence}\n"
                       f"right so far in this video: {int(sum(ep['right'][:n_done]))} of {n_done}")
        if m >= len(ep["push"][k]) - ep["respond"]:
            said = "B last" if np.mean(ep["push"][k][-ep['respond']:]) > 0 else "A last"
            ok = ep["right"][k]
            answer.set_text(f"organoid: {said}   " + ("right" if ok else "wrong"))
            answer.set_color(GREEN if ok else RED)
        else:
            answer.set_text("")
        p.set_data(t[:j + 1], push[:j + 1]); q.set_data(t[:j + 1], truth[:j + 1])
    return draw


BUILD = {"tracking": build_tracking, "pong": build_pong, "robot": build_robot, "pulse_order": build_pulses}


def render(task, episodes, out, fps=20, hold=1.5):
    dt = episodes[0]["dt"]
    longest = max(ep["n"] for ep in episodes)
    slow = 5.0 if task == "pulse_order" else 1.0             # pulses last 60 ms: show them slowed
    stride = max(1, round(1 / (fps * dt * slow)))
    fps = 1 / (stride * dt * slow)
    n = len(episodes)
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 4.9), dpi=80, squeeze=False,
                             gridspec_kw={"height_ratios": [2.3, 1]})
    draws = [BUILD[task](axes[0, k], axes[1, k], ep, longest * dt) for k, ep in enumerate(episodes)]
    fig.suptitle(TITLE[task] + (f"   (slowed {slow:g}x)" if slow > 1 else ""), fontsize=10, color=INK)
    fig.tight_layout(h_pad=4.5 if task == "pulse_order" else 3.2)
    frames = list(range(0, longest, stride)) + [longest] * int(hold * fps)
    anim = FuncAnimation(fig, lambda i: [d(i) for d in draws] and [], frames=frames, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out


# --- which runs -------------------------------------------------------------------------------

def median_seed(task, cond):
    scores = {}
    for d in sorted((RUNS / task).glob(f"{cond}_s[0-9]*")):
        with open(d / "evals.csv") as f:
            scores[int(d.name.rsplit("_s", 1)[1])] = float(list(csv.DictReader(f))[-1]["mean"])
    order = sorted(scores, key=lambda s: (scores[s], s))
    return order[(len(order) - 1) // 2]


def standard(task):
    jobs = []
    for cond in ("feedback", "seg_stim"):
        s = median_seed(task, cond)
        run = RUNS / task / f"{cond}_s{s}"
        jobs.append(([(run, 0), (run, None)], f"{cond}_s{s}_before_after.gif"))
    s = median_seed(task, "feedback")
    jobs.append(([(RUNS / task / f"feedback_s{s}", None), (RUNS / task / f"yoked_s{s}", None)],
                 f"feedback_vs_yoked_s{s}.gif"))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", choices=list(FOLDER), help="default: every task")
    ap.add_argument("runs", nargs="*", help="run names in results/tasks/<task>, e.g. feedback_s13")
    ap.add_argument("--together", action="store_true", help="the named runs after training, side by side")
    a = ap.parse_args()
    if a.runs and not a.task:
        ap.error("name the task before the runs")
    for task in [a.task] if a.task else list(FOLDER):
        if a.runs:
            runs = [RUNS / task / r for r in a.runs]
            for r in runs:
                if not (r / "evals.csv").exists():
                    sys.exit(f"no saved run {r}")
            jobs = [([(r, None) for r in runs], "_vs_".join(a.runs) + ".gif")] if a.together else \
                [([(r, 0), (r, None)], f"{r.name}_before_after.gif") for r in runs]
        else:
            jobs = standard(task)
        for panels, name in jobs:
            eps = [rollout(task, run, at) for run, at in panels]
            out = render(task, eps, ROOT / "results" / FOLDER[task] / name)
            print(f"wrote {out.relative_to(ROOT)}", flush=True)
            for ep in eps:
                print(f"   {ep['name']} at {ep['steps']:,} steps: this attempt {ep['score']:.2f}, "
                      f"mean of the test attempts {ep['mean']:.2f}", flush=True)
