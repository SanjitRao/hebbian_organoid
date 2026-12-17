"""Videos of the organoid balancing (or dropping) the pole, for any saved runs.

    python scripts/make_video.py --list                        # scores of every run, no video
    python scripts/make_video.py feedback_s0                   # one run, after training
    python scripts/make_video.py feedback_s0 --compare         # before vs after training
    python scripts/make_video.py feedback_s0 --pick worst      # its worst of 20 attempts
    python scripts/make_video.py feedback_s0 yoked_s0 --together   # side by side in one video
    python scripts/make_video.py "feedback_*"                  # one video for each match
    python scripts/make_video.py --all                         # one video for every run

Runs are folder names in results/runs (or paths). Videos go to results/videos.
Learning is off in the video: it shows what the tissue knew at that checkpoint.

Reading it: the blue arrow is the force the organoid chose. The strip below plots that force
(solid blue) against the pole angle (dashed red). A good controller pushes toward the side the
pole leans, so the two lines should move together.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid.cartpole import TH_LIM, X_LIM                       # noqa: E402
from organoid.network import seed_numba                           # noqa: E402
from organoid.runs import checkpoints, load_run                   # noqa: E402

INK, GREY, BLUE, RED = "#222222", "#9a9a9a", "#2a6fbb", "#c8432b"
POLE = 1.0
RUNS, VIDEOS = ROOT / "results" / "runs", ROOT / "results" / "videos"


def find_runs(names):
    """Folder names, quoted wildcards or paths -> run folders that have a checkpoint."""
    found = []
    for name in names:
        hits = [Path(name)] if checkpoints(name) else \
            [d for d in sorted(RUNS.glob(name)) if checkpoints(d)]
        if not hits:
            sys.exit(f"no saved run matches '{name}'. Use --list to see the runs.")
        found += [h for h in hits if h not in found]
    return found


def list_runs():
    print(f"{'run':18s} {'training steps':>14s} {'before':>7s} {'after':>7s} {'best':>7s}"
          "   (mean steps balanced, learning off)")
    for d in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        if (d / "evals.csv").exists():
            with open(d / "evals.csv") as f:
                rows = list(csv.DictReader(f))
            m = [float(x["mean"]) for x in rows]
            print(f"{d.name:18s} {int(rows[-1]['steps']):14,d} {m[0]:7.0f} {m[-1]:7.0f} {max(m):7.0f}")


def failure_reason(state):
    if abs(state[2]) > TH_LIM:
        return "pole fell " + ("right" if state[2] > 0 else "left")
    if abs(state[0]) > X_LIM:
        return "cart ran off the " + ("right" if state[0] > 0 else "left")
    return "balanced to the time limit"


def rollout(run, at, pick, tries, seed):
    """Play `tries` episodes and return the one asked for, with every attempt's length."""
    exp = load_run(run, at)
    exp.rng = np.random.default_rng(seed)
    exp.env.rng = exp.rng
    seed_numba(seed)
    eps = []
    for _ in range(tries if pick != "first" else 1):
        n, log = exp.episode(learn=False, record=True)
        # the log holds the state before each step; add the one that ended the episode
        states = np.vstack([log["state"], exp.env.s])
        eps.append(dict(n=n, states=states, force=log["force"]))
    lengths = np.array([e["n"] for e in eps])
    order = np.argsort(lengths, kind="stable")
    k = {"first": 0, "worst": order[0], "best": order[-1],
         "median": order[len(order) // 2]}[pick]
    ep = eps[k]
    ep.update(name=Path(run).resolve().name, mean=lengths.mean(), tries=len(eps),
              steps=exp.steps, max_steps=exp.cfg.max_steps, dt=exp.env.dt,
              fmax=exp.cfg.force_max, end=failure_reason(ep["states"][-1]),
              failed=abs(ep["states"][-1][2]) > TH_LIM or abs(ep["states"][-1][0]) > X_LIM)
    return ep


def build(ax, strip, ep, t_max):
    """Draw one episode's static parts; return a function that draws frame i."""
    ax.set_xlim(-X_LIM - 0.5, X_LIM + 0.5)
    ax.set_ylim(-0.45, 1.65)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-X_LIM, X_LIM], [0, 0], color=GREY, lw=1.5, zorder=0)
    for x in (-X_LIM, X_LIM):
        ax.plot([x, x], [-0.1, 0.1], color=GREY, lw=1.5)
    ax.set_title(f"{ep['name']}, after {ep['steps']:,} training steps", fontsize=10, color=INK)
    cart = plt.Rectangle((0, 0), 0.5, 0.22, color=INK)
    ax.add_patch(cart)
    pole, = ax.plot([], [], color=RED, lw=5, solid_capstyle="round")
    arrow = ax.quiver([0], [-0.2], [0], [0], color=BLUE, angles="xy", scale_units="xy",
                      scale=1, width=0.012)
    label = ax.text(0, 1.42, "", ha="center", fontsize=10, color=INK)

    t = np.arange(ep["n"]) * ep["dt"]
    strip.set_xlim(0, t_max)
    strip.set_ylim(-1.1, 1.1)
    strip.axhline(0, color=GREY, lw=0.6)
    strip.set_yticks([-1, 0, 1])
    strip.set_yticklabels(["left", "0", "right"], fontsize=8)
    strip.tick_params(labelsize=8, length=2)
    strip.set_xlabel("time (s)", fontsize=8)
    for side in ("top", "right"):
        strip.spines[side].set_visible(False)
    f_line, = strip.plot([], [], color=BLUE, lw=1.4, label="force")
    a_line, = strip.plot([], [], color=RED, lw=1.4, ls="--", label="pole angle")
    strip.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8,
                 frameon=False)
    force = ep["force"] / ep["fmax"]
    angle = ep["states"][:-1, 2] / TH_LIM

    def draw(i):
        over = i >= ep["n"]
        j = min(i, ep["n"])
        x, _, th, _ = ep["states"][j]
        cart.set_xy((x - 0.25, 0))
        pole.set_data([x, x + POLE * np.sin(th)], [0.22, 0.22 + POLE * np.cos(th)])
        f = 0.0 if over else force[j]
        arrow.set_offsets([[x, -0.2]])
        arrow.set_UVC([f], [0])
        label.set_text(f"{ep['end']} at {ep['n'] * ep['dt']:.1f} s" if over
                       else f"{j * ep['dt']:.1f} s")
        label.set_color(RED if over and ep["failed"] else INK)
        f_line.set_data(t[:j], force[:j])
        a_line.set_data(t[:j], angle[:j])
    return draw


def render(episodes, out, fps=25, slow=None, hold=1.5):
    """Frames are every `stride` control steps, so that playback is real time / slow."""
    dt = episodes[0]["dt"]
    longest = max(ep["n"] for ep in episodes)
    if slow is None:            # stretch very short episodes to about 3 s of video
        slow = max(1.0, round(3.0 / (longest * dt)))
    stride = max(1, round(1 / (fps * dt * slow)))
    fps = 1 / (stride * dt * slow)
    n = len(episodes)
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 3.9), dpi=90, squeeze=False,
                             gridspec_kw={"height_ratios": [2.1, 1]})
    draws = [build(axes[0, k], axes[1, k], ep, longest * dt) for k, ep in enumerate(episodes)]
    if slow > 1:
        fig.text(0.99, 0.985, f"slowed {slow:g}x", ha="right", va="top", fontsize=8, color=GREY)
    fig.tight_layout()
    frames = list(range(0, longest, stride)) + [longest] * int(hold * fps)

    def update(i):
        for d in draws:
            d(i)
        return []
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".mp4":
        if not FFMpegWriter.isAvailable():
            sys.exit("mp4 output needs ffmpeg on the PATH; use a .gif name instead")
        writer = FFMpegWriter(fps=fps)
    else:
        writer = PillowWriter(fps=fps)
    anim.save(out, writer=writer)
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run names, quoted wildcards or paths")
    ap.add_argument("--all", action="store_true", help="every run in results/runs")
    ap.add_argument("--list", action="store_true", help="print every run's scores and stop")
    ap.add_argument("--compare", action="store_true", help="before and after training, side by side")
    ap.add_argument("--together", action="store_true", help="all named runs in one video (up to 4)")
    ap.add_argument("--at", type=int, help="training step to show; nearest checkpoint is used "
                                           "(default: end of training)")
    ap.add_argument("--pick", choices=["median", "worst", "best", "first"], default="median",
                    help="which attempt to show (default: median, the typical one)")
    ap.add_argument("--tries", type=int, default=20, help="attempts to choose from")
    ap.add_argument("--seed", type=int, default=1, help="seed of the test attempts")
    ap.add_argument("--slow", type=float, help="2 = half speed; default: real time, "
                    "except that falls within 3 s are slowed down")
    ap.add_argument("--mp4", action="store_true", help="write .mp4 (needs ffmpeg), not .gif")
    a = ap.parse_args()
    if a.list:
        list_runs()
        sys.exit()
    if not a.runs and not a.all:
        ap.error("name at least one run, or use --all or --list")
    if a.compare and (a.together or a.at is not None):
        ap.error("--compare cannot be combined with --together or --at")
    runs = find_runs(["*"] if a.all else a.runs)
    if a.together and len(runs) > 4:
        ap.error(f"--together takes at most 4 runs; this matches {len(runs)}")

    for group in ([runs] if a.together else [[d] for d in runs]):
        eps = [rollout(d, at, a.pick, a.tries, a.seed)
               for d in group for at in ([0, None] if a.compare else [a.at])]
        when = "compare" if a.compare else "end" if a.at is None else f"step{eps[0]['steps']}"
        name = "_vs_".join(d.resolve().name for d in group) + f"_{when}_{a.pick}"
        out = render(eps, VIDEOS / (name + (".mp4" if a.mp4 else ".gif")), slow=a.slow)
        print(f"wrote {out}", flush=True)
        for ep in eps:
            print(f"   {ep['name']} at {ep['steps']:,} steps: {ep['end']} after "
                  f"{ep['n'] * ep['dt']:.1f} s (mean of {ep['tries']}: "
                  f"{ep['mean'] * ep['dt']:.1f} s)", flush=True)
