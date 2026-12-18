"""Pictures and videos of the connections a trained organoid ends up with.

    python scripts/connectivity.py record      # replay four runs, saving weights often (minutes)
    python scripts/connectivity.py figures     # needs every run in results/runs
    python scripts/connectivity.py videos      # needs 'record' first

Figures go to paper/figures, videos to docs/media.

"Push" of a neuron: its mean synaptic weight onto the motor neurons that push the cart right, minus
its mean weight onto those that push left. Only direct, one-synapse paths are counted.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                            # noqa: E402
import numpy as np                                                         # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter               # noqa: E402
from matplotlib.collections import LineCollection                          # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid.config import Config                                         # noqa: E402
from organoid.experiment import Experiment                                 # noqa: E402
from organoid.runs import checkpoints, load_run                            # noqa: E402

RUNS, FIGS = ROOT / "results" / "runs", ROOT / "paper" / "figures"
MEDIA, TRACES = ROOT / "docs" / "media", ROOT / "results" / "weights"
INK, GREY, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
PUSH = LinearSegmentedColormap.from_list("push", [BLUE, "#d4d4d4", ORANGE])
WEIGHT = LinearSegmentedColormap.from_list("weight", ["#ffffff", "#9cc4f2", BLUE, "#0b2f5c"])
PAIRS = {"mixed": ("feedback_s16", "yoked_s16"), "segregated": ("seg_stim_s10", "seg_stim_yoked_s10")}
TITLES = {"mixed": "Undivided tissue, broadcast feedback", "segregated": "Divided tissue, feedback by stimulation"}
VARS = ["cart position", "cart velocity", "pole angle", "pole angular velocity"]
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.linewidth": 0.8, "pdf.fonttype": 42})


def record(name, every=2500):
    """Repeat a saved run step for step, keeping the weights between episodes.

    Saving draws no random numbers, so the replay must end at exactly the saved weights.
    """
    saved = load_run(RUNS / name)
    cfg = Config(**json.loads((RUNS / name / "config.json").read_text()))
    ne, total, n_ckpt = cfg.n_exc, 150_000, len(checkpoints(RUNS / name)) - 1
    exp = Experiment(cfg)
    W, steps = [exp.tissue.W[:, :ne].copy()], [0]
    for k in range(n_ckpt + 1):
        while exp.steps < total * k / n_ckpt:
            exp.episode(learn=True)
            if exp.steps >= steps[-1] + every:
                W.append(exp.tissue.W[:, :ne].copy()); steps.append(exp.steps)
        exp.evaluate(40)                          # as in the original run: it consumes randomness
    W.append(exp.tissue.W[:, :ne].copy()); steps.append(exp.steps)
    gap = float(np.abs(W[-1] - saved.tissue.W[:, :ne]).max())
    TRACES.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(TRACES / f"{name}.npz", W=np.array(W, dtype=np.float16), steps=steps,
                        history=np.array(exp.history))
    return name, len(W), gap


class Wiring:
    """The fixed wiring of one run, and the order in which its neurons are drawn."""

    def __init__(self, exp):
        c = exp.cfg
        self.R, self.L = exp.readout.right, exp.readout.left
        self.pos, self.ne = exp.stim.pos, c.n_exc
        self.sites = exp.stim.sites
        first = c.n_feedback if c.layout == "segregated" else 0
        self.senders = np.arange(first, first + c.n_sensory) if first else np.arange(c.n_exc)
        self.Win = exp.stim.Win[: exp.stim.n_electrodes, : c.n_exc]
        # Lean preference: do a neuron's electrodes respond to a pole going left (-) or right (+)?
        # It depends only on the electrodes, which never change, not on what was learned.
        centre = np.tile(exp.stim.centers, 4)
        pole = np.repeat([0, 0, 1, 1], len(exp.stim.centers))
        self.lean = (centre * pole) @ self.Win / np.maximum(self.Win.sum(0), 1e-9)
        self.order = self.senders[np.argsort(self.lean[self.senders])]
        self.rows = np.concatenate([self.L, self.R])

    def matrix(self, W):
        return W[np.ix_(self.rows, self.order)]

    def push(self, W):
        return (W[self.R].mean(0) - W[self.L].mean(0))[: self.ne]

    def pathway(self, W):
        """Mean push of the neurons each electrode drives, weighted by how strongly it drives them."""
        p = self.push(W)
        return (self.Win @ p / self.Win.sum(1)).reshape(4, -1)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_matrix(ax, M, half):
    im = ax.imshow(M, cmap=WEIGHT, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.axhline(half - 0.5, color=INK, lw=0.8)
    ax.set_xticks([]); ax.set_yticks([half / 2, 1.5 * half])
    ax.set_yticklabels(["left", "right"], color=INK)
    ax.tick_params(length=0)
    return im


def fig_matrix():
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 5.0))
    for row, (kind, (good, bad)) in zip(axes, PAIRS.items()):
        for ax, name, at, title in ((row[0], good, 0, "before training"), (row[1], good, None, "after training"),
                                    (row[2], bad, None, "after shuffled feedback")):
            e = load_run(RUNS / name, at)
            w = Wiring(e)
            im = draw_matrix(ax, w.matrix(e.tissue.W), len(w.L))
            ax.set_title(title, fontsize=8.5, color=INK)
        row[0].set_ylabel(TITLES[kind].replace(", ", ",\n") + "\n\nonto motor neurons pushing")
        row[1].set_xlabel("from neurons sensing the pole going left  →  right")
    fig.tight_layout()
    fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02, label="synaptic weight (mV)")
    save(fig, "connectivity_matrix")


def fig_pathways():
    """Every seed: which way does each electrode's input end up pushing the cart?"""
    fig, axes = plt.subplots(2, 4, figsize=(6.8, 4.0), sharex=True, sharey="row")
    out = {}
    for row, kind, good, bad in ((axes[0], "mixed", "feedback", "yoked"),
                                 (axes[1], "segregated", "seg_stim", "seg_stim_yoked")):
        for cond, col in ((bad, GREY), (good, BLUE)):
            P = []
            for s in range(10, 22):
                e = load_run(RUNS / f"{cond}_s{s}")
                P.append(Wiring(e).pathway(e.tissue.W))
            P = np.array(P)
            x = np.linspace(-1, 1, P.shape[2])
            out[cond] = P @ x / (x @ x)                 # slope for each seed and variable
            for v, ax in enumerate(row):
                ax.plot(x, P[:, v].T, color=col, lw=0.7, alpha=0.3)
                ax.plot(x, P[:, v].mean(0), color=col, lw=2.2, marker="o", ms=3.5,
                        label="trained" if cond == good else "shuffled feedback")
        for v, ax in enumerate(row):
            ax.axhline(0, color=GREY, lw=0.6)
            ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_xticks([-1, 1])
        row[0].set_ylabel(TITLES[kind].split(",")[0] + "\npush left  ←  →  right (mV)")
    for v, ax in enumerate(axes[0]):
        ax.set_title(VARS[v], fontsize=8.5, color=INK)
    for ax in axes[1]:
        ax.set_xticklabels(["left", "right"])
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.supxlabel("electrode signals that the cart or pole is to the left or right, or moving that way", fontsize=8.5, color=INK, y=0.03)
    fig.tight_layout()
    save(fig, "connectivity_pathways")
    for c, sl in out.items():
        print(f"{c:15s} slopes", {VARS[v]: f"{sl[:, v].mean():+.3f} ({(sl[:, v] > 0).sum()}/12 positive)" for v in range(4)})


class Map:
    """Neurons where they sit on the electrode array, with their strongest synapses onto motor neurons."""

    def __init__(self, ax, w, final, scale, top=250):
        self.w = w
        M = final[np.ix_(w.rows, w.senders)]
        post, pre = np.unravel_index(np.argsort(M, axis=None)[-top:], M.shape)
        self.post, self.pre = w.rows[post], w.senders[pre]
        right = np.isin(self.post, w.R)
        self.rgb = np.where(right[:, None], matplotlib.colors.to_rgb(ORANGE), matplotlib.colors.to_rgb(BLUE))
        self.lines = LineCollection(np.stack([w.pos[self.pre], w.pos[self.post]], 1), linewidths=0.6, zorder=1)
        ax.add_collection(self.lines)
        p = w.pos[w.senders]
        others = np.setdiff1d(w.rows, w.senders)
        if len(others):
            col = np.where(np.isin(others, w.R), ORANGE, BLUE)
            ax.scatter(*w.pos[others].T, marker="^", s=12, c=col, lw=0, alpha=0.55, zorder=2)
        self.dots = ax.scatter(*p.T, s=20, c=np.zeros(len(p)), cmap=PUSH, norm=Normalize(-scale, scale),
                               edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_xlim(-.02, 1.02); ax.set_ylim(-.02, 1.02); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])

    def update(self, W):
        a = np.clip(W[self.post, self.pre] - 0.3, 0, 1) * 0.8
        self.lines.set_color(np.c_[self.rgb, a])
        self.dots.set_array(self.w.push(W)[self.w.senders])


def fig_map():
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.7))
    for row, (kind, (good, bad)) in zip(axes, PAIRS.items()):
        scale = 0.5 if kind == "mixed" else 0.8
        fin = {n: load_run(RUNS / n).tissue.W for n in (good, bad)}
        for ax, name, at, title in ((row[0], good, 0, "before training"), (row[1], good, None, "after training"),
                                    (row[2], bad, None, "after shuffled feedback")):
            e = load_run(RUNS / name, at)
            m = Map(ax, Wiring(e), fin[name], scale)
            m.update(e.tissue.W)
            ax.set_title(title, fontsize=8.5, color=INK)
        row[0].set_ylabel(TITLES[kind].replace(", ", ",\n"), color=INK, fontsize=7.5)
        cb = fig.colorbar(m.dots, ax=row, shrink=0.8, pad=0.02, ticks=[-scale, 0, scale])
        cb.ax.set_yticklabels(["pushes left", "neither", "pushes right"])
    save(fig, "connectivity_map")


def video(kind):
    pair = PAIRS[kind]
    data = [np.load(TRACES / f"{n}.npz") for n in pair]
    Ws = [d["W"].astype(np.float32) for d in data]
    wire = [Wiring(load_run(RUNS / n, 0)) for n in pair]
    n = min(len(w) for w in Ws)
    scale = 0.5 if kind == "mixed" else 0.8
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 6.6), gridspec_kw={"height_ratios": [1.75, 1]})
    fig.subplots_adjust(left=.1, right=.97, top=.87, bottom=.1, hspace=.12, wspace=.12)
    maps, ims, score = [], [], []
    for j, title in enumerate(("real feedback", "shuffled feedback")):
        maps.append(Map(axes[0, j], wire[j], Ws[j][-1], scale))
        axes[0, j].set_title(title, fontsize=10, color=INK)
        ims.append(draw_matrix(axes[1, j], wire[j].matrix(Ws[j][0]), len(wire[j].L)))
        score.append(axes[1, j].text(0.5, -0.2, "", transform=axes[1, j].transAxes, ha="center", color=INK))
        axes[1, j].set_xlabel("from neurons sensing pole going left → right", fontsize=7.5, labelpad=2)
    axes[1, 1].set_yticks([])
    axes[1, 0].set_ylabel("onto neurons pushing")
    axes[0, 0].set_ylabel("blue pushes left, orange pushes right")
    head = fig.suptitle("", fontsize=10.5, color=INK, y=.965)

    def recent(d, step):
        ends = np.cumsum(d["history"])
        k = np.searchsorted(ends, step, side="right")
        return d["history"][max(0, k - 50):k].mean() if k else None

    def frame(i):
        i = min(i, n - 1)
        for j in (0, 1):
            maps[j].update(Ws[j][i]); ims[j].set_data(wire[j].matrix(Ws[j][i]))
            r = recent(data[j], data[j]["steps"][i])
            score[j].set_text("" if r is None else f"training attempts last {r * 0.02:.1f} s")
        head.set_text(f"{TITLES[kind]}\nafter {data[0]['steps'][i] * 0.02 / 60:.0f} min of simulated training")
        return []
    out = MEDIA / f"connectivity_{kind}.gif"
    FuncAnimation(fig, frame, frames=n + 12).save(out, writer=PillowWriter(fps=8), dpi=90)
    plt.close(fig)
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB, {n} snapshots")


if __name__ == "__main__":
    what = sys.argv[1:] or ["figures", "videos"]
    if "record" in what:
        with Pool(4) as p:
            for name, n, gap in p.imap(record, [r for pair in PAIRS.values() for r in pair], chunksize=1):
                print(f"{name}: {n} snapshots, largest difference from the saved run {gap:.2g} mV", flush=True)
    if "figures" in what:
        fig_matrix(); fig_map(); fig_pathways()
    if "videos" in what:
        for k in PAIRS:
            video(k)
