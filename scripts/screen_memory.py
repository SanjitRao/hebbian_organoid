"""How long does UNTRAINED tissue remember which of two pulses came last? No learning involved.

    python scripts/screen_memory.py              # writes results/memory_screen.csv
    python scripts/screen_memory.py "as it is"   # only the named tissues, to memory_screen_partial.csv

Each trial is pulse A then B, or B then A, then silence. A ridge decoder is cross-validated on the
spike counts of all excitatory neurons in 60 ms windows starting after each silence. Seeds 100-102.
This says what the tissue holds, not whether training will learn to use it.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid import Config, Experiment       # noqa: E402
from organoid.tasks import SETTINGS           # noqa: E402

DELAYS_MS = [0, 40, 100, 200, 400]
TRIALS, FOLDS = 1200, 6
TISSUES = {
    "as it is": {},
    "slow synapses 20%": dict(nmda_frac=0.2),
    "slow synapses 30%": dict(nmda_frac=0.3),
    "slow synapses 50%": dict(nmda_frac=0.5),
    "varied membranes": dict(hetero_sd=0.4),
    "slow adaptation, weak": dict(slow_adapt_frac=0.5, b_slow=0.05),
    "slow adaptation": dict(slow_adapt_frac=0.5, b_slow=0.15),
    "slow adaptation, strong": dict(slow_adapt_frac=0.5, b_slow=0.5),
    "varied + slow adaptation": dict(hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.15),
    "varied + slow adaptation, strong": dict(hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.5),
    "all, 30%": dict(nmda_frac=0.3, hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.5),
    # second round: electrode-evoked input is also partly slow
    "slow synapses 20%, also from electrodes": dict(nmda_frac=0.2, nmda_stim=True),
    "slow synapses 30%, also from electrodes": dict(nmda_frac=0.3, nmda_stim=True),
    "slow synapses 50%, also from electrodes": dict(nmda_frac=0.5, nmda_stim=True),
    "all, 30%, also from electrodes": dict(nmda_frac=0.3, nmda_stim=True, hetero_sd=0.4,
                                              slow_adapt_frac=0.5, b_slow=0.5),
}


def decode(X, y):
    """Cross-validated accuracy of a ridge classifier; its strength is picked inside each fold."""
    fold, ok = np.arange(len(y)) % FOLDS, []
    def fit(Xt, yt, lam):
        m, s = Xt.mean(0), Xt.std(0) + 1e-6
        Z = (Xt - m) / s
        a = np.linalg.solve(Z @ Z.T + lam * np.eye(len(Z)), yt - yt.mean())
        return lambda Q: ((Q - m) / s) @ (Z.T @ a) + yt.mean()
    for k in range(FOLDS):
        tr, te = np.where(fold != k)[0], fold == k
        half = np.arange(len(tr)) % 4 == 0
        best = max((300.0, 3000.0, 30000.0), key=lambda l: np.mean(
            (fit(X[tr[~half]], y[tr[~half]], l)(X[tr[half]]) > 0) == (y[tr[half]] > 0)))
        ok += list((fit(X[tr], y[tr], best)(X[te]) > 0) == (y[te] > 0))
    return float(np.mean(ok))


def screen(change, seed):
    e = Experiment(Config(task="pulse_order", seed=seed).but(**{**SETTINGS["pulse_order"], **change}))
    t, Win, rng = e.tissue, e.stim.Win, np.random.default_rng(seed)
    off, on = -1.0, 1.0
    y = rng.permutation(np.arange(TRIALS) % 2) * 2.0 - 1
    counts, spikes, ms = np.zeros((len(DELAYS_MS), TRIALS, t.ne)), 0.0, 0
    for i in range(TRIALS):
        a, b = ([on, off], [off, on]) if y[i] > 0 else ([off, on], [on, off])
        t.reset_state(e.rng)
        for s, n in ((None, 200), (a, 60), (None, 40), (b, 60)):
            t.run(e.stim.stim(e.env.scale * np.array(s if s else [off, off])), Win, n, False)
        r = t.run(e.stim.stim(e.env.scale * np.array([off, off])), Win, DELAYS_MS[-1] + 60, False)[:, :t.ne]
        for j, d in enumerate(DELAYS_MS):
            counts[j, i] = r[d: d + 60].sum(0)
        spikes, ms = spikes + r.sum(), ms + len(r)
    return [decode(c, y) for c in counts], 1000 * spikes / ms / t.ne


if __name__ == "__main__":
    names = [n for n in TISSUES if len(sys.argv) < 2 or any(a == n for a in sys.argv[1:])]
    out = "memory_screen.csv" if len(sys.argv) < 2 else "memory_screen_partial.csv"
    with open(ROOT / "results" / out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tissue", "seed", *[f"acc_{d}ms" for d in DELAYS_MS], "rate_hz"])
        for name in names:
            change = TISSUES[name]
            rows = []
            for seed in (100, 101, 102):
                acc, rate = screen(change, seed)
                rows.append(acc + [rate]); w.writerow([name, seed, *np.round(rows[-1], 3)]); f.flush()
            print(f"{name:34}", np.mean(rows, 0).round(3), flush=True)
