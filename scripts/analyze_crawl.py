"""Statistics, table and figure for the "crawl" changes, from results/crawl/confirm.

    python scripts/analyze_crawl.py

Confirmation seeds 22-33 only (the tuning seeds chose the changes). Exact paired sign-flip tests over
seeds on the final score, Holm-adjusted within each family:
    cart drift     drift, memory and both against unchanged; both against its shuffled-feedback control
    memory         memory against unchanged; memory against its shuffled-feedback control
Secondary measures (cart-velocity slope, rail endings, accuracy at each silence) are reported with
unadjusted p values and are labelled as such.
Writes results/crawl_summary.json, docs/crawl_table.md and paper/figures/crawl.{png,pdf}.
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from analyze import BLUE, GREY, GRID, INK, ORANGE, ROOT, holm, save, sign_flip_p

RUNS = ROOT / "results" / "crawl" / "confirm"
SEEDS = range(22, 34)
CART = ["unchanged", "drift", "memory", "both", "both_yoked"]
PULSE = ["unchanged", "memory", "memory_yoked"]
LABEL = {"unchanged": "Unchanged", "drift": "Drift change", "memory": "Memory change", "both": "Both changes",
         "both_yoked": "Both, shuffled feedback", "memory_yoked": "Memory, shuffled feedback"}


def load(task, cond):
    out = {}
    for s in SEEDS:
        d = RUNS / task / f"{cond}_s{s}"
        if (d / "DONE").exists():
            with open(d / "evals.csv") as f:
                r = list(csv.DictReader(f))[-1]
            out[s] = dict(score=float(r["mean"]), rate=float(r["exc_rate_hz"]),
                          **json.loads((d / "extra.json").read_text()))
    return out


def paired(a, b, key):
    s = sorted(set(a) & set(b))
    d = np.array([key(a[i]) - key(b[i]) for i in s])
    return dict(n=len(s), diff=float(d.mean()), wins=int((d > 0).sum()), p=sign_flip_p(d))


def main():
    cart = {c: load("cartpole", c) for c in CART}
    pulse = {c: load("pulse_order_long", c) for c in PULSE}
    score = lambda r: r["score"]
    out = dict(cartpole={}, pulse_order_long={}, tests={})

    for c, runs in cart.items():
        out["cartpole"][c] = dict(
            n=len(runs), score=float(np.mean([r["score"] for r in runs.values()])),
            rate=float(np.mean([r["rate"] for r in runs.values()])),
            **{k: float(np.mean([r[k] for r in runs.values()])) for k in ("full", "rail", "pole")},
            slope={v: float(np.mean([r["slope"][v] for r in runs.values()])) for v in runs[SEEDS[0]]["slope"]})
    silences = list(pulse["unchanged"][SEEDS[0]]["accuracy_by_silence_ms"])
    for c, runs in pulse.items():
        out["pulse_order_long"][c] = dict(
            n=len(runs), score=float(np.mean([r["score"] for r in runs.values()])),
            rate=float(np.mean([r["rate"] for r in runs.values()])),
            accuracy_by_silence_ms={m: float(np.mean([r["accuracy_by_silence_ms"][m] for r in runs.values()]))
                                    for m in silences})

    families = {
        "cart drift": [("cartpole", a, b) for a, b in
                       (("drift", "unchanged"), ("memory", "unchanged"), ("both", "unchanged"), ("both", "both_yoked"))],
        "memory": [("pulse_order_long", a, b) for a, b in (("memory", "unchanged"), ("memory", "memory_yoked"))],
    }
    for fam, tests in families.items():
        res = [paired((cart if t == "cartpole" else pulse)[a], (cart if t == "cartpole" else pulse)[b], score)
               for t, a, b in tests]
        for (t, a, b), r, adj in zip(tests, res, holm([r["p"] for r in res])):
            out["tests"][f"{t}: {a} vs {b}"] = dict(r, family=fam, p_holm=float(adj))

    secondary = {}
    for c in ("drift", "both"):
        secondary[f"cart-velocity slope, {c} vs unchanged"] = paired(
            cart[c], cart["unchanged"], lambda r: r["slope"]["cart velocity"])
        secondary[f"rail endings, {c} vs unchanged"] = paired(cart[c], cart["unchanged"], lambda r: r["rail"])
    for m in silences:
        secondary[f"accuracy at {m} ms, memory vs unchanged"] = paired(
            pulse["memory"], pulse["unchanged"], lambda r, m=m: r["accuracy_by_silence_ms"][m])
    out["secondary_unadjusted"] = secondary
    (ROOT / "results" / "crawl_summary.json").write_text(json.dumps(out, indent=1))
    write_table(out, silences)
    figure(cart, pulse, silences)
    print(json.dumps(out["tests"], indent=1))


def write_table(out, silences):
    ms = lambda m: "during the pulse" if int(m) < 0 else f"{m} ms"
    L = ["# Crawl changes: confirmation on seeds 22-33", "",
         "Chosen on seeds 100-102 (`results/crawl_choice.json`): drift change = `gate=1, center_reward=0.005`; "
         "memory change = `hetero_sd=0.4, slow_adapt_frac=0.5, b_slow=0.5` (varied neurons).", "",
         "Version labels used from the walk round on: **Unchanged = v1** (the original organoid), **Both changes = v2** "
         "(the crawl model). On pulse order, v2 is the memory change, since the centre reward only acts on cart-pole.", "",
         "## Cart-pole", "",
         "| Condition | Steps balanced | Full episodes | Ended at rail | Cart-velocity slope (should be +) | Rate (Hz) |",
         "|---|---|---|---|---|---|"]
    for c, r in out["cartpole"].items():
        L.append(f"| {LABEL[c]} | {r['score']:.0f} | {r['full']:.0%} | {r['rail']:.0%} | "
                 f"{r['slope']['cart velocity']:+.2f} | {r['rate']:.1f} |")
    L += ["", "## Pulse order with long silences", "",
          "| Condition | Overall | " + " | ".join(ms(m) for m in silences) + " | Rate (Hz) |",
          "|---|---|" + "---|" * len(silences) + "---|"]
    for c, r in out["pulse_order_long"].items():
        L.append(f"| {LABEL[c]} | {r['score']:.3f} | " +
                 " | ".join(f"{r['accuracy_by_silence_ms'][m]:.2f}" for m in silences) + f" | {r['rate']:.1f} |")
    L += ["", "Caution: each episode first holds its opening frame for 100 ms. Only in the 200 ms trials is that frame "
          "already the first pulse, which then lasts 160 ms instead of 60, so accuracy at 200 ms is not a fair measure "
          "of memory.",
          "", "**Correction (walk round, seeds 34-45).** The trials were rerun with a silent first frame "
          "(`pulse_order_padded`; see [walk_table.md](walk_table.md)). The 200 ms advantage then disappears: v2, which "
          "includes the memory change, is level with v1 at 200 ms (+0.001, 5 of 12 seeds, p = 0.94), and its overall "
          "gain is not significant (+0.005, p = 0.56). Read the significant memory result below as better accuracy "
          "while the pulses touch (-60 and 0 ms), not as longer memory. In both rounds accuracy at 100 ms was "
          "slightly lower with the change."]
    L += ["", "## Tests on the final score (exact paired sign flip, Holm within family)", "",
          "| Family | Comparison | Mean difference | Seeds better | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for k, r in out["tests"].items():
        L.append(f"| {r['family']} | {k} | {r['diff']:+.3f} | {r['wins']}/{r['n']} | {r['p']:.3f} | {r['p_holm']:.3f} |")
    L += ["", "## Secondary measures (unadjusted)", "", "| Comparison | Mean difference | Seeds higher | p |",
          "|---|---|---|---|"]
    for k, r in out["secondary_unadjusted"].items():
        L.append(f"| {k} | {r['diff']:+.3f} | {r['wins']}/{r['n']} | {r['p']:.3f} |")
    (ROOT / "docs" / "crawl_table.md").write_text("\n".join(L) + "\n")


def figure(cart, pulse, silences):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    rng = np.random.default_rng(0)
    for ax, key, title in ((axes[0], lambda r: r["score"], "Cart-pole: steps balanced"),
                           (axes[1], lambda r: r["slope"]["cart velocity"], "Push per unit cart velocity")):
        for i, c in enumerate(CART):
            v = np.array([key(r) for r in cart[c].values()])
            col = GREY if "yoked" in c else BLUE
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=col, alpha=0.55, lw=0)
            ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=2)
        ax.set_xticks(range(len(CART)), ["Unchanged", "Drift\nchange", "Memory\nchange", "Both\nchanges",
                                         "Both,\nshuffled"], fontsize=7)
        ax.set_title(title, fontsize=9, color=INK)
    axes[1].axhline(0, color=GREY, lw=0.8, ls="--")
    axes[1].text(len(CART) - 0.5, 0.15, "correct sign above", fontsize=7, color=GREY, ha="right", va="bottom")
    x = [int(m) for m in silences]
    lab = ["during" if m < 0 else str(m) for m in x]
    for c, col in (("unchanged", GREY), ("memory", ORANGE), ("memory_yoked", "#b8b8b8")):
        acc = np.array([[r["accuracy_by_silence_ms"][m] for m in silences] for r in pulse[c].values()])
        mu, se = acc.mean(0), acc.std(0, ddof=1) / np.sqrt(len(acc))
        axes[2].errorbar(range(len(x)), mu, se, color=col, lw=2, marker="o", ms=4, capsize=2, label=LABEL[c])
    axes[2].axhline(0.5, color=GREY, lw=0.8, ls="--")
    axes[2].set_xticks(range(len(x)), lab)
    axes[2].set_xlabel("silence between the pulses (ms)", fontsize=8)
    axes[2].set_title("Pulse order: share correct", fontsize=9, color=INK)
    axes[2].legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7.5)
    fig.tight_layout()
    save(fig, "crawl")


if __name__ == "__main__":
    main()
