"""Train one organoid and save the run.

    python scripts/train.py --name demo --seed 0
    python scripts/train.py --name shuffled --seed 0 --set modulator=yoked
"""
import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from organoid import Config                  # noqa: E402
from organoid.runs import train_run          # noqa: E402


def parse(items):
    out = {}
    for item in items:
        k, v = item.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="folder created under results/runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150_000, help="training length in 20 ms steps")
    ap.add_argument("--checkpoints", type=int, default=10)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any field of organoid/config.py")
    a = ap.parse_args()
    cfg = Config(seed=a.seed).but(**parse(a.set))
    train_run(cfg, ROOT / "results" / "runs" / a.name, a.steps, a.checkpoints)
