"""Score a stacking combiner over experiments that already have OOF files (no refitting).

  python scripts/stack.py p0_lgbm p1_tfidf_word_ridge p1_tfidf_char_ridge

Each name must have runs/<name>/oof.csv covering all folds. Prints the stack's honest score
(combiner fitted on 4 folds' OOF predictions, applied to the 5th) and the combiner weights.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vapred.columns import TARGETS  # noqa: E402
from vapred.ensemble import cv_combiner  # noqa: E402
from vapred.evaluation import Scorer, append_leaderboard  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--truth", default="data/train_truth.csv")
ap.add_argument("--runs", default="runs")
ap.add_argument("--alpha", type=float, default=1.0)
args = ap.parse_args()

truth = pd.read_csv(args.truth)
oofs = [pd.read_csv(Path(args.runs) / n / "oof.csv") for n in args.names]
for n, o in zip(args.names, oofs):
    if len(o) != len(truth):
        sys.exit(f"{n}: OOF has {len(o):,} rows, truth {len(truth):,}. Run it on all folds first.")
    print(f"{n:40s} alone: {Scorer(group_by=()).score(o, truth).score:.4f}")

stack = cv_combiner(oofs, truth, alpha=args.alpha)
report = Scorer().score(stack, truth)
print("\nstack:\n" + report.summary())
name = "stack(" + "+".join(args.names) + ")"
append_leaderboard(Path(args.runs) / "leaderboard.csv", name, report, phase="ens", folds="all")
