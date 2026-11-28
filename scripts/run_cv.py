"""Cross-validate a named experiment from vapred/registry.py.

  python scripts/run_cv.py p0_ridge                     # all 5 folds -> full OOF file
  python scripts/run_cv.py p0_lgbm --folds 0            # one fold only: quick estimate
  python scripts/run_cv.py p1_tfidf_word_ridge --sample 100000   # ~100k rows, for iterating

Writes runs/<name>[_sample<N>]/oof.csv and report.json, and appends a row to runs/leaderboard.csv.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vapred import registry  # noqa: E402
from vapred.columns import ID, TARGETS  # noqa: E402
from vapred.data import load  # noqa: E402
from vapred.evaluation import Scorer, append_leaderboard, cross_validate, save_report  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--data", default="data/train.parquet")
ap.add_argument("--folds", type=int, nargs="*", default=None, help="folds to hold out (default all)")
ap.add_argument("--sample", type=int, default=None, help="approx. number of rows to use")
ap.add_argument("--runs", default="runs")
args = ap.parse_args()

factory = registry.get(args.name)
df = load(args.data, sample=args.sample)
tag = args.name + (f"_sample{args.sample}" if args.sample else "")
out = Path(args.runs) / tag
out.mkdir(parents=True, exist_ok=True)
print(f"{tag}: {factory().name}\n{len(df):,} rows", flush=True)

t0 = time.time()
oof = cross_validate(factory, df, folds=args.folds)
oof.to_csv(out / "oof.csv", index=False)

truth = df[[ID, *TARGETS, "source", "n_words", "fold"]]
report = Scorer().score(oof, truth)
print(report.summary())
save_report(out / "report.json", report)
append_leaderboard(Path(args.runs) / "leaderboard.csv", tag, report,
                   phase=factory().phase, folds="all" if args.folds is None else args.folds,
                   seconds=round(time.time() - t0))
