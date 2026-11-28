"""Fit a named experiment on all training rows, predict the test set, save model + submission.

  python scripts/fit_predict.py p0_lgbm

Writes runs/<name>/model.joblib and runs/<name>/submission.csv (y_test_zero.csv format).
If data/test_llm_truth.csv exists it also prints how close the model is to the LLM on the test
set. That number is for the final comparison only: don't pick models or settings by it.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vapred import registry  # noqa: E402
from vapred.data import load  # noqa: E402
from vapred.evaluation import Scorer  # noqa: E402
from vapred.predictor import to_submission  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--train", default="data/train.parquet")
ap.add_argument("--test", default="data/test.parquet")
ap.add_argument("--llm-truth", default="data/test_llm_truth.csv")
ap.add_argument("--runs", default="runs")
args = ap.parse_args()

out = Path(args.runs) / args.name
predictor = registry.get(args.name)().fit(load(args.train))
predictor.save(out / "model.joblib")
pred = predictor.predict(load(args.test))
to_submission(pred, out / "submission.csv")
print(f"wrote {out / 'submission.csv'} ({len(pred):,} rows) and {out / 'model.joblib'}")
if Path(args.llm_truth).exists():
    print("\nagreement with the LLM's test labels (final comparison only):")
    print(Scorer().score(pred, args.llm_truth).summary())
