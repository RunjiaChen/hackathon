"""Score a prediction CSV against a truth CSV.

  python scripts/score.py runs/p0_ridge/oof.csv data/train_truth.csv
  python scripts/score.py runs/p1_tfidf_word_ridge/submission.csv data/test_llm_truth.csv

Both files need `id` and the two targets (short `valence`/`arousal` or the long competition names).
If the truth file has `source` / `n_words`, the error is also broken down by them.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vapred.evaluation import Scorer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("predictions")
ap.add_argument("truth")
args = ap.parse_args()
print(Scorer().score(args.predictions, args.truth).summary())
