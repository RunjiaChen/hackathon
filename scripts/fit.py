"""One-time: fit the best model and save it for inference (scripts/infer.py never trains).

    python -I scripts/fit.py [--train vapred/data/x_train_final.csv] [--num-row N]
                             [--w2v runs/w2v] [--nrc ~/Desktop/hackathon/nrc_vad] [--output runs/best_model.pkl]

Best model = EnsembleModel([HandcraftedModel(), EmbeddingModel(...)], weighting="feature") (S3, leaderboard
0.44 / 0.44). It is label-free: "fitting" only measures each feature's mean/sd and the distribution of the
combined score on the training rows, read with pd.read_csv(train, nrows=num_row, usecols=...).
--num-row omitted = all rows (reproduces the submitted S3 exactly). The training CSV is sorted by source:
its first ~217k rows are all `assemblee`.
The saved file contains everything inference needs (statistics, word2vec vectors, word-score tables), so
infer.py needs neither the NRC lexicon nor the word2vec folder.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import EmbeddingModel, EnsembleModel, HandcraftedModel, WordEmbedding  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(ROOT / "vapred/data/x_train_final.csv"))
    ap.add_argument("--num-row", type=int, default=None, help="training rows to read (default: all)")
    ap.add_argument("--w2v", default=str(ROOT / "runs/w2v"))
    ap.add_argument("--nrc", default=str(Path.home() / "Desktop/hackathon/nrc_vad"))
    ap.add_argument("--output", default=str(ROOT / "runs/best_model.pkl"))
    a = ap.parse_args()

    t0 = time.time()
    model = EnsembleModel([HandcraftedModel(), EmbeddingModel(WordEmbedding.load(a.w2v, a.nrc))], weighting="feature")
    header = set(pd.read_csv(a.train, nrows=0).columns)
    cols = sorted((set(model.requires) | {"id", "source", "clean_text", "exclamation_present"}) & header)
    num_row = a.num_row
    train = pd.read_csv(a.train, nrows=num_row, usecols=cols)
    sources = train["source"].value_counts().to_dict()
    print(f"training rows: {len(train):,} {sources}")
    if len(sources) < 4:
        print("WARNING: only some sources present (the CSV is sorted by source); use all rows for the best model.")
    model.train(model.featurize(train))
    model.save_fitted(a.output)
    print(f"saved {a.output} ({Path(a.output).stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
