"""Run the best model (S3: EnsembleModel of HandcraftedModel + EmbeddingModel, weighting="feature") on a file.

    python -I scripts/infer.py <input.csv> [--train vapred/data/x_train_final.csv] [--num-row N]
                               [--output predictions.csv] [--w2v runs/w2v] [--nrc ~/Desktop/hackathon/nrc_vad]

<input.csv> must have the provided format (id, clean_text, source and the organisers' feature columns),
e.g. x_test_final.csv. The output has the submission format: id, valence_chunks_weighted_mean,
arousal_chunks_weighted_mean.

The model is label-free but still "trains": it measures each feature's mean/sd and the distribution of the
combined score on the training rows, read with
    pd.read_csv(train, nrows=num_row, usecols=...)
--num-row omitted = all training rows, which reproduces submission_w2v_short_s3.csv exactly. With a smaller
num_row the statistics come from those rows only, so predictions shift. Note that the training CSV is sorted
by source: its first ~217k rows are all `assemblee`.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import EmbeddingModel, EnsembleModel, HandcraftedModel, WordEmbedding  # noqa: E402

OUT_COLS = {0: "valence_chunks_weighted_mean", 1: "arousal_chunks_weighted_mean"}


def best_model(w2v_dir, nrc_dir) -> EnsembleModel:
    emb = EmbeddingModel(WordEmbedding.load(w2v_dir, nrc_dir))
    return EnsembleModel([HandcraftedModel(), emb], weighting="feature")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="CSV in the provided format to score (e.g. x_test_final.csv)")
    ap.add_argument("--train", default=str(ROOT / "vapred/data/x_train_final.csv"), help="training CSV")
    ap.add_argument("--num-row", type=int, default=None, help="training rows to read (default: all)")
    ap.add_argument("--input-num-row", type=int, default=None, help="rows of the input file to score (default: all)")
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--w2v", default=str(ROOT / "runs/w2v"), help="folder with w2v_en.model / w2v_fr.model")
    ap.add_argument("--nrc", default=str(Path.home() / "Desktop/hackathon/nrc_vad"), help="NRC VAD lexicon folder")
    a = ap.parse_args()

    t0 = time.time()
    model = best_model(a.w2v, a.nrc)
    header = set(pd.read_csv(a.train, nrows=0).columns)
    cols = sorted((set(model.requires) | {"id", "source", "clean_text", "exclamation_present"}) & header)

    num_row = a.num_row
    train = pd.read_csv(a.train, nrows=num_row, usecols=cols)
    sources = train["source"].value_counts().to_dict()
    print(f"training rows: {len(train):,} {sources}")
    if len(sources) < 4:
        print("WARNING: training rows cover only some sources; the training CSV is sorted by source, so a small "
              "--num-row gives a one-chamber model. Use all rows to reproduce the best submission.")
    model.train(model.featurize(train))
    del train

    data = pd.read_csv(a.input, nrows=a.input_num_row, usecols=lambda c: c in set(cols))
    pred = model.predict(model.featurize(data))
    out = pd.DataFrame({"id": data["id"], OUT_COLS[0]: pred[:, 0], OUT_COLS[1]: pred[:, 1]})
    out.to_csv(a.output, index=False)
    print(f"wrote {a.output}: {len(out):,} rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
