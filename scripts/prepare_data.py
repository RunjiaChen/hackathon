"""One-off: raw CSVs + LLM labels -> parquet files and truth CSVs. Run on the cluster.

Streams the 2 GB training CSV in chunks (never loads it whole), joins the LLM labels on id,
adds `lang`, `n_words` and `fold`, stores floats as float32.

Outputs in --out-dir (default data/):
  train.parquet          provided columns + valence, arousal, lang, n_words, fold
  test.parquet           provided columns + lang, n_words
  train_truth.csv        id, valence, arousal, source, n_words, fold  (truth for OOF scoring)
  test_llm_truth.csv     same for the LLM's test labels, if --test-labels is given.
                         Only for measuring the LLM and the final comparison: never train or tune on it.

Example (from ~/hackathon on the cluster):
  python scripts/prepare_data.py --x-train data/x_train_final.csv --labels out/labels_train.csv \
      --x-test data/x_test_final.csv --test-labels out/labels_test.csv --out-dir prepared
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vapred.columns import TARGETS, TEXT, language  # noqa: E402
from vapred.data import downcast  # noqa: E402
from vapred.evaluation import make_folds  # noqa: E402


def read_features(path: str) -> pd.DataFrame:
    parts = [downcast(c) for c in pd.read_csv(path, chunksize=100_000)]
    df = pd.concat(parts, ignore_index=True)
    df[TEXT] = df[TEXT].fillna("").astype(str)
    df["lang"] = df["source"].map(language)
    df["n_words"] = df[TEXT].str.split().str.len().astype("int32")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x-train", required=True)
    ap.add_argument("--labels", required=True, help="labels_train.csv from the LLM labelling run")
    ap.add_argument("--x-test", required=True)
    ap.add_argument("--test-labels", default=None)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train = read_features(args.x_train)
    labels = pd.read_csv(args.labels, usecols=["id", *TARGETS])
    n0 = len(train)
    train = train.merge(labels, on="id", how="inner")
    print(f"train: {n0:,} rows, {len(train):,} with an LLM label ({n0 - len(train)} dropped)")
    train["fold"] = make_folds(train, k=args.k, seed=args.seed)
    train.to_parquet(out / "train.parquet", index=False)
    train[["id", *TARGETS, "source", "n_words", "fold"]].to_csv(out / "train_truth.csv", index=False)
    print(train.groupby("fold").size().rename("rows per fold").to_string())

    test = read_features(args.x_test)
    test.to_parquet(out / "test.parquet", index=False)
    print(f"test: {len(test):,} rows")

    if args.test_labels:
        tl = pd.read_csv(args.test_labels, usecols=["id", *TARGETS])
        tt = test[["id", "source", "n_words"]].merge(tl, on="id", how="inner")
        tt[["id", *TARGETS, "source", "n_words"]].to_csv(out / "test_llm_truth.csv", index=False)
        print(f"test LLM labels: {len(tt):,} of {len(test):,} test rows")


if __name__ == "__main__":
    main()
