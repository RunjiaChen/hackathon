"""Verify that EnsembleModel reproduces the submitted files exactly, rebuilding every feature from raw text.

    python -I scripts/verify_ensemble.py <data_dir> <w2v_dir> <nrc_dir> <submissions_dir>

  EnsembleModel([HandcraftedModel(), EmbeddingModel(...)], weighting="feature")  vs submission_w2v_short_s3.csv
      (S3, the leaderboard best: valence 0.44 / arousal 0.44)
  EnsembleModel(..., weighting="group")                                          vs submission_s3_sb1.csv (SB1)
No cached feature files are used: speech types, short-exclamation flags and word2vec scores are recomputed
from clean_text with the vapred classes; the provided columns are read from the raw CSVs.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import EmbeddingModel, EnsembleModel, HandcraftedModel, WordEmbedding  # noqa: E402
from vapred.text_features import TEXT_COLUMNS  # noqa: E402


def load(path: Path, ens: EnsembleModel, provided: list[str]) -> pd.DataFrame:
    parts = []
    for c in pd.read_csv(path, usecols=["id", "source", "clean_text"] + provided, chunksize=100_000):
        c = ens.featurize(c)
        parts.append(c.drop(columns="clean_text"))
    return pd.concat(parts, ignore_index=True)


def main():
    data, w2v_dir, nrc_dir, subs = map(Path, sys.argv[1:5])
    t0 = time.time()
    emb = EmbeddingModel(WordEmbedding.load(w2v_dir, nrc_dir))
    hand = HandcraftedModel()
    s3 = EnsembleModel([hand, emb], weighting="feature")
    sb1 = EnsembleModel([hand, emb], weighting="group")
    csv_cols = set(pd.read_csv(data / "x_train_final.csv", nrows=0).columns)
    provided = sorted((set(s3.requires) | set(sb1.requires) | {"exclamation_present"}) & csv_cols)
    print(f"provided columns read from CSV: {len(provided)}; recomputed from text: {TEXT_COLUMNS + ['w2v_V', 'w2v_A']}")
    tr = load(data / "x_train_final.csv", s3, provided)
    te = load(data / "x_test_final.csv", s3, provided)
    print(f"features rebuilt from raw text: train {len(tr):,}, test {len(te):,} ({time.time() - t0:.0f}s)")

    ok = True
    for model, ref_name in ((s3, "submission_w2v_short_s3.csv"), (sb1, "submission_s3_sb1.csv")):
        p = model.train(tr).predict(te)
        ref = pd.read_csv(subs / ref_name)
        assert (ref["id"].to_numpy() == te["id"].to_numpy()).all(), "row order differs"
        diff = np.abs(p - ref[["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy())
        same = bool(diff.max() < 1e-6)
        ok &= same
        print(f"{model.name:18s} vs {ref_name:30s} max |difference| valence {diff[:, 0].max():.2e}, "
              f"arousal {diff[:, 1].max():.2e} -> {'IDENTICAL' if same else 'DIFFERENT'}")
    print(f"done ({time.time() - t0:.0f}s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
