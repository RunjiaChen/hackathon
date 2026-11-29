"""Inference only: load the fitted best model and predict a file. No training happens here.

    python -I scripts/infer.py <input.csv> [--model runs/best_model.pkl] [--num-row N]
                               [--output predictions.csv] [--labels eval_data/y_test.csv]

<input.csv> is in the provided format (id, clean_text, source and the organisers' feature columns), e.g.
x_test_final.csv. It is read with pd.read_csv(input, nrows=num_row, usecols=...); --num-row omitted = all rows.
Output = submission format: id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean.
--labels: optional CSV with id + the two target columns; prints CCC on the rows present in both files.
The fitted model comes from scripts/fit.py (run once).
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import Evaluator, Model  # noqa: E402

TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="CSV in the provided format")
    ap.add_argument("--model", default=str(ROOT / "runs/best_model.pkl"), help="fitted model from scripts/fit.py")
    ap.add_argument("--num-row", type=int, default=None, help="rows of the input to score (default: all)")
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--labels", default=None, help="optional id + target columns, to print CCC")
    a = ap.parse_args()

    t0 = time.time()
    model = Model.load_fitted(a.model)
    cols = set(model.requires) | {"id", "source", "clean_text", "exclamation_present"}
    num_row = a.num_row
    data = pd.read_csv(a.input, nrows=num_row, usecols=lambda c: c in cols)
    pred = model.predict(model.featurize(data))
    out = pd.DataFrame({"id": data["id"], TARGETS[0]: pred[:, 0], TARGETS[1]: pred[:, 1]})
    out.to_csv(a.output, index=False)
    print(f"wrote {a.output}: {len(out):,} rows ({time.time() - t0:.0f}s)")

    if a.labels:
        m = out.merge(pd.read_csv(a.labels), on="id", suffixes=("", "_true"))
        r = Evaluator().evaluate(m[[f"{t}_true" for t in TARGETS]].to_numpy(), m[TARGETS].to_numpy())
        print(f"CCC on {len(m):,} labelled rows: valence {r.table.loc['all', 'valence_ccc']:.3f}, "
              f"arousal {r.table.loc['all', 'arousal_ccc']:.3f}, mean {r.score:.3f}")


if __name__ == "__main__":
    main()
