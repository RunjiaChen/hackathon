"""Label-free reliability weighting (classical test theory) of S3's features.

Usage: python -I experiments/reliability_eval.py <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Per target, on TRAINING speeches only: take S3's features after its own preparation (negation correction,
evidence shrinkage, standardisation, clipping) and multiply by their S3 sign, so higher = more positive /
more heated. Reliability of feature f = correlation of f with the mean of all OTHER features (item-rest r).
Pre-declared weightings (signs kept):
  R1  w = max(r, 0)
  R2  w = max(r, 0) / (1 - r^2)        (one-factor optimal weighting with r as the loading estimate)
Sanity checks: split-half stability of the weight vector; list of features weighted ~0.
LLM labels: evaluation only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
TARGETS = ("valence", "arousal")


def signed_z(model, X, target):
    w = model.weights[target]
    Z = model._z(model._prepare(X), list(w))
    return Z * pd.Series(w)


def reliabilities(Zs: pd.DataFrame) -> pd.Series:
    out = {}
    for c in Zs.columns:
        rest = Zs.drop(columns=c).mean(axis=1)
        x = Zs[c]
        out[c] = float(np.corrcoef(x, rest)[0, 1]) if x.std() > 0 else 0.0
    return pd.Series(out)


def main():
    data, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:5])
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                                            chunksize=200_000)], ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"]).merge(extra, on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)

    base = EvidenceModel(best_weights(True)).train(tr)
    rel, halves = {}, {}
    rng = np.random.default_rng(0)
    half = rng.random(len(tr)) < 0.5
    for t in TARGETS:
        Zs = signed_z(base, tr, t)
        rel[t] = reliabilities(Zs)
        halves[t] = (reliabilities(Zs[half]), reliabilities(Zs[~half]))

    weights = {}
    for scheme in ("R1", "R2"):
        w = {}
        for t in TARGETS:
            r = rel[t].clip(lower=0)
            mag = r if scheme == "R1" else r / (1 - r ** 2)
            sign = pd.Series(base.weights[t]).apply(np.sign)
            w[t] = (mag * sign).to_dict()
        weights[scheme] = w

    pd.set_option("display.width", 200)
    for t in TARGETS:
        a, b = halves[t]
        tab = pd.DataFrame({"S3 sign": pd.Series(base.weights[t]), "reliability r": rel[t],
                            "R1 weight": pd.Series(weights["R1"][t]).abs(), "R2 weight": pd.Series(weights["R2"][t]).abs()})
        tab["R1 share"] = tab["R1 weight"] / tab["R1 weight"].sum()
        print(f"\n=== {t}: split-half stability of reliabilities r = {np.corrcoef(a, b)[0, 1]:.3f} "
              f"(max |difference| {np.abs(a - b).max():.3f})\n" + tab.sort_values("reliability r", ascending=False).round(3).to_string())

    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1
    rows = []
    for name, w in (("S3 equal ±1 (current best)", best_weights(True)), ("R1 reliability", weights["R1"]),
                    ("R2 reliability / (1 - r²)", weights["R2"])):
        p = EvidenceModel(w).train(tr).predict(te)
        p[proc, 0] = 0.5
        r = Evaluator().evaluate(y, p, groups=te["source"])
        t = r.table
        rows.append({"candidate": name, "mean": r.score, "V CCC": t.loc["all", "valence_ccc"],
                     "V pearson": t.loc["all", "valence_pearson"], "A CCC": t.loc["all", "arousal_ccc"],
                     "A pearson": t.loc["all", "arousal_pearson"],
                     **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
                     **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}})
        if not name.startswith("S3"):
            pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                ftdir / f"submissions/submission_s3_reliability_{name.split()[0].lower()}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "reliability_results.csv")
    print("\nRESULTS vs LLM test labels (a weak guide for valence on recent changes)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
