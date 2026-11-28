"""Neighbour context: use the speeches just before and after (same sitting) as features.

Usage: python -I experiments/neighbour_eval.py <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Rows are stored in debate order (93% of consecutive train ids, 89% of test ids share date + source).
Base = leaderboard best S3 (N-flip + word2vec + 4 types + evidence weighting + short-exclamation flag).
  nb_V / nb_A  mean of S3's own predictions over the rows at id +-1, +-2 that share the same date and
               source (computed within each split; no labels). Rows without neighbours get the mean.
Pre-declared candidates (each feature weight +1):
  N1  + nb_V and nb_A
  N2  + nb_A only (an interjection's valence may be opposite to what it reacts to)
  N3  + nb_A, and nb_V only for speeches longer than 6 words
LLM labels: evaluation only (and arousal vs the LLM is a weak guide).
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

LENGTH_BINS, LENGTH_LABELS = [0, 5, 15, 50, 150, 1e9], ["1-5", "6-15", "16-50", "51-150", "151+"]


def neighbour_mean(d: pd.DataFrame, cols, window=2) -> pd.DataFrame:
    """Mean of `cols` over rows at id offsets +-1..window within the same (date, source) run."""
    d = d.sort_values("id")
    key = d["date"].astype(str) + "|" + d["source"].astype(str)
    out = {}
    for c in cols:
        tot = np.zeros(len(d))
        n = np.zeros(len(d))
        for k in [o for o in range(-window, window + 1) if o != 0]:
            same = key.shift(k).eq(key).to_numpy() & (d["id"].shift(k) - d["id"]).abs().eq(abs(k)).to_numpy()
            v = d[c].shift(k).to_numpy()
            tot += np.where(same, v, 0.0)
            n += same
        out[f"nb_{c[-1]}"] = np.where(n > 0, tot / np.maximum(n, 1), np.nan)
        out["nb_count"] = n
    res = pd.DataFrame(out, index=d.index)
    return res


def main():
    data, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:5])
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "date", "nrc_hit_count_log", "exclamation_present"],
                                            chunksize=200_000)], ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
         .merge(extra, on=["id", "split"], validate="1:1"))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)

    base = EvidenceModel(best_weights(True)).train(tr)
    for d in (tr, te):
        p = base.predict(d)
        p[d["type_procedural"].to_numpy() == 1, 0] = 0.5
        d["s3_V"], d["s3_A"] = p[:, 0], p[:, 1]
        nb = neighbour_mean(d, ["s3_V", "s3_A"])
        d[["nb_V", "nb_A", "nb_count"]] = nb[["nb_V", "nb_A", "nb_count"]]
    for c in ("nb_V", "nb_A"):
        m = tr[c].mean()
        tr[c] = tr[c].fillna(m)
        te[c] = te[c].fillna(m)
    for d in (tr, te):
        long_ = d["n_words"] > 6
        d["nb_V_long"] = np.where(long_, d["nb_V"], tr.loc[tr["n_words"] > 6, "nb_V"].mean())
    print(f"rows with at least one neighbour: train {(tr.nb_count > 0).mean():.1%}, test {(te.nb_count > 0).mean():.1%}")
    print(f"correlation of a speech's S3 score with its neighbours' (test): valence "
          f"{np.corrcoef(te.s3_V, te.nb_V)[0, 1]:.3f}, arousal {np.corrcoef(te.s3_A, te.nb_A)[0, 1]:.3f}")

    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    llm_nb = neighbour_mean(te.assign(lV=y[:, 0], lA=y[:, 1]), ["lV", "lA"])
    ok = llm_nb["nb_count"].to_numpy() > 0
    print(f"for reference, LLM labels' own neighbour correlation: valence "
          f"{np.corrcoef(y[ok, 0], llm_nb['nb_V'].to_numpy()[ok])[0, 1]:.3f}, arousal "
          f"{np.corrcoef(y[ok, 1], llm_nb['nb_A'].to_numpy()[ok])[0, 1]:.3f}")

    def weights(v=None, a=True):
        w = best_weights(True)
        if v:
            w["valence"][v] = 1.0
        if a:
            w["arousal"]["nb_A"] = 1.0
        return w

    cands = {"S3 (current best)": best_weights(True), "N1 + nb_V + nb_A": weights("nb_V"),
             "N2 + nb_A only": weights(None), "N3 + nb_A, nb_V for >6 words": weights("nb_V_long")}
    length = pd.cut(te["n_words"], LENGTH_BINS, labels=LENGTH_LABELS).astype(str).to_numpy()
    rows = []
    for name, w in cands.items():
        p = EvidenceModel(w).train(tr).predict(te)
        p[te["type_procedural"].to_numpy() == 1, 0] = 0.5
        r = Evaluator().evaluate(y, p, groups=length)
        t = r.table
        rows.append({"candidate": name, "mean": r.score, "valence": t.loc["all", "valence_ccc"],
                     "arousal": t.loc["all", "arousal_ccc"],
                     **{f"V {b}w": t.loc[b, "valence_ccc"] for b in LENGTH_LABELS},
                     **{f"A {b}w": t.loc[b, "arousal_ccc"] for b in LENGTH_LABELS}})
        if not name.startswith("S3"):
            pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                ftdir / f"submissions/submission_s3_neighbour_{name.split()[0].lower()}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "neighbour_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS (CCC vs LLM test labels; by speech length in words)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
