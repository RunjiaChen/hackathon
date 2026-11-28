"""Short texts: evidence-weighted lexicon features + a short-exclamation flag; and a CSV of the speeches
where the current best model disagrees most with the LLM.

Usage: python -I experiments/short_text_eval.py <ft_dir> <w2v_dir> <labels_test.csv> <out_csv>

Base = leaderboard best (0.44 / 0.41): N-flip + word2vec scores + 4 speech types.
Pre-declared candidates:
  S1  evidence weighting: every LEXICON-based input is shrunk toward its training mean by
      e = n / (n + 5), n = number of NRC-matched words (word count for the word2vec scores).
      Form features (punctuation, cue words) and speech types are untouched, so they carry short texts.
  S2  short exclamation flag: <= 6 words containing "!"  ->  arousal +1.
  S3  S1 + S2.
CAUTION: the LLM prompt itself pushed short reactions toward moderate scores, so the LLM labels reward
anything that pulls short texts to the middle (the other session's whole-score shrinkage gained offline
and lost on the leaderboard). Judge S1 on the leaderboard. LLM labels: evaluation only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import Evaluator, NegationFormulaModel  # noqa: E402
from vapred.model import negation_weights  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
LENGTH_BINS, LENGTH_LABELS = [0, 5, 15, 50, 150, 1e9], ["1-5", "6-15", "16-50", "51-150", "151+"]
LEX_NRC = ["nrc_V_mean_neg", "nrc_V_fraction_above_060_neg", "nrc_V_fraction_below_040_neg",
           "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction",
           "nrc_A_mean", "nrc_A_fraction_above_060", "ctx_high_arousal_fraction",
           "ctx_lexical_emotional_magnitude_mean", "nrc_V_mean_abs_neutral"]
LEX_W2V = ["w2v_V", "w2v_A"]
K = 5.0


class EvidenceModel(NegationFormulaModel):
    """N-flip formula whose lexicon-based inputs are shrunk toward their training mean by n/(n+K)."""

    def __init__(self, weights, **kw):
        super().__init__(weights, negation="flip", **kw)
        self.mu_ = None

    @property
    def requires(self):
        return sorted(set(super().requires) | {"nrc_hit_count_log", "n_words"})

    def derive(self, X):
        X = super().derive(X)
        if self.mu_ is None:
            return X
        X = X.copy()
        e_nrc = np.expm1(X["nrc_hit_count_log"].astype(float))
        e_nrc = e_nrc / (e_nrc + K)
        e_w2v = X["n_words"].astype(float) / (X["n_words"].astype(float) + K)
        for c in LEX_NRC:
            if c in X:
                X[c] = self.mu_[c] + e_nrc * (X[c] - self.mu_[c])
        for c in LEX_W2V:
            X[c] = self.mu_[c] + e_w2v * (X[c] - self.mu_[c])
        return X

    def train(self, X):
        Xd = NegationFormulaModel.derive(self, X)
        self.mu_ = Xd[[c for c in LEX_NRC + LEX_W2V if c in Xd]].mean()
        return super().train(X)


def best_weights(short_flag=False):
    w = negation_weights()
    w = {"valence": {**w["valence"], "w2v_V": 1.0, "type_tribute": 1.0, "type_approval": 1.0, "type_protest": -1.0},
         "arousal": {**w["arousal"], "w2v_A": 1.0, "type_protest": 1.0, "type_procedural": -1.0}}
    if short_flag:
        w["arousal"]["short_exclaim"] = 1.0
    return w


def main():
    ftdir, w2vdir, labels_path, out_csv = map(Path, sys.argv[1:5])
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = []
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(ROOT / "vapred/data" / f, usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                             chunksize=200_000):
            extra.append(c.assign(split=split))
    extra = pd.concat(extra, ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
         .merge(extra, on=["id", "split"], validate="1:1"))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    llm = pd.read_csv(ftdir.parent.parent / "vapred/eval_data/submission_llm.csv")
    y = te[["id"]].merge(llm, on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1
    print(f"short exclamations (<= 6 words with '!'): test {te['short_exclaim'].mean():.2%}; "
          f"1-5-word speeches: {(te['n_words'] <= 5).mean():.1%}")

    def run(model):
        p = model.train(tr).predict(te)
        p[proc, 0] = 0.5
        return p

    preds = {"base (word2vec best)": run(NegationFormulaModel(best_weights(), negation="flip")),
             "S1 evidence weighting": run(EvidenceModel(best_weights())),
             "S2 short-exclamation flag": run(NegationFormulaModel(best_weights(True), negation="flip")),
             "S3 S1 + S2": run(EvidenceModel(best_weights(True)))}
    sub = pd.read_csv(ftdir / "submissions/submission_w2v_best.csv")
    print("base reproduces submission_w2v_best.csv:", np.allclose(sub.iloc[:, 1:].to_numpy(), preds["base (word2vec best)"]))

    length = pd.cut(te["n_words"], LENGTH_BINS, labels=LENGTH_LABELS).astype(str).to_numpy()
    rows = []
    for name, p in preds.items():
        r = Evaluator().evaluate(y, p, groups=length)
        t = r.table
        rows.append({"candidate": name, "mean": r.score, "valence": t.loc["all", "valence_ccc"],
                     "arousal": t.loc["all", "arousal_ccc"],
                     **{f"V {b}w": t.loc[b, "valence_ccc"] for b in LENGTH_LABELS},
                     **{f"A {b}w": t.loc[b, "arousal_ccc"] for b in LENGTH_LABELS}})
        slug = name.split()[0].lower()
        if slug != "base":
            pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                ftdir / f"submissions/submission_w2v_short_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    pd.set_option("display.width", 240)
    print("\nRESULTS (CCC vs LLM test labels; by speech length in words)\n" + res.round(3).to_string())
    res.to_csv(w2vdir / "short_text_results.csv")

    # ---------------- disagreement CSV (base = leaderboard best)
    p = preds["base (word2vec best)"]
    p3 = preds["S3 S1 + S2"]
    d = pd.DataFrame({"id": te["id"], "source": te["source"], "n_words": te["n_words"],
                      "ours_valence": p[:, 0].round(3), "llm_valence": y[:, 0],
                      "ours_arousal": p[:, 1].round(3), "llm_arousal": y[:, 1],
                      "S3_valence": p3[:, 0].round(3), "S3_arousal": p3[:, 1].round(3)})
    for t in ("valence", "arousal"):
        d[f"{t}_rank_gap"] = (d[f"ours_{t}"].rank(pct=True) - d[f"llm_{t}"].rank(pct=True)).round(3)
    picks = []
    for t in ("valence", "arousal"):
        for direction, asc in (("we are too high", False), ("we are too low", True)):
            picks.append(d.sort_values(f"{t}_rank_gap", ascending=asc).head(4000)
                         .assign(group=f"{t}: {direction}", gap=lambda x, t=t: x[f"{t}_rank_gap"].abs()))
    sel = pd.concat(picks)
    want = set(sel["id"])
    txt = pd.concat([c[c["id"].isin(want)] for c in pd.read_csv(
        labels_path, usecols=["id", "text", "valence_rationale", "arousal_rationale"], chunksize=50_000)])
    sel = sel.merge(txt, on="id").rename(columns={"valence_rationale": "llm_valence_rationale",
                                                   "arousal_rationale": "llm_arousal_rationale"})
    sel["copies_in_selection"] = sel.groupby(["group", "text"])["id"].transform("size")
    sel = (sel.sort_values("gap", ascending=False).drop_duplicates(["group", "text"])
              .groupby("group", sort=False).head(500))
    cols = ["group", "gap", "id", "source", "n_words", "text", "ours_valence", "llm_valence", "valence_rank_gap",
            "ours_arousal", "llm_arousal", "arousal_rank_gap", "llm_valence_rationale", "llm_arousal_rationale",
            "S3_valence", "S3_arousal", "copies_in_selection"]
    sel = sel[cols].sort_values(["group", "gap"], ascending=[True, False])
    sel.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv}: {len(sel):,} rows ({sel.groupby('group').size().to_dict()})")


if __name__ == "__main__":
    main()
