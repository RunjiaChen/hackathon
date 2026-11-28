"""Equal total weight per evidence group (instead of per feature) for S3's features.

Usage: python -I experiments/group_balance_eval.py <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

S3 gives every feature weight +-1, so the lexicon cluster (5 NRC/ctx columns computed from the same words)
gets ~40% of the vote just by having the most columns. Here each GROUP gets total weight 1, split equally
among its features, signs unchanged.
  SB1  groups: lexicon | word2vec | cue words | form/punctuation (arousal only) | speech types
  SB2  same, but word2vec merged into the lexicon group (both are word-rating averages)
LLM labels: evaluation only (a weak guide for recent valence changes).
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
GROUPS = {
    "valence": {
        "lexicon": ["nrc_V_mean_neg", "nrc_V_fraction_above_060_neg", "nrc_V_fraction_below_040_neg",
                    "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction"],
        "word2vec": ["w2v_V"],
        "cue words": ["en_positive_frame_density", "en_negative_frame_density", "en_thanks_density",
                      "en_confrontation_density"],
        "speech types": ["type_tribute", "type_approval", "type_protest"],
    },
    "arousal": {
        "lexicon": ["nrc_A_mean", "nrc_A_fraction_above_060", "ctx_high_arousal_fraction",
                    "ctx_lexical_emotional_magnitude_mean", "nrc_V_mean_abs_neutral"],
        "word2vec": ["w2v_A"],
        "cue words": ["en_confrontation_density", "en_emphasis_density", "en_intensifier_density"],
        "form/punctuation": ["en_question_sentence_fraction", "en_exclamation_sentence_fraction",
                             "interruption_cue_present", "short_exclaim"],
        "speech types": ["type_protest", "type_procedural"],
    },
}


def balanced(merge_w2v: bool) -> dict:
    base = best_weights(True)
    out = {}
    for t, groups in GROUPS.items():
        g = {k: list(v) for k, v in groups.items()}
        if merge_w2v:
            g["lexicon"] += g.pop("word2vec")
        covered = sorted(f for fs in g.values() for f in fs)
        assert covered == sorted(base[t]), (t, set(base[t]) ^ set(covered))
        out[t] = {f: np.sign(base[t][f]) / len(fs) for fs in g.values() for f in fs}
    return out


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
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1

    cands = {"S3 equal per feature (current best)": best_weights(True),
             "SB1 equal per group": balanced(False), "SB2 equal per group, word2vec in lexicon": balanced(True)}
    for name, w in cands.items():
        for t in ("valence", "arousal"):
            tot = sum(abs(v) for v in w[t].values())
            share = {g: sum(abs(w[t][f]) for f in fs) / tot for g, fs in GROUPS[t].items()}
            print(f"{name:42s} {t:8s} weight share: " + ", ".join(f"{g} {s:.0%}" for g, s in share.items()))
    rows = []
    for name, w in cands.items():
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
                ftdir / f"submissions/submission_s3_{name.split()[0].lower()}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "group_balance_results.csv")
    pd.set_option("display.width", 250)
    print("\nRESULTS vs LLM test labels\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
