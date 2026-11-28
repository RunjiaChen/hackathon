"""Gradient boosting without labels: confident pseudo-labels from two independent views (co-training).

Usage: python -I experiments/cotrain_gbm_eval.py <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Per target, two views are scored by the usual fixed formula (training statistics only):
  valence  lexicon view: negation-corrected NRC valence features, ctx extremes, word2vec valence
           form view:    speech types (tribute +, approval +, protest -), en cue words (pos/neg frame, thanks, confrontation)
  arousal  lexicon view: NRC arousal features, emotional magnitude, distance from neutral, word2vec arousal
           form view:    exclamations, questions, confrontation, emphasis, intensifiers, interruptions,
                         short exclamation, protest (+), procedural (-)
Confident pseudo-labels (TRAINING speeches only): positive if both views put the speech in their top 20%,
negative if both put it in their bottom 20%; the rest stays unlabelled.
LightGBM classifiers, pre-declared input sets:
  B1  all provided numeric features
  B2  provided features minus every column used to build the labels (forces generalisation)
Scores = predicted probability; evaluated standalone and as a +1 feature inside S3. LLM labels: evaluation only.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel, NegationFormulaModel  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
VIEWS = {
    "V": {"lex": {"nrc_V_mean_neg": 1, "nrc_V_fraction_above_060_neg": 1, "nrc_V_fraction_below_040_neg": -1,
                  "ctx_extreme_positive_fraction": 1, "ctx_extreme_negative_fraction": -1, "w2v_V": 1},
          "form": {"type_tribute": 1, "type_approval": 1, "type_protest": -1, "en_positive_frame_density": 1,
                   "en_negative_frame_density": -1, "en_thanks_density": 1, "en_confrontation_density": -1}},
    "A": {"lex": {"nrc_A_mean": 1, "nrc_A_fraction_above_060": 1, "ctx_high_arousal_fraction": 1,
                  "ctx_lexical_emotional_magnitude_mean": 1, "nrc_V_mean_abs_neutral": 1, "w2v_A": 1},
          "form": {"en_exclamation_sentence_fraction": 1, "en_question_sentence_fraction": 1, "en_confrontation_density": 1,
                   "en_emphasis_density": 1, "en_intensifier_density": 1, "interruption_cue_present": 1,
                   "short_exclaim": 1, "type_protest": 1, "type_procedural": -1}},
}
NEG_INPUTS = ["nrc_V_mean", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040", "ctx_negation_scope_hit_fraction",
              "ctx_negation_scope_valence_mean", "ctx_negation_scope_positive_fraction", "ctx_negation_scope_negative_fraction"]


def main():
    data, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:5])
    head = pd.read_csv(data / "x_train_final.csv", nrows=0).columns
    num = [c for c in head if c not in ("id", "clean_text", "date", "source")]
    parts = [c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
             for c in pd.read_csv(data / f, usecols=["id", "source", "date"] + num, chunksize=100_000)]
    X = pd.concat(parts, ignore_index=True)
    X[num] = X[num].astype("float32")
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    X = X.merge(T1, on=["id", "split"]).merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
    X["short_exclaim"] = ((X["n_words"] <= 6) & (X["exclamation_present"] > 0)).astype("float32")
    neg = NegationFormulaModel()
    X = neg.derive(X)                                   # adds the negation-corrected valence columns
    tr = X[X.split == "train"].reset_index(drop=True)
    te = X[X.split == "test"].reset_index(drop=True)
    print(f"loaded {len(X):,} rows x {len(num)} provided numeric features")

    # ---- views -> confident pseudo-labels (training rows only)
    labels, used_cols = {}, set()
    for t, views in VIEWS.items():
        pct = {}
        for v, w in views.items():
            m = FormulaModel({"valence": dict(w), "arousal": dict(w)}).train(tr)
            pct[v] = pd.Series(m.predict(tr)[:, 0]).rank(pct=True).to_numpy()
            used_cols |= set(w)
        lab = np.full(len(tr), np.nan)
        lab[(pct["lex"] >= 0.8) & (pct["form"] >= 0.8)] = 1.0
        lab[(pct["lex"] <= 0.2) & (pct["form"] <= 0.2)] = 0.0
        labels[t] = lab
        agree = np.corrcoef(pct["lex"], pct["form"])[0, 1]
        print(f"[{t}] lexicon vs form view rank correlation {agree:.3f}; confident labels: "
              f"{int((lab == 1).sum()):,} positive, {int((lab == 0).sum()):,} negative "
              f"({np.mean(~np.isnan(lab)):.1%} of training speeches)")
    used_cols |= set(NEG_INPUTS) | {"nrc_V_mean_neg", "nrc_V_fraction_above_060_neg", "nrc_V_fraction_below_040_neg"}

    sets = {"B1": [c for c in num],
            "B2": [c for c in num if c not in used_cols and c not in ("exclamation_present", "exclamation_density")]}
    print(f"B1 inputs: {len(sets['B1'])} columns; B2 inputs (label-defining columns removed): {len(sets['B2'])}")

    sitting = (tr["date"].astype(str) + tr["source"]).to_numpy()
    rng = np.random.default_rng(0)
    u = np.unique(sitting)
    held = np.isin(sitting, rng.choice(u, size=len(u) // 5, replace=False))
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=600, verbose=-1, n_jobs=10)
    for t in ("V", "A"):
        lab = labels[t]
        m = ~np.isnan(lab)
        for s, cols in sets.items():
            clf = lgb.LGBMClassifier(**params)
            clf.fit(tr.loc[m & ~held, cols], lab[m & ~held],
                    eval_set=[(tr.loc[m & held, cols], lab[m & held])],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
            auc = roc_auc_score(lab[m & held], clf.predict_proba(tr.loc[m & held, cols])[:, 1])
            print(f"[{t}/{s}] held-out sittings AUC on pseudo-labels {auc:.3f} ({clf.best_iteration_} trees)")
            for d in (tr, te):
                d[f"gbm{s}_{t}"] = clf.predict_proba(d[cols], num_iteration=clf.best_iteration_)[:, 1].astype("float32")

    # ---- evaluate
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1
    cands = {}
    for s in ("B1", "B2"):
        cands[f"{s} alone"] = ("alone", s)
    cands["S3 (current best)"] = ("s3", None)
    for s in ("B1", "B2"):
        cands[f"S3 + {s}"] = ("s3", s)
    rows = []
    for name, (kind, s) in cands.items():
        if kind == "alone":
            p = FormulaModel({"valence": {f"gbm{s}_V": 1.0}, "arousal": {f"gbm{s}_A": 1.0}}).train(tr).predict(te)
        else:
            w = best_weights(True)
            if s:
                w["valence"][f"gbm{s}_V"] = 1.0
                w["arousal"][f"gbm{s}_A"] = 1.0
            p = EvidenceModel(w).train(tr).predict(te)
            p[proc, 0] = 0.5
        r = Evaluator().evaluate(y, p, groups=te["source"])
        t = r.table
        rows.append({"candidate": name, "mean CCC": r.score, "V CCC": t.loc["all", "valence_ccc"],
                     "V pearson": t.loc["all", "valence_pearson"], "A CCC": t.loc["all", "arousal_ccc"],
                     "A pearson": t.loc["all", "arousal_pearson"],
                     **{f"V {src}": t.loc[src, "valence_ccc"] for src in SOURCES}})
        slug = name.lower().replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "")
        pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                      "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(ftdir / f"submissions/submission_cotrain_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "cotrain_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS vs LLM test labels\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
