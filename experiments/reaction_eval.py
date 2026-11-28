"""Distant supervision from the chamber's recorded reactions.

Usage: python -I experiments/reaction_eval.py <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Rows are in debate order. A REACTION row is an approval interjection (type_approval / applause stage
direction), a protest (type_protest / uproar), or (for arousal) any short exclamation (<= 6 words with
"!"). It is attached to the speech it answers: the nearest earlier row in the same sitting (same date +
source, consecutive ids) with more than 6 words, up to 3 rows back.  TRAINING rows only.
  valence label  1 = speech drew approval, 0 = drew protest (both -> dropped)
  arousal label  1 = a >6-word speech drew a short exclamation within its next 2 rows, else 0
Learner: logistic regression on the translation-based provided features (nrc_*, ctx_*, en_*, glove_mean_*),
which exist for both languages, so a model trained on (mostly French) reactions can score English speeches.
The organisers' own applause/laughter/interruption cue columns are not used.
Pre-declared use: P(approval) -> react_V, P(reaction) -> react_A, added (+1) to S3; plus standalone.
LLM labels: evaluation only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def load_inputs(data: Path):
    cols = pd.read_csv(data / "x_train_final.csv", nrows=0).columns
    feat = [c for c in cols if c.startswith(("nrc_", "ctx_", "en_", "glove_mean_"))]
    parts = []
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(data / f, usecols=["id", "date", "source", "exclamation_present", "nrc_hit_count_log"] + feat,
                             chunksize=100_000):
            c[feat] = c[feat].astype("float32")
            parts.append(c.assign(split=split))
    return pd.concat(parts, ignore_index=True), feat


def attach(d: pd.DataFrame, react: np.ndarray, back=3) -> np.ndarray:
    """For each row, index (position) of the >6-word row it reacts to, or -1."""
    d = d.reset_index(drop=True)
    key = (d["date"].astype(str) + "|" + d["source"].astype(str)).to_numpy()
    ids = d["id"].to_numpy()
    long_ = (d["n_words"] > 6).to_numpy()
    target = np.full(len(d), -1)
    todo = react.copy()
    for k in range(1, back + 1):
        j = np.arange(len(d)) - k
        valid = todo & (j >= 0)
        jj = np.where(valid, j, 0)
        same = valid & (key[jj] == key) & (ids - ids[jj] == k)
        hit = same & long_[jj]
        target[hit] = jj[hit]
        todo &= ~hit & same                 # keep looking back only through short rows of the same sitting
    return target


def main():
    data, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:5])
    X, feat = load_inputs(data)
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    T2 = pd.read_parquet(ftdir / "speech_types2.parquet")[["id", "split", "type_applause", "type_uproar"]]
    X = X.merge(T1, on=["id", "split"]).merge(T2, on=["id", "split"])
    X["short_exclaim"] = ((X["n_words"] <= 6) & (X["exclamation_present"] > 0))

    tr = X[X.split == "train"].sort_values("id").reset_index(drop=True)
    approve = ((tr.type_approval == 1) | (tr.type_applause == 1)).to_numpy()
    protest = ((tr.type_protest == 1) | (tr.type_uproar == 1)).to_numpy()
    t_app, t_pro = attach(tr, approve), attach(tr, protest)
    n = len(tr)
    got_app, got_pro = np.zeros(n, bool), np.zeros(n, bool)
    got_app[t_app[t_app >= 0]] = True
    got_pro[t_pro[t_pro >= 0]] = True
    v_lab = np.full(n, np.nan)
    v_lab[got_app & ~got_pro] = 1.0
    v_lab[got_pro & ~got_app] = 0.0
    t_exc = attach(tr, tr["short_exclaim"].to_numpy(), back=2)
    got_exc = np.zeros(n, bool)
    got_exc[t_exc[t_exc >= 0]] = True
    a_lab = np.where(tr["n_words"].to_numpy() > 6, got_exc.astype(float), np.nan)
    for name, lab in (("valence (approval vs protest)", v_lab), ("arousal (drew an exclamation)", a_lab)):
        m = ~np.isnan(lab)
        print(f"{name}: {m.sum():,} labelled training speeches, positive share {np.nanmean(lab):.1%}; by source: "
              + ", ".join(f"{s} {(m & (tr.source == s).to_numpy()).sum():,}" for s in SOURCES))

    # held-out check by sitting, then fit on all labelled training speeches
    sitting = (tr["date"].astype(str) + tr["source"]).to_numpy()
    rng = np.random.default_rng(0)
    u = np.unique(sitting)
    held = np.isin(sitting, rng.choice(u, size=len(u) // 5, replace=False))
    models = {}
    for t, lab in (("V", v_lab), ("A", a_lab)):
        m = ~np.isnan(lab)
        clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))  # noqa: E731
        c = clf().fit(tr.loc[m & ~held, feat], lab[m & ~held])
        p = c.predict_proba(tr.loc[m & held, feat])[:, 1]
        auc = roc_auc_score(lab[m & held], p)
        by = {s: roc_auc_score(lab[m & held & (tr.source == s).to_numpy()], p[(tr.source[m & held] == s).to_numpy()])
              for s in SOURCES if len(np.unique(lab[m & held & (tr.source == s).to_numpy()])) == 2}
        print(f"[{t}] held-out sittings AUC {auc:.3f}; by source: " + ", ".join(f"{s} {v:.3f}" for s, v in by.items()))
        models[t] = clf().fit(tr.loc[m, feat], lab[m])
        coef = pd.Series(models[t][-1].coef_[0], index=feat)
        print(f"     strongest inputs: + " + ", ".join(coef.nlargest(5).index) + " | − " + ", ".join(coef.nsmallest(5).index))

    X["react_V"] = models["V"].predict_proba(X[feat])[:, 1].astype("float32")
    X["react_A"] = models["A"].predict_proba(X[feat])[:, 1].astype("float32")

    # ---- add to S3
    D = (pd.read_parquet(ftdir / "features.parquet")
         .merge(X[["id", "split", "react_V", "react_A", "nrc_hit_count_log", "short_exclaim", "type_tribute",
                   "type_approval", "type_protest", "type_procedural", "n_words"]], on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"]))
    D["short_exclaim"] = D["short_exclaim"].astype("float32")
    trD, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1

    def w(v=False, a=False):
        x = best_weights(True)
        if v:
            x["valence"]["react_V"] = 1.0
        if a:
            x["arousal"]["react_A"] = 1.0
        return x

    rows = []
    for name, model in {"S3 (current best)": EvidenceModel(w()),
                        "S3 + react_V": EvidenceModel(w(v=True)),
                        "S3 + react_A": EvidenceModel(w(a=True)),
                        "S3 + react_V + react_A": EvidenceModel(w(True, True)),
                        "reaction model alone": FormulaModel({"valence": {"react_V": 1.0}, "arousal": {"react_A": 1.0}})}.items():
        p = model.train(trD).predict(te)
        if name != "reaction model alone":
            p[proc, 0] = 0.5
        r = Evaluator().evaluate(y, p, groups=te["source"])
        t = r.table
        rows.append({"candidate": name, "mean": r.score, "valence": t.loc["all", "valence_ccc"],
                     "arousal": t.loc["all", "arousal_ccc"],
                     **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
                     **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}})
        slug = name.lower().replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "")
        pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                      "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
            ftdir / f"submissions/submission_reaction_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "reaction_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS (CCC vs LLM test labels)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
