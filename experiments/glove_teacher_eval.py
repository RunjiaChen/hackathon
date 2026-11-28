"""Provided features only: learn a GloVe -> VAD mapping with the organisers' NRC averages as the teacher.

Usage: python -I experiments/glove_teacher_eval.py <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Idea (organiser hint: ~0.6 is reachable from provided features alone). If the target is a length-weighted
mean of chunk scores and the chunk scorer is linear in GloVe vectors, the target is (close to) a linear
function of the provided glove_mean_* columns. The organisers' nrc_* and glove_mean_* columns were computed
on the same (English / translated) text, so regressing speech-level NRC averages on speech-level GloVe means
recovers a GloVe -> VAD direction from provided columns only (no word vectors, no LLM labels).

Teacher: valence = negation-corrected NRC mean (as in NegationFormulaModel, flip); arousal = nrc_A_mean.
Speeches with < 3 NRC matches are left out of the fit (their NRC mean is mostly the 0.5 fallback).
Pre-declared:
  G1  Ridge(glove_mean_*) -> teacher, output on its own NATURAL scale (no rank transform, no LB tuning)
  G2  the same, through the usual output scale (centre 0.5, spread 0.15)
  G3  G added as a +1 feature inside S3 (current best)
LLM labels: evaluation only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]
NEG = ["nrc_V_mean", "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean"]


def main():
    data, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:5])
    cols = ["id", "source", "nrc_A_mean", "nrc_hit_count_log", "exclamation_present"] + NEG + GLOVE
    parts = [c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
             for c in pd.read_csv(data / f, usecols=cols, chunksize=200_000)]
    G = pd.concat(parts, ignore_index=True)
    G[GLOVE] = G[GLOVE].astype("float32")
    G["teach_V"] = (G["nrc_V_mean"] - 2 * G["ctx_negation_scope_hit_fraction"]
                    * (G["ctx_negation_scope_valence_mean"] - 0.5)).clip(0, 1)
    G["teach_A"] = G["nrc_A_mean"]
    tr = G[G.split == "train"]
    fit = tr[np.expm1(tr["nrc_hit_count_log"]) >= 3]
    rng = np.random.default_rng(0)
    hold = rng.random(len(fit)) < 0.2
    for t in ("V", "A"):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11))).fit(fit.loc[~hold, GLOVE], fit.loc[~hold, f"teach_{t}"])
        p = m.predict(fit.loc[hold, GLOVE])
        y = fit.loc[hold, f"teach_{t}"].to_numpy()
        print(f"[{t}] GloVe -> NRC teacher on held-out training speeches: r = {np.corrcoef(p, y)[0, 1]:.3f}, "
              f"R² = {1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}; fitted on {len(fit):,} speeches")
        full = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11))).fit(fit[GLOVE], fit[f"teach_{t}"])
        G[f"glove_{t}"] = full.predict(G[GLOVE]).astype("float32")
    print(f"natural scale of the GloVe projection on test: valence mean {G.loc[G.split == 'test', 'glove_V'].mean():.3f} "
          f"sd {G.loc[G.split == 'test', 'glove_V'].std():.3f}; arousal mean {G.loc[G.split == 'test', 'glove_A'].mean():.3f} "
          f"sd {G.loc[G.split == 'test', 'glove_A'].std():.3f}")

    # ---- assemble the S3 data and evaluate
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
         .merge(G[["id", "split", "glove_V", "glove_A", "nrc_hit_count_log", "exclamation_present"]], on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    trD, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1

    preds = {}
    preds["G1 GloVe projection, natural scale"] = np.clip(te[["glove_V", "glove_A"]].to_numpy(float), 0, 1)
    preds["G2 GloVe projection, usual scale"] = FormulaModel({"valence": {"glove_V": 1.0}, "arousal": {"glove_A": 1.0}}).train(trD).predict(te)
    w = best_weights(True)
    p = EvidenceModel(w).train(trD).predict(te); p[proc, 0] = 0.5
    preds["S3 (current best)"] = p
    w3 = best_weights(True); w3["valence"]["glove_V"] = 1.0; w3["arousal"]["glove_A"] = 1.0
    p = EvidenceModel(w3).train(trD).predict(te); p[proc, 0] = 0.5
    preds["G3 S3 + GloVe projection"] = p

    rows = []
    for name, p in preds.items():
        r = Evaluator().evaluate(y, p, groups=te["source"])
        t = r.table
        rows.append({"candidate": name, "mean CCC": r.score, "V CCC": t.loc["all", "valence_ccc"],
                     "V pearson": t.loc["all", "valence_pearson"], "A CCC": t.loc["all", "arousal_ccc"],
                     "A pearson": t.loc["all", "arousal_pearson"], "V mean": p[:, 0].mean(), "V sd": p[:, 0].std(),
                     "A mean": p[:, 1].mean(), "A sd": p[:, 1].std(),
                     **{f"V r {s}": t.loc[s, "valence_pearson"] for s in SOURCES}})
        slug = name.split()[0].lower()
        if slug in ("g1", "g2", "g3"):
            pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(ftdir / f"submissions/submission_{slug}_glove.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "glove_teacher_results.csv")
    pd.set_option("display.width", 250)
    print("\nRESULTS vs LLM test labels (Pearson = ranking only; LLM scale is known to differ from the real target)\n"
          + res.round(3).to_string())


if __name__ == "__main__":
    main()
