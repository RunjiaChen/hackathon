"""Word2vec word scores: (4) non-linear vector->score mappings, (3) emotional-word weighting of speech averages.

Usage: python -I experiments/w2v_weighting_eval.py <data_dir> <nrc_vad_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

(4) Mapping from a word's word2vec vector to its NRC v2.1 score: Ridge (current), LightGBM, MLP.
    Label-free selection rule: per language and target, keep the mapping with the highest correlation on
    20% held-out NRC words (human word ratings; no LLM, no leaderboard).
(3) Speech score = weighted mean of its in-vocabulary words' predicted scores, weight = distance from neutral:
      plain  w = 1 (current)
      W1     w = |p - 0.5|
      W2     w = |p - 0.5|^2
Pre-declared candidates inside S3 (current best) and standalone: {Ridge, best mapping} x {plain, W1, W2}.
LLM labels: evaluation only.
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel  # noqa: E402
from ft_score import LANG, TOKEN, load_lexicons  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def make(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 9)))
    if kind == "lgbm":
        return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=10)
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-3, early_stopping=True,
                                                        max_iter=300, random_state=0))


def mappings(wv, lex, lang):
    words = [w for w in lex.index if w in wv.key_to_index]
    X = np.stack([wv[w] for w in words])
    rng = np.random.default_rng(0)
    test = rng.random(len(words)) < 0.2
    chosen, report = {}, []
    for d in ("V", "A"):
        y = lex.loc[words, d].to_numpy()
        r = {}
        for kind in ("ridge", "lgbm", "mlp"):
            m = make(kind).fit(X[~test], y[~test])
            r[kind] = np.corrcoef(m.predict(X[test]), y[test])[0, 1]
        best = max(r, key=r.get)
        report.append(f"{d}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()) + f" -> best {best}")
        chosen[d] = {"ridge": make("ridge").fit(X, y), "best": make(best).fit(X, y), "best_kind": best}
    print(f"[{lang}] held-out NRC word correlation ({test.sum():,} words): " + " | ".join(report), flush=True)
    tables = {}
    for which in ("ridge", "best"):
        P = np.column_stack([chosen[d][which].predict(wv.vectors) for d in ("V", "A")]).astype(np.float32)
        tables[which] = P
    return tables, {d: chosen[d]["best_kind"] for d in ("V", "A")}


def weighted(p: np.ndarray, power: int) -> float:
    if power == 0:
        return float(p.mean())
    w = np.abs(p - 0.5) ** power
    s = w.sum()
    return float((w * p).sum() / s) if s > 0 else float(p.mean())


def features(data, vocabs, tables):
    out = []
    names = [f"{m}_{wname}_{d}" for m in ("ridge", "best") for wname in ("plain", "w1", "w2") for d in ("V", "A")]
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
            rows = []
            for s, t in zip(c["source"], c["clean_text"].fillna("")):
                l = LANG[s]
                idx = [vocabs[l][w] for w in TOKEN.findall(t.lower()) if w in vocabs[l]]
                row = []
                for m in ("ridge", "best"):
                    P = tables[l][m][idx] if idx else None
                    for power in (0, 1, 2):
                        for j in (0, 1):
                            row.append(weighted(P[:, j], power) if idx else 0.5)
                rows.append(row)
            df = pd.DataFrame(rows, columns=names, dtype="float32")
            df.insert(0, "split", split)
            df.insert(0, "id", c["id"].to_numpy())
            out.append(df)
    return pd.concat(out, ignore_index=True)


def main():
    data, nrc, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:6])
    t0 = time.time()
    cache = w2vdir / "w2v_weighting_features.parquet"
    if cache.exists():
        F = pd.read_parquet(cache)
    else:
        lexicons = load_lexicons(nrc)
        vocabs, tables = {}, {}
        for l in ("en", "fr"):
            wv = Word2Vec.load(str(w2vdir / f"w2v_{l}.model")).wv
            vocabs[l] = wv.key_to_index
            tables[l], kinds = mappings(wv, lexicons[l], l)
        F = features(data, vocabs, tables)
        F.to_parquet(cache, index=False)
        print(f"features ready ({time.time() - t0:.0f}s)", flush=True)

    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                                            chunksize=200_000)], ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(F, on=["id", "split"]).merge(extra, on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1

    rows = []
    for m in ("ridge", "best"):
        for wname in ("plain", "w1", "w2"):
            key = f"{m}_{wname}"
            Xtr = tr.assign(w2v_V=tr[f"{key}_V"], w2v_A=tr[f"{key}_A"])
            Xte = te.assign(w2v_V=te[f"{key}_V"], w2v_A=te[f"{key}_A"])
            for setting in ("standalone", "in S3"):
                if setting == "standalone":
                    p = FormulaModel({"valence": {"w2v_V": 1.0}, "arousal": {"w2v_A": 1.0}}).train(Xtr).predict(Xte)
                else:
                    p = EvidenceModel(best_weights(True)).train(Xtr).predict(Xte)
                    p[proc, 0] = 0.5
                r = Evaluator().evaluate(y, p, groups=te["source"])
                t = r.table
                rows.append({"setting": setting, "mapping": m, "weighting": wname, "mean": r.score,
                             "V CCC": t.loc["all", "valence_ccc"], "V pearson": t.loc["all", "valence_pearson"],
                             "A CCC": t.loc["all", "arousal_ccc"], "A pearson": t.loc["all", "arousal_pearson"],
                             **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES}})
                if setting == "in S3" and key != "ridge_plain":
                    pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                                  "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                        ftdir / f"submissions/submission_s3_w2v_{key}.csv", index=False)
    res = pd.DataFrame(rows).set_index(["setting", "mapping", "weighting"])
    res.to_csv(w2vdir / "w2v_weighting_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS vs LLM test labels\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
