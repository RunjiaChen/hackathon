"""Swap fastText for word2vec and repeat the best experiment.

Usage: python -I experiments/w2v_eval.py <data_dir> <nrc_vad_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Identical to the FT-3 route except the word vectors: gensim Word2Vec (skip-gram, 100 dims, window 5,
min_count 5, 5 epochs) trained on the SAME training corpora (runs/fasttext/corpus_{en,fr}.txt).
word2vec has no word pieces: words seen < 5 times have no vector. So
  - the NRC mapping (Ridge, vector -> V/A) is fitted on lexicon words that are in the vocabulary;
  - a speech's w2v_V / w2v_A = mean predicted score over its in-vocabulary tokens (0.5 if none).
Evaluated standalone and inside the leaderboard-best model (N-flip + word scores + 4 speech types),
next to the FT-3 versions. LLM labels for evaluation only.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel, NegationFormulaModel  # noqa: E402
from vapred.model import negation_weights  # noqa: E402
from ft_score import LANG, TOKEN, load_lexicons  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def train(ftdir: Path, w2vdir: Path):
    w2vdir.mkdir(parents=True, exist_ok=True)
    models = {}
    for l in ("en", "fr"):
        path = w2vdir / f"w2v_{l}.model"
        if path.exists():
            models[l] = Word2Vec.load(str(path))
            continue
        t0 = time.time()
        m = Word2Vec(corpus_file=str(ftdir / f"corpus_{l}.txt"), vector_size=100, window=5, min_count=5,
                     epochs=5, sg=1, workers=10, seed=0)
        m.save(str(path))
        models[l] = m
        print(f"w2v_{l}: vocab {len(m.wv.key_to_index):,}, trained in {time.time() - t0:.0f}s", flush=True)
    return models


def mapping(wv, lex: pd.DataFrame, lang: str):
    words = [w for w in lex.index if w in wv.key_to_index]
    X = np.stack([wv[w] for w in words])
    rng = np.random.default_rng(0)
    test = rng.random(len(words)) < 0.2
    alphas = np.logspace(-1, 3, 9)
    rep, maps = [], {}
    for d in ("V", "A"):
        y = lex.loc[words, d].to_numpy()
        m = RidgeCV(alphas=alphas).fit(X[~test], y[~test])
        rep.append(f"{d}: r={np.corrcoef(m.predict(X[test]), y[test])[0, 1]:.3f}")
        maps[d] = RidgeCV(alphas=alphas).fit(X, y)
    print(f"[{lang}] {len(words):,} of {len(lex):,} lexicon words have a word2vec vector; held-out (in-vocab) "
          + "  ".join(rep), flush=True)
    P = np.column_stack([maps[d].predict(wv.vectors) for d in ("V", "A")])
    return dict(zip(wv.index_to_key, map(tuple, P)))


def features(data: Path, tables: dict) -> pd.DataFrame:
    out = []
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
            V, A, cov = [], [], []
            for s, t in zip(c["source"], c["clean_text"].fillna("")):
                tab = tables[LANG[s]]
                toks = TOKEN.findall(t.lower())
                sc = [tab[w] for w in toks if w in tab]
                V.append(np.mean([x[0] for x in sc]) if sc else 0.5)
                A.append(np.mean([x[1] for x in sc]) if sc else 0.5)
                cov.append(len(sc) / len(toks) if toks else 0.0)
            out.append(pd.DataFrame({"id": c["id"].to_numpy(), "split": split, "w2v_V": V, "w2v_A": A,
                                     "w2v_coverage": cov}))
    return pd.concat(out, ignore_index=True)


def main():
    data, nrc, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:6])
    t0 = time.time()
    models = train(ftdir, w2vdir)
    cache = w2vdir / "w2v_features.parquet"
    if cache.exists():
        W = pd.read_parquet(cache)
    else:
        lexicons = load_lexicons(nrc)
        tables = {l: mapping(models[l].wv, lexicons[l], l) for l in ("en", "fr")}
        for l, probe in (("en", ["honourable", "brexit", "shameful", "war", "obamacare"]),
                         ("fr", ["scandaleux", "honte", "guerre", "macronie", "défavorable"])):
            print(f"  [{l}] " + ", ".join(f"{w}: V {tables[l][w][0]:.2f} A {tables[l][w][1]:.2f}" if w in tables[l]
                                          else f"{w}: (no vector)" for w in probe), flush=True)
        W = features(data, tables)
        W.to_parquet(cache, index=False)
    print(f"features ready ({time.time() - t0:.0f}s); share of tokens with a word2vec vector: "
          f"median {W['w2v_coverage'].median():.1%}", flush=True)

    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    D = pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"]).merge(W, on=["id", "split"])
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()

    def best(feat):
        w = negation_weights()
        return {"valence": {**w["valence"], f"{feat}_V": 1.0, "type_tribute": 1.0, "type_approval": 1.0,
                            "type_protest": -1.0},
                "arousal": {**w["arousal"], f"{feat}_A": 1.0, "type_protest": 1.0, "type_procedural": -1.0}}

    rows, out = [], ftdir / "submissions"
    for feat in ("ft3", "w2v"):
        for setting in ("standalone", "best model (N-flip + scores + 4 types)"):
            if setting == "standalone":
                p = FormulaModel({"valence": {f"{feat}_V": 1.0}, "arousal": {f"{feat}_A": 1.0}}).train(tr).predict(te)
            else:
                p = NegationFormulaModel(best(feat), negation="flip").train(tr).predict(te)
                p[te["type_procedural"].to_numpy() == 1, 0] = 0.5
            r = Evaluator().evaluate(y, p, groups=te["source"])
            t = r.table
            rows.append({"setting": setting, "word vectors": "fastText" if feat == "ft3" else "word2vec",
                         "mean": r.score, "valence": t.loc["all", "valence_ccc"], "arousal": t.loc["all", "arousal_ccc"],
                         **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
                         **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}})
            if feat == "w2v":
                slug = "alone" if setting == "standalone" else "best"
                pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                              "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(out / f"submission_w2v_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index(["setting", "word vectors"])
    res.to_csv(w2vdir / "w2v_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS (CCC vs LLM test labels)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
