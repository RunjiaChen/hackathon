"""Score words (or whole speeches) by their k nearest NRC lexicon words in fastText space.

Usage: python -I experiments/knn_eval.py <data_dir> <nrc_vad_dir> <ft_dir> <llm_submission.csv>

Instead of a regression from word vector to score (FT-3), "predict" the k lexicon words closest to
a vector (cosine similarity) and average their human NRC ratings. Two pre-declared ways:
  knn{k}   per word: each token gets the mean V/A of its k nearest lexicon words; speech = mean
           over its tokens (same aggregation as FT-3). A lexicon word's nearest neighbour is itself.
  sknn{k}  per speech: average the speech's (unit-length) word vectors into one vector, take its
           k nearest lexicon words, average their V/A.
k = 3 and 5. Lexicons, tokens and fastText models are exactly those of ft_score.py.
Evaluated standalone and swapped for FT-3 inside the best model; LLM labels for evaluation only.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import FastText

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel, NegationFormulaModel  # noqa: E402
from vapred.model import negation_weights  # noqa: E402
from ft_score import LANG, TOKEN, load_lexicons  # noqa: E402

KS = (3, 5)
SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def unit(M: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return (M / np.where(n > 0, n, 1)).astype(np.float32)


def topk(Q: np.ndarray, L: np.ndarray, k: int, batch: int = 2048) -> np.ndarray:
    """Indices of the k most cosine-similar rows of L for each row of Q (both unit-length),
    sorted from most to least similar."""
    out = np.empty((len(Q), k), dtype=np.int32)
    for s in range(0, len(Q), batch):
        S = Q[s:s + batch] @ L.T
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1)
        out[s:s + batch] = np.take_along_axis(idx, order, axis=1)
    return out


def tokenize_all(data: Path):
    """Per language: token vocabulary and, per speech, an array of token indices."""
    vocab = {"en": {}, "fr": {}}
    speeches = []                                    # (id, split, source, lang, token ids)
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
            for i, s, t in zip(c["id"], c["source"], c["clean_text"].fillna("")):
                l = LANG[s]
                v = vocab[l]
                ids = [v.setdefault(w, len(v)) for w in TOKEN.findall(t.lower())]
                speeches.append((i, split, s, l, np.asarray(ids, dtype=np.int32)))
    return vocab, speeches


def main():
    data, nrc, ftdir, llm_path = map(Path, sys.argv[1:5])
    t0 = time.time()
    cache = ftdir / "knn_features.parquet"
    if cache.exists():
        K = pd.read_parquet(cache)
    else:
        lexicons = load_lexicons(nrc)
        vocab, speeches = tokenize_all(data)
        print(f"tokenised {len(speeches):,} speeches ({time.time() - t0:.0f}s); distinct tokens: "
              f"en {len(vocab['en']):,}  fr {len(vocab['fr']):,}", flush=True)
        feats = {}
        for l in ("en", "fr"):
            wv = FastText.load(str(ftdir / f"ft_{l}.model")).wv
            lex = lexicons[l]
            L = unit(np.stack([wv[w] for w in lex.index]))
            S = lex[["V", "A"]].to_numpy(np.float32)
            words = list(vocab[l])
            T = unit(np.stack([wv[w] for w in words]))           # word pieces cover unseen words
            nn = topk(T, L, max(KS))
            word_score = {k: S[nn[:, :k]].mean(axis=1) for k in KS}   # (n_tokens, 2)
            for probe in ({"en": ["honourable", "brexit", "filibuster", "shameful", "war"],
                           "fr": ["scandaleux", "défavorable", "macronie", "honte", "guerre"]}[l]):
                if probe in vocab[l]:
                    j = vocab[l][probe]
                    print(f"  [{l}] {probe:12s} -> " + ", ".join(lex.index[nn[j, :5]])
                          + f"   | k=3 V {word_score[3][j, 0]:.2f} A {word_score[3][j, 1]:.2f}"
                          f" | k=5 V {word_score[5][j, 0]:.2f} A {word_score[5][j, 1]:.2f}", flush=True)
            mine = [sp for sp in speeches if sp[3] == l]
            n = len(mine)
            out = {f"{p}{k}_{d}": np.full(n, 0.5, np.float32) for p in ("knn", "sknn") for k in KS for d in "VA"}
            svec = np.zeros((n, T.shape[1]), np.float32)
            for r, sp in enumerate(mine):
                ids = sp[4]
                if len(ids):
                    for k in KS:
                        m = word_score[k][ids].mean(axis=0)
                        out[f"knn{k}_V"][r], out[f"knn{k}_A"][r] = m
                    svec[r] = T[ids].mean(axis=0)
            has = np.linalg.norm(svec, axis=1) > 0
            snn = topk(unit(svec[has]), L, max(KS))
            for k in KS:
                m = S[snn[:, :k]].mean(axis=1)
                out[f"sknn{k}_V"][has], out[f"sknn{k}_A"][has] = m[:, 0], m[:, 1]
            feats[l] = pd.DataFrame({"id": [sp[0] for sp in mine], "split": [sp[1] for sp in mine], **out})
            print(f"[{l}] features done ({time.time() - t0:.0f}s)", flush=True)
        K = pd.concat(feats.values(), ignore_index=True)
        K.to_parquet(cache, index=False)

    # ---- evaluation
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    D = pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"]).merge(K, on=["id", "split"])
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()

    def best(feat):                       # leaderboard-best model (0.43 / 0.40) with FT-3 swapped
        w = negation_weights()
        return {"valence": {**w["valence"], f"{feat}_V": 1.0, "type_tribute": 1.0, "type_approval": 1.0,
                            "type_protest": -1.0},
                "arousal": {**w["arousal"], f"{feat}_A": 1.0, "type_protest": 1.0, "type_procedural": -1.0}}

    rows, out = [], ftdir / "submissions"
    for feat in ("ft3", "knn3", "knn5", "sknn3", "sknn5"):
        for setting in ("standalone", "in best model"):
            if setting == "standalone":
                p = FormulaModel({"valence": {f"{feat}_V": 1.0}, "arousal": {f"{feat}_A": 1.0}}).train(tr).predict(te)
            else:
                p = NegationFormulaModel(best(feat), negation="flip").train(tr).predict(te)
                p[te["type_procedural"].to_numpy() == 1, 0] = 0.5
            r = Evaluator().evaluate(y, p, groups=te["source"])
            t = r.table
            rows.append({"word scores": feat, "setting": setting, "mean": r.score,
                         "valence": t.loc["all", "valence_ccc"], "arousal": t.loc["all", "arousal_ccc"],
                         **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
                         **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}})
            slug = f"{feat}_{'alone' if setting == 'standalone' else 'best'}"
            pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(out / f"submission_knn_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index(["setting", "word scores"]).sort_index()
    res.to_csv(ftdir / "knn_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS (CCC vs LLM test labels)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
