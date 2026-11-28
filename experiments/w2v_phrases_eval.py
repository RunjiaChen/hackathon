"""Phrase tokens + CONTINUED training of the existing word2vec models, then repeat the best experiment.

Usage: python -I experiments/w2v_phrases_eval.py <data_dir> <nrc_vad_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Two pre-declared phrase schemes, both applied to the training corpora (runs/fasttext/corpus_*.txt):
  neg  targeted shifters: a negation/stance word is joined to the next content word (skipping up to two
       function words): "is not good" -> not_good, "contre le racisme" -> contre_racisme. Only pairs seen
       >= 5 times in training text are joined.
  gen  data-driven: gensim Phrases (min_count 20, threshold 10) joins any frequent word pair.
For each scheme: load runs/w2v/w2v_{lang}.model, add the phrase tokens to its vocabulary, train 3 more
epochs on the phrased corpus (existing vectors are the starting point). Then the same Ridge mapping to
NRC v2.1, the same speech averaging (speeches phrased the same way), and the leaderboard-best S3 model
(N-flip + word scores + 4 types + evidence weighting + short-exclamation flag) with the new scores.
LLM labels: evaluation only.
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from gensim.models.phrases import Phrases

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel, NegationFormulaModel  # noqa: E402
from ft_score import LANG, TOKEN, load_lexicons  # noqa: E402
from w2v_eval import mapping  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

SHIFTERS = {
    "en": {"not", "t", "no", "never", "without", "against", "stop", "prevent", "end", "fight", "oppose",
           "combat", "lack", "nor"},
    "fr": {"pas", "jamais", "sans", "contre", "aucun", "aucune", "rien", "ni", "combattre", "empêcher", "refuser"},
}
FUNCTION = {
    "en": {"the", "a", "an", "to", "of", "be", "been", "being", "that", "this", "these", "those", "it", "is", "are",
           "was", "were", "any", "very", "so", "too", "all", "my", "our", "their", "his", "her", "its", "your"},
    "fr": {"le", "la", "les", "l", "de", "des", "du", "d", "un", "une", "à", "au", "aux", "ce", "cet", "cette", "ces",
           "être", "été", "très", "si", "trop", "tout", "toute", "tous", "toutes", "son", "sa", "ses", "leur", "leurs",
           "notre", "nos", "votre", "vos", "en", "y", "se", "s", "est", "sont"},
}
SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def neg_pairs(tokens, lang):
    """Yield (i_shifter, i_target) for each shifter followed (within 2 function words) by a content word."""
    sh, fn = SHIFTERS[lang], FUNCTION[lang]
    for i, w in enumerate(tokens):
        if w in sh:
            for j in range(i + 1, min(i + 4, len(tokens))):
                if tokens[j] in fn:
                    continue
                if tokens[j] not in sh:
                    yield i, j
                break


def apply_neg(tokens, lang, keep):
    out, skip_to = [], -1
    pairs = {i: j for i, j in neg_pairs(tokens, lang) if f"{tokens[i]}_{tokens[j]}" in keep}
    i = 0
    while i < len(tokens):
        if i in pairs:
            j = pairs[i]
            out.append(f"{tokens[i]}_{tokens[j]}")
            i = j + 1
        else:
            out.append(tokens[i])
            i += 1
    return out


def build(scheme, lang, ftdir: Path, w2vdir: Path):
    """Phrase the corpus, continue training the existing model; return (model, phraser)."""
    corpus = ftdir / f"corpus_{lang}.txt"
    phrased = w2vdir / f"corpus_{lang}_{scheme}.txt"
    model_path = w2vdir / f"w2v{scheme}_{lang}.model"
    t0 = time.time()
    if scheme == "neg":
        cnt = Counter()
        with open(corpus, encoding="utf-8") as f:
            for line in f:
                toks = line.split()
                cnt.update(f"{toks[i]}_{toks[j]}" for i, j in neg_pairs(toks, lang))
        keep = {p for p, c in cnt.items() if c >= 5}
        phraser = lambda toks: apply_neg(toks, lang, keep)  # noqa: E731
        info = f"{len(keep):,} shifter phrases kept (of {len(cnt):,})"
    else:
        with open(corpus, encoding="utf-8") as f:
            ph = Phrases((line.split() for line in f), min_count=20, threshold=10, delimiter="_")
        frozen = ph.freeze()
        phraser = lambda toks: frozen[toks]  # noqa: E731
        info = f"{len(frozen.phrasegrams):,} generic phrases"
    if not model_path.exists():
        with open(corpus, encoding="utf-8") as f, open(phrased, "w", encoding="utf-8") as g:
            for line in f:
                g.write(" ".join(phraser(line.split())) + "\n")
        m = Word2Vec.load(str(w2vdir / f"w2v_{lang}.model"))
        n_before = len(m.wv.key_to_index)
        m.build_vocab(corpus_file=str(phrased), update=True)
        m.train(corpus_file=str(phrased), total_examples=m.corpus_count, total_words=m.corpus_total_words, epochs=3)
        m.save(str(model_path))
        phrased.unlink()                                   # save disk: the phrased corpus is not needed after
        print(f"[{scheme}/{lang}] {info}; vocab {n_before:,} -> {len(m.wv.key_to_index):,}; "
              f"continued 3 epochs in {time.time() - t0:.0f}s", flush=True)
    else:
        m = Word2Vec.load(str(model_path))
        print(f"[{scheme}/{lang}] {info}; loaded continued model", flush=True)
    return m, phraser


def features(data: Path, tables, phrasers, name) -> pd.DataFrame:
    out = []
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
            V, A = [], []
            for s, t in zip(c["source"], c["clean_text"].fillna("")):
                l = LANG[s]
                toks = phrasers[l](TOKEN.findall(t.lower()))
                sc = [tables[l][w] for w in toks if w in tables[l]]
                V.append(np.mean([x[0] for x in sc]) if sc else 0.5)
                A.append(np.mean([x[1] for x in sc]) if sc else 0.5)
            out.append(pd.DataFrame({"id": c["id"].to_numpy(), "split": split, f"{name}_V": V, f"{name}_A": A}))
    return pd.concat(out, ignore_index=True)


def main():
    data, nrc, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:6])
    lexicons = load_lexicons(nrc)
    feats = []
    for scheme in ("neg", "gen"):
        cache = w2vdir / f"w2v{scheme}_features.parquet"
        if cache.exists():
            feats.append(pd.read_parquet(cache))
            continue
        tables, phrasers = {}, {}
        for l in ("en", "fr"):
            m, phrasers[l] = build(scheme, l, ftdir, w2vdir)
            tables[l] = mapping(m.wv, lexicons[l], f"{scheme}/{l}")
        probes = {"en": ["not_good", "not_acceptable", "not_happy", "against_racism", "stop_violence", "no_doubt",
                         "prime_minister", "good"],
                  "fr": ["pas_efficace", "pas_acceptable", "contre_racisme", "sans_doute", "pas_bon", "bon"]}
        for l, ws in probes.items():
            print(f"  [{scheme}/{l}] " + ", ".join(
                f"{w}: V {tables[l][w][0]:.2f} A {tables[l][w][1]:.2f}" if w in tables[l] else f"{w}: -"
                for w in ws), flush=True)
        F = features(data, tables, phrasers, f"w2v{scheme}")
        F.to_parquet(cache, index=False)
        feats.append(F)

    # ---- evaluation inside the leaderboard-best S3 model
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                                            chunksize=200_000)], ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
         .merge(extra, on=["id", "split"]))
    for F in feats:
        D = D.merge(F, on=["id", "split"])
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1

    rows = []
    for name, col in (("word2vec (current)", "w2v"), ("word2vec + shifter phrases", "w2vneg"),
                      ("word2vec + generic phrases", "w2vgen")):
        Xtr = tr.assign(w2v_V=tr[f"{col}_V"], w2v_A=tr[f"{col}_A"])   # S3 reads w2v_V / w2v_A
        Xte = te.assign(w2v_V=te[f"{col}_V"], w2v_A=te[f"{col}_A"])
        for setting in ("standalone", "in S3 (current best)"):
            if setting == "standalone":
                p = FormulaModel({"valence": {"w2v_V": 1.0}, "arousal": {"w2v_A": 1.0}}).train(Xtr).predict(Xte)
            else:
                p = EvidenceModel(best_weights(True)).train(Xtr).predict(Xte)
                p[proc, 0] = 0.5
            r = Evaluator().evaluate(y, p, groups=te["source"])
            t = r.table
            rows.append({"setting": setting, "word scores": name, "mean": r.score,
                         "valence": t.loc["all", "valence_ccc"], "arousal": t.loc["all", "arousal_ccc"],
                         **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
                         **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}})
            if col != "w2v" and setting != "standalone":
                pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                              "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                    ftdir / f"submissions/submission_s3_{col}.csv", index=False)
    res = pd.DataFrame(rows).set_index(["setting", "word scores"])
    res.to_csv(w2vdir / "phrases_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS (CCC vs LLM test labels)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
