"""VADER-style contrast rule on the word2vec word scores.

Usage: python -I experiments/contrast_eval.py <data_dir> <nrc_vad_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Within each sentence (split on . ! ? ;), find the LAST contrast word
  en: but, however, yet, nevertheless, nonetheless      fr: mais, cependant, pourtant, toutefois, néanmoins
Words before it count 0.5x, words after it 1.5x in the speech's weighted mean of word2vec word scores
(VADER's published weights, not tuned). Sentences without a contrast word count 1x.
Only our own word2vec scores change (the organisers' NRC columns are whole-speech aggregates).
Pre-declared: C1 = contrast-weighted valence only; C2 = valence and arousal. Inside S3 and standalone.
LLM labels: evaluation only.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel  # noqa: E402
from ft_score import LANG, TOKEN, load_lexicons  # noqa: E402
from w2v_eval import mapping  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

CONTRAST = {"en": {"but", "however", "yet", "nevertheless", "nonetheless"},
            "fr": {"mais", "cependant", "pourtant", "toutefois", "néanmoins"}}
SENT = re.compile(r"[.!?;]+")
SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def speech_scores(text, lang, table):
    """(plain V, plain A, contrast V, contrast A, has_contrast)."""
    vals, wts, has = [], [], False
    for sent in SENT.split(text.lower()):
        toks = TOKEN.findall(sent)
        pos = max((i for i, w in enumerate(toks) if w in CONTRAST[lang]), default=-1)
        has |= pos >= 0
        for i, w in enumerate(toks):
            p = table.get(w)
            if p is None:
                continue
            vals.append(p)
            wts.append(1.0 if pos < 0 else (0.5 if i < pos else (1.5 if i > pos else 0.0)))
    if not vals:
        return 0.5, 0.5, 0.5, 0.5, has
    P = np.asarray(vals)
    w = np.asarray(wts)
    plain = P.mean(axis=0)
    con = (P * w[:, None]).sum(axis=0) / w.sum() if w.sum() > 0 else plain
    return plain[0], plain[1], con[0], con[1], has


def main():
    data, nrc, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:6])
    cache = w2vdir / "contrast_features.parquet"
    if cache.exists():
        F = pd.read_parquet(cache)
    else:
        lexicons = load_lexicons(nrc)
        tables = {l: mapping(Word2Vec.load(str(w2vdir / f"w2v_{l}.model")).wv, lexicons[l], l) for l in ("en", "fr")}
        out = []
        for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
            for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
                r = [speech_scores(t, LANG[s], tables[LANG[s]]) for s, t in zip(c["source"], c["clean_text"].fillna(""))]
                df = pd.DataFrame(r, columns=["plain_V", "plain_A", "con_V", "con_A", "has_contrast"])
                df.insert(0, "split", split)
                df.insert(0, "id", c["id"].to_numpy())
                out.append(df)
        F = pd.concat(out, ignore_index=True)
        F.to_parquet(cache, index=False)
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                                            chunksize=200_000)], ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(F, on=["id", "split"]).merge(extra, on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    print("speeches with a contrast word (test): " + ", ".join(
        f"{s} {te.loc[te.source == s, 'has_contrast'].mean():.1%}" for s in SOURCES))
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1
    has = te["has_contrast"].to_numpy()

    variants = {"plain (current)": ("plain_V", "plain_A"), "C1 contrast valence": ("con_V", "plain_A"),
                "C2 contrast valence + arousal": ("con_V", "con_A")}
    rows = []
    for name, (vc, ac) in variants.items():
        Xtr, Xte = tr.assign(w2v_V=tr[vc], w2v_A=tr[ac]), te.assign(w2v_V=te[vc], w2v_A=te[ac])
        for setting in ("standalone", "in S3"):
            if setting == "standalone":
                p = FormulaModel({"valence": {"w2v_V": 1.0}, "arousal": {"w2v_A": 1.0}}).train(Xtr).predict(Xte)
            else:
                p = EvidenceModel(best_weights(True)).train(Xtr).predict(Xte)
                p[proc, 0] = 0.5
            r = Evaluator().evaluate(y, p)
            rc = Evaluator().evaluate(y[has], p[has])
            rows.append({"setting": setting, "variant": name, "mean": r.score,
                         "V CCC": r.table.loc["all", "valence_ccc"], "A CCC": r.table.loc["all", "arousal_ccc"],
                         "V CCC (contrast speeches)": rc.table.loc["all", "valence_ccc"],
                         "A CCC (contrast speeches)": rc.table.loc["all", "arousal_ccc"]})
            if setting == "in S3" and not name.startswith("plain"):
                pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                              "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                    ftdir / f"submissions/submission_s3_contrast_{name.split()[0].lower()}.csv", index=False)
    res = pd.DataFrame(rows).set_index(["setting", "variant"])
    res.to_csv(w2vdir / "contrast_results.csv")
    pd.set_option("display.width", 240)
    print(f"\nRESULTS vs LLM test labels (contrast speeches = {has.mean():.0%} of test)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
