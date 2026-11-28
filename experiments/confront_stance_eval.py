"""Fixes for the two systematic failure sources found by failure_tags.py.

Usage: python -I experiments/confront_stance_eval.py <data_dir> <nrc_vad_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

Source 1, direct confrontation scored too positive and too calm:
  F1  confront flag: second person (vous/votre/vos | you/your) AND ('?' or '!') AND <= 30 words
      -> valence -1, arousal +1
  F2  second-person density: the organisers' en_pronoun_you_density (computed on the English translation,
      so it covers both languages) -> valence -1, arousal +1
Source 2, negative words expressing a positive stance scored too negative:
  F3  stance flip: in the word2vec valence average, a word with predicted valence < 0.5 that follows a stance
      word within 3 tokens is flipped around neutral (v -> 1 - v):
        fr: contre, lutter, combattre, empêcher, condamner, condamne     en: against, condemn, fight, oppose,
            prevent, stop, end, combat, tackle
Pre-declared candidates inside S3: F1, F2, F3, F1+F3, F1+F2+F3. LLM labels: evaluation only.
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
from vapred import Evaluator  # noqa: E402
from ft_score import LANG, TOKEN, load_lexicons  # noqa: E402
from w2v_eval import mapping  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

I = re.IGNORECASE
SECOND = re.compile(r"\b(vous|votre|vos|you|your|yours)\b", I)
PUNCT = re.compile(r"[?!]")
STANCE = {"fr": {"contre", "lutter", "combattre", "empêcher", "condamner", "condamne"},
          "en": {"against", "condemn", "fight", "oppose", "prevent", "stop", "end", "combat", "tackle"}}
SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def scores(text, lang, table):
    toks = TOKEN.findall(text.lower())
    pv, pv_flip, last_stance = [], [], -10
    for i, w in enumerate(toks):
        if w in STANCE[lang]:
            last_stance = i
        p = table.get(w)
        if p is None:
            continue
        v = p[0]
        pv.append(v)
        pv_flip.append(1.0 - v if (v < 0.5 and 0 < i - last_stance <= 3) else v)
    if not pv:
        return 0.5, 0.5, False
    return float(np.mean(pv)), float(np.mean(pv_flip)), any(w in STANCE[lang] for w in toks)


def main():
    data, nrc, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:6])
    cache = w2vdir / "confront_stance_features.parquet"
    if cache.exists():
        F = pd.read_parquet(cache)
    else:
        lexicons = load_lexicons(nrc)
        tables = {l: mapping(Word2Vec.load(str(w2vdir / f"w2v_{l}.model")).wv, lexicons[l], l) for l in ("en", "fr")}
        out = []
        for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
            for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
                texts = c["clean_text"].fillna("")
                r = [scores(t, LANG[s], tables[LANG[s]]) for s, t in zip(c["source"], texts)]
                df = pd.DataFrame(r, columns=["plainV", "flipV", "has_stance"])
                nw = texts.str.split().str.len()
                df["confront"] = [(bool(SECOND.search(t)) and bool(PUNCT.search(t)) and n <= 30)
                                  for t, n in zip(texts, nw)]
                df["confront"] = df["confront"].astype("float32")
                df.insert(0, "split", split)
                df.insert(0, "id", c["id"].to_numpy())
                out.append(df)
        F = pd.concat(out, ignore_index=True)
        F.to_parquet(cache, index=False)

    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "nrc_hit_count_log", "exclamation_present",
                                                              "en_pronoun_you_density"], chunksize=200_000)],
                      ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
         .merge(F, on=["id", "split"]).merge(extra, on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    print("test coverage: confront flag " + ", ".join(f"{s} {te.loc[te.source == s, 'confront'].mean():.1%}" for s in SOURCES)
          + f"; stance word present {te['has_stance'].mean():.1%}")
    print(f"check: our plain word2vec valence matches the cached one: r = {np.corrcoef(te.plainV, te.w2v_V)[0, 1]:.4f}")
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1
    conf = te["confront"].to_numpy() == 1
    stance = te["has_stance"].to_numpy()

    def run(f1=False, f2=False, f3=False):
        w = best_weights(True)
        if f1:
            w["valence"]["confront"] = -1.0
            w["arousal"]["confront"] = 1.0
        if f2:
            w["valence"]["en_pronoun_you_density"] = -1.0
            w["arousal"]["en_pronoun_you_density"] = 1.0
        Xtr, Xte = tr, te
        if f3:
            Xtr, Xte = tr.assign(w2v_V=tr["flipV"]), te.assign(w2v_V=te["flipV"])
        p = EvidenceModel(w).train(Xtr).predict(Xte)
        p[proc, 0] = 0.5
        return p

    cands = {"S3 (current best)": {}, "F1 confront flag": {"f1": True}, "F2 second-person density": {"f2": True},
             "F3 stance flip": {"f3": True}, "F1 + F3": {"f1": True, "f3": True},
             "F1 + F2 + F3": {"f1": True, "f2": True, "f3": True}}
    rows = []
    for name, kw in cands.items():
        p = run(**kw)
        r = Evaluator().evaluate(y, p)
        rows.append({"candidate": name, "mean": r.score, "V CCC": r.table.loc["all", "valence_ccc"],
                     "A CCC": r.table.loc["all", "arousal_ccc"],
                     "V CCC confront rows": Evaluator().evaluate(y[conf], p[conf]).table.loc["all", "valence_ccc"],
                     "A CCC confront rows": Evaluator().evaluate(y[conf], p[conf]).table.loc["all", "arousal_ccc"],
                     "V CCC stance rows": Evaluator().evaluate(y[stance], p[stance]).table.loc["all", "valence_ccc"]})
        if kw:
            slug = name.split()[0].lower() if "+" not in name else name.replace(" ", "").replace("+", "_").lower()
            pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                ftdir / f"submissions/submission_s3_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "confront_stance_results.csv")
    pd.set_option("display.width", 240)
    print(f"\nRESULTS vs LLM test labels (confront rows {conf.mean():.1%} of test, stance rows {stance.mean():.1%})\n"
          + res.round(3).to_string())


if __name__ == "__main__":
    main()
