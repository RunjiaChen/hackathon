"""Route 1, steps 2-4: map fastText word vectors to NRC VAD, score speeches, evaluate.

Supervision = NRC word scores only (never LLM labels). LLM test labels are used for evaluation.

Usage: python -I experiments/ft_score.py <data_dir> <nrc_vad_dir> <ft_dir> <llm_submission.csv>

Lexicons
  en: NRC VAD v2.1 unigrams, rescaled from [-1, 1] to [0, 1] (the version the organisers used).
  fr: NRC VAD v1 French translations, joined via their English word to the v2.1 scores, so both
      languages share one scale. Multi-word translations are dropped; duplicates are averaged.

Speech-level features (pre-declared)
  ft1  mean of TRUE lexicon scores over lexicon-matched tokens (0.5 if none)
  ft2  mean over all tokens of: true lexicon score if the word has one, else fastText-predicted
  ft3  mean over all tokens of the fastText-predicted score (domain-adapted lexicon)
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import FastText
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import DEFAULT_WEIGHTS, Evaluator, FormulaModel, NegationFormulaModel  # noqa: E402
from vapred.model import negation_weights  # noqa: E402

LANG = {"uk_commons": "en", "us_congress": "en", "assemblee": "fr", "senat": "fr"}
TOKEN = re.compile(r"[^\W\d_]+")
WORD_ONLY = re.compile(r"^[^\W\d_]+$")
DIMS = ("V", "A")


def load_lexicons(nrc: Path) -> dict[str, pd.DataFrame]:
    v2 = pd.read_csv(nrc / "v2.1/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt",
                     sep="\t", keep_default_na=False)
    v2 = v2.rename(columns={"term": "en", "valence": "V", "arousal": "A", "dominance": "D"})
    v2[["V", "A", "D"]] = (v2[["V", "A", "D"]] + 1) / 2
    v2["en"] = v2["en"].str.lower()
    en = v2[v2["en"].str.match(WORD_ONLY)].groupby("en")[["V", "A"]].mean()

    fr = pd.read_csv(nrc / "v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt",
                     sep="\t", keep_default_na=False)
    fr = fr.rename(columns={"English Word": "en", "French Word": "fr"})[["en", "fr"]]
    fr["en"], fr["fr"] = fr["en"].str.lower(), fr["fr"].str.lower().str.strip()
    fr = fr[fr["fr"].str.match(WORD_ONLY)].merge(en, left_on="en", right_index=True)
    fr = fr.groupby("fr")[["V", "A"]].mean()
    print(f"lexicon words: en {len(en):,}  fr {len(fr):,}", flush=True)
    return {"en": en, "fr": fr}


def fit_mapping(wv, lex: pd.DataFrame, lang: str, seed: int = 0):
    """Ridge from word vector -> V, A. Reports held-out correlation on 20% of lexicon words."""
    words = lex.index.to_numpy()
    X = np.stack([wv[w] for w in words])
    in_vocab = np.array([w in wv.key_to_index for w in words])
    rng = np.random.default_rng(seed)
    test = rng.random(len(words)) < 0.2
    alphas = np.logspace(-1, 3, 9)
    report = {}
    for d in DIMS:
        y = lex[d].to_numpy()
        m = RidgeCV(alphas=alphas).fit(X[~test], y[~test])
        p = m.predict(X[test])
        report[d] = {"all": np.corrcoef(p, y[test])[0, 1],
                     "in_vocab": np.corrcoef(p[in_vocab[test]], y[test][in_vocab[test]])[0, 1],
                     "alpha": m.alpha_}
    print(f"[{lang}] held-out lexicon words ({test.sum():,}; {in_vocab.mean():.0%} of lexicon in corpus vocab): "
          + "  ".join(f"{d}: r={r['all']:.3f} (in-vocab r={r['in_vocab']:.3f}, alpha={r['alpha']:g})"
                      for d, r in report.items()), flush=True)
    return {d: RidgeCV(alphas=alphas).fit(X, lex[d].to_numpy()) for d in DIMS}


class Scorer:
    """Per-language word table: word -> (true V, true A or NaN, predicted V, predicted A)."""

    def __init__(self, wv, lex, maps):
        self.wv, self.maps = wv, maps
        self.true = lex.to_dict("index")
        vocab = list(wv.key_to_index)
        P = np.column_stack([maps[d].predict(wv.vectors) for d in DIMS])
        self.pred = dict(zip(vocab, map(tuple, P)))

    def predicted(self, w):
        p = self.pred.get(w)
        if p is None:                           # rare word: build its vector from word pieces
            v = self.wv[w][None, :]
            p = self.pred[w] = tuple(float(self.maps[d].predict(v)[0]) for d in DIMS)
        return p

    def features(self, text: str) -> list[float]:
        toks = TOKEN.findall(text.lower())
        if not toks:
            return [0.5] * 6
        tv, ta, ev, ea, pv, pa = [], [], [], [], [], []
        for w in toks:
            p = self.predicted(w)
            t = self.true.get(w)
            pv.append(p[0]); pa.append(p[1])
            if t is not None:
                tv.append(t["V"]); ta.append(t["A"]); ev.append(t["V"]); ea.append(t["A"])
            else:
                ev.append(p[0]); ea.append(p[1])
        return [np.mean(tv) if tv else 0.5, np.mean(ta) if ta else 0.5,
                np.mean(ev), np.mean(ea), np.mean(pv), np.mean(pa)]


FT_COLS = ["ft1_V", "ft1_A", "ft2_V", "ft2_A", "ft3_V", "ft3_A"]


def build_features(path: Path, scorers, provided: list[str]) -> pd.DataFrame:
    out = []
    for c in pd.read_csv(path, usecols=sorted(set(["id", "source", "clean_text"] + provided)),
                         chunksize=100_000):
        feats = [scorers[LANG[s]].features(t) for s, t in zip(c["source"], c["clean_text"].fillna(""))]
        f = pd.DataFrame(feats, columns=FT_COLS, index=c.index, dtype="float32")
        out.append(pd.concat([c.drop(columns="clean_text"), f], axis=1))
    return pd.concat(out, ignore_index=True)


def show_words(scorers, lexicons):
    for lang, probe in [("en", ["honourable", "gentleman", "friend", "war", "tax", "cancer",
                                "shameful", "disgraceful", "brexit", "filibuster", "obamacare"]),
                        ("fr", ["honorable", "scandaleux", "honte", "guerre", "impôt", "bravo",
                                "mensonge", "macronie", "défavorable", "amendement"])]:
        rows = []
        for w in probe:
            t = scorers[lang].true.get(w)
            p = scorers[lang].predicted(w)
            rows.append({"word": w, "lexicon V": t["V"] if t else np.nan, "predicted V": p[0],
                         "lexicon A": t["A"] if t else np.nan, "predicted A": p[1]})
        print(f"\n[{lang}] example words (NaN = not in lexicon):\n"
              + pd.DataFrame(rows).round(2).to_string(index=False))


def main():
    data, nrc, ftdir, llm_path = map(Path, sys.argv[1:5])
    t0 = time.time()
    lexicons = load_lexicons(nrc)
    scorers = {}
    for lang in ("en", "fr"):
        wv = FastText.load(str(ftdir / f"ft_{lang}.model")).wv
        scorers[lang] = Scorer(wv, lexicons[lang], fit_mapping(wv, lexicons[lang], lang))
    show_words(scorers, lexicons)

    provided = sorted(set(FormulaModel().requires) | set(NegationFormulaModel().requires))
    cache = ftdir / "features.parquet"
    if cache.exists():
        feats = pd.read_parquet(cache)
    else:
        tr = build_features(data / "x_train_final.csv", scorers, provided).assign(split="train")
        te = build_features(data / "x_test_final.csv", scorers, provided).assign(split="test")
        feats = pd.concat([tr, te], ignore_index=True)
        feats.to_parquet(cache, index=False)
    print(f"\nfeatures ready ({time.time() - t0:.0f}s): {len(feats):,} rows", flush=True)
    X_tr, X_te = feats[feats.split == "train"], feats[feats.split == "test"].reset_index(drop=True)

    llm = pd.read_csv(llm_path)
    truth = X_te[["id"]].merge(llm, on="id", how="left", validate="1:1")
    y = truth[["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    assert not np.isnan(y).any()

    l1 = {t: {f: float(np.sign(v)) for f, v in ws.items()} for t, ws in DEFAULT_WEIGHTS.items()}

    def plus(w, k):
        return {"valence": {**w["valence"], f"{k}_V": 1.0}, "arousal": {**w["arousal"], f"{k}_A": 1.0}}

    single = lambda k: FormulaModel({"valence": {f"{k}_V": 1.0}, "arousal": {f"{k}_A": 1.0}}, name=k)
    candidates = {
        "reference L1": FormulaModel(l1, name="L1"),
        "reference N-flip": NegationFormulaModel(negation="flip"),
        "FT-1 lexicon on own tokens": single("ft1"),
        "FT-2 expanded lexicon": single("ft2"),
        "FT-3 domain-adapted": single("ft3"),
        "L1 + FT-2": FormulaModel(plus(l1, "ft2"), name="L1+ft2"),
        "L1 + FT-3": FormulaModel(plus(l1, "ft3"), name="L1+ft3"),
        "N-flip + FT-2": NegationFormulaModel(plus(negation_weights(), "ft2"), negation="flip", name="Nflip+ft2"),
        "N-flip + FT-3": NegationFormulaModel(plus(negation_weights(), "ft3"), negation="flip", name="Nflip+ft3"),
    }
    rows, out = [], ftdir / "submissions"
    out.mkdir(exist_ok=True)
    for name, m in candidates.items():
        p = m.train(X_tr).predict(X_te)
        r = Evaluator().evaluate(y, p, groups=X_te["source"])
        t = r.table
        rows.append({"candidate": name, "mean CCC": r.score,
                     "valence CCC": t.loc["all", "valence_ccc"], "arousal CCC": t.loc["all", "arousal_ccc"],
                     **{f"V {s}": t.loc[s, "valence_ccc"] for s in ("assemblee", "senat", "uk_commons", "us_congress")},
                     **{f"A {s}": t.loc[s, "arousal_ccc"] for s in ("assemblee", "senat", "uk_commons", "us_congress")}})
        pd.DataFrame({"id": X_te["id"], "valence_chunks_weighted_mean": p[:, 0],
                      "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(out / f"submission_{m.name}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(ftdir / "results.csv")
    pd.set_option("display.width", 250)
    print("\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
