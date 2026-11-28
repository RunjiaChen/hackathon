"""Topics: do they carry valence/arousal, and does a label-free topic prior help?

Usage: python -I experiments/topic_eval.py <data_dir> <theme_dictionary.xlsx> <nrc_vad_dir> <ft_dir> <llm_submission.csv>

1. Topic features: hits of each of the organisers' 10 themes (FR terms for French speeches, EN terms
   for English ones; ambiguous "polysémique" terms dropped; phrase match, optional plural s/x).
2. Diagnostic (evaluation only): per dominant theme, the LLM's mean score vs our model's.
3. Label-free topic priors per theme:
     corpus   mean prediction of the best model (N-flip + FT-3) over TRAINING speeches mentioning it
     lexicon  mean NRC v2.1 score (0-1) of the theme's English terms
   A speech's prior = its themes' priors weighted by hit counts (training mean if no hit).
4. Pre-declared candidates: best model ± corpus prior, ± lexicon prior, both targets.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import Evaluator, NegationFormulaModel  # noqa: E402
from vapred.model import negation_weights  # noqa: E402

LANG = {"uk_commons": "en", "us_congress": "en", "assemblee": "fr", "senat": "fr"}
SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")


def load_themes(path: Path) -> dict:
    themes = {}
    for sheet, d in pd.read_excel(path, sheet_name=None, header=None).items():
        d = d.iloc[3:, :6]
        d.columns = ["n", "fr", "en", "it", "type", "poly"]
        d = d[d["fr"].notna() & d["poly"].isna()]
        name = re.sub(r"^\d+\s*", "", sheet)
        themes[name] = {"fr": [str(t).strip().lower() for t in d["fr"]],
                        "en": [str(t).strip().lower() for t in d["en"]]}
    return themes


def compile_patterns(themes: dict) -> dict:
    pats = {}
    for lang in ("fr", "en"):
        pats[lang] = {}
        for name, terms in themes.items():
            alts = []
            for t in terms[lang]:
                words = [re.escape(w) for w in t.split()]
                words[-1] += r"(?:s|x|es)?"                      # simple plural on the last word
                alts.append(r"\s+".join(words))
            pats[lang][name] = re.compile(r"\b(?:" + "|".join(sorted(alts, key=len, reverse=True)) + r")\b")
    return pats


def topic_hits(path: Path, pats: dict, names: list) -> pd.DataFrame:
    out = []
    for c in pd.read_csv(path, usecols=["id", "source", "clean_text"], chunksize=100_000):
        rows = []
        for s, t in zip(c["source"], c["clean_text"].fillna("").str.lower()):
            p = pats[LANG[s]]
            rows.append([len(p[n].findall(t)) for n in names])
        out.append(pd.DataFrame(rows, columns=names, index=c.index).assign(id=c["id"].to_numpy()))
    return pd.concat(out, ignore_index=True)


def lexicon_prior(themes: dict, nrc: Path) -> pd.DataFrame:
    v2 = pd.read_csv(nrc / "v2.1/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt",
                     sep="\t", keep_default_na=False)
    lex = v2.set_index(v2["term"].str.lower())[["valence", "arousal"]].add(1).div(2)
    lex = lex[~lex.index.duplicated()]
    rows = {}
    for name, terms in themes.items():
        words = [w for t in terms["en"] for w in t.split() if w in lex.index]
        rows[name] = lex.loc[words].mean() if words else pd.Series({"valence": 0.5, "arousal": 0.5})
    return pd.DataFrame(rows).T


def prior_feature(H: pd.DataFrame, names: list, prior: pd.Series, fallback: float) -> np.ndarray:
    W = H[names].to_numpy(float)
    tot = W.sum(axis=1)
    val = W @ prior[names].to_numpy(float)
    return np.where(tot > 0, val / np.maximum(tot, 1), fallback)


def main():
    data, themes_xlsx, nrc, ftdir, llm_path = map(Path, sys.argv[1:6])
    t0 = time.time()
    themes = load_themes(themes_xlsx)
    names = list(themes)
    print("themes:", ", ".join(f"{n} ({len(themes[n]['fr'])} terms)" for n in names))
    cache = ftdir / "topics.parquet"
    if cache.exists():
        H = pd.read_parquet(cache)
    else:
        pats = compile_patterns(themes)
        H = pd.concat([topic_hits(data / "x_train_final.csv", pats, names).assign(split="train"),
                       topic_hits(data / "x_test_final.csv", pats, names).assign(split="test")],
                      ignore_index=True)
        H.to_parquet(cache, index=False)
    print(f"topic hits ready ({time.time() - t0:.0f}s)")

    feats = pd.read_parquet(ftdir / "features.parquet")
    D = feats.merge(H, on=["id", "split"], validate="1:1")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    for split, d in (("train", tr), ("test", te)):
        any_hit = (d[names].sum(axis=1) > 0)
        print(f"{split}: {any_hit.mean():.1%} of speeches mention at least one theme; by source: "
              + ", ".join(f"{s} {any_hit[d.source == s].mean():.0%}" for s in SOURCES))

    # best model (N-flip + FT-3), trained on train
    def best_weights(extra=None):
        w = negation_weights()
        w = {"valence": {**w["valence"], "ft3_V": 1.0}, "arousal": {**w["arousal"], "ft3_A": 1.0}}
        if extra:
            for t, (f, s) in extra.items():
                w[t][f] = s
        return w

    best = NegationFormulaModel(best_weights(), negation="flip", name="best").train(tr)
    p_tr, p_te = best.predict(tr), best.predict(te)

    llm = pd.read_csv(llm_path)
    y = te[["id"]].merge(llm, on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()

    # ---- diagnostic: per dominant theme (evaluation only)
    dom = te[names].idxmax(axis=1).where(te[names].sum(axis=1) > 0, "(no theme)")
    pct_llm = pd.DataFrame(y).rank(pct=True).to_numpy()
    pct_ours = pd.DataFrame(p_te).rank(pct=True).to_numpy()
    diag = pd.DataFrame({"theme": dom, "llm_V": y[:, 0], "ours_V": p_te[:, 0], "llm_A": y[:, 1], "ours_A": p_te[:, 1],
                         "pct_err_V": pct_ours[:, 0] - pct_llm[:, 0], "pct_err_A": pct_ours[:, 1] - pct_llm[:, 1]})
    tab = diag.groupby("theme").agg(n=("llm_V", "size"), llm_V=("llm_V", "mean"), ours_V=("ours_V", "mean"),
                                    pct_err_V=("pct_err_V", "mean"), llm_A=("llm_A", "mean"),
                                    ours_A=("ours_A", "mean"), pct_err_A=("pct_err_A", "mean"))
    pd.set_option("display.width", 220)
    print("\nDIAGNOSTIC (test set, dominant theme): LLM mean vs our mean; pct_err = our percentile − LLM percentile "
          "(+ = we rank it too high)\n" + tab.sort_values("llm_V").round(3).to_string())
    print(f"\nspread of theme means: LLM valence {tab['llm_V'].std():.3f}, ours {tab['ours_V'].std():.3f}; "
          f"LLM arousal {tab['llm_A'].std():.3f}, ours {tab['ours_A'].std():.3f}")

    # ---- label-free priors
    W = tr[names].to_numpy(float)
    corpus = pd.DataFrame({t: pd.Series((W * p_tr[:, j:j + 1]).sum(0) / np.maximum(W.sum(0), 1), index=names)
                           for j, t in enumerate(("valence", "arousal"))})
    lexp = lexicon_prior(themes, nrc)
    print("\nlabel-free topic priors (corpus = mean best-model prediction on training speeches; lexicon = NRC of terms):\n"
          + pd.concat({"corpus": corpus, "lexicon": lexp}, axis=1).round(3).to_string())
    for d in (tr, te):
        for kind, P in (("corpus", corpus), ("lexicon", lexp)):
            for t, k in (("valence", "V"), ("arousal", "A")):
                fb = (p_tr[:, 0].mean() if t == "valence" else p_tr[:, 1].mean()) if kind == "corpus" else 0.5
                d[f"topic_{kind}_{k}"] = prior_feature(d, names, P[t], fb)

    # ---- pre-declared candidates
    cands = {"best (N-flip + FT-3)": best_weights()}
    for kind in ("corpus", "lexicon"):
        for sign, label in ((1.0, "+"), (-1.0, "−")):
            cands[f"best {label} topic ({kind})"] = best_weights(
                {"valence": (f"topic_{kind}_V", sign), "arousal": (f"topic_{kind}_A", sign)})
    has = te[names].sum(axis=1).to_numpy() > 0
    rows = []
    out = ftdir / "submissions"
    for name, w in cands.items():
        m = NegationFormulaModel(w, negation="flip", name=name).train(tr)
        p = m.predict(te)
        r = Evaluator().evaluate(y, p, groups=te["source"])
        rh = Evaluator().evaluate(y[has], p[has])
        t = r.table
        rows.append({"candidate": name, "mean": r.score, "valence": t.loc["all", "valence_ccc"],
                     "arousal": t.loc["all", "arousal_ccc"],
                     "V (theme speeches)": rh.table.loc["all", "valence_ccc"],
                     "A (theme speeches)": rh.table.loc["all", "arousal_ccc"],
                     **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES}})
        slug = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus").replace("−", "minus")
        pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                      "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(out / f"submission_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(ftdir / "topic_results.csv")
    print(f"\nRESULTS (CCC vs LLM test labels; theme speeches = {has.mean():.0%} of test)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
