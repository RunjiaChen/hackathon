"""Speech TYPE as a signal: tributes, approval / protest interjections, procedural lines.

Usage: python -I experiments/speech_type_eval.py <data_dir> <ft_dir> <llm_submission.csv>

Types are fixed text patterns (French for assemblee/senat, English for uk_commons/us_congress);
each type's direction is set by what it means, never fitted to labels:
  tribute      valence +1 (feature)
  approval     interjection (<= 6 words) of agreement: valence +1
  protest      interjection (<= 6 words) of rejection: valence -1, arousal +1
  procedural   short procedural line: valence set to neutral (0.5), arousal -1
               (caution: the LLM prompt itself imposed "procedural = neutral, calm", so the LLM
                labels reward this candidate regardless of the real target)
LLM test labels are used for evaluation only.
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
I = re.IGNORECASE

PATTERNS = {
    "tribute": {
        "fr": re.compile(r"\b(hommage|félicit\w*|condoléances|salue\w* la mémoire|anniversaire|décès|nous a quittés)", I),
        "en": re.compile(r"\b(pay(?:s|ing)? tribute|tribute to|congratulat\w*|commend\w*|in (?:loving )?memory|passed away"
                         r"|condolence\w*|birthday|anniversary)", I)},
    "approval": {
        "fr": re.compile(r"\b(très bien|bravo|exactement|tout à fait|c'est vrai|excellent|parfait)\b", I),
        "en": re.compile(r"\b(hear,? hear|well said|quite right|exactly|excellent|bravo)\b", I)},
    "protest": {
        "fr": re.compile(r"(\bnon\b|\bfaux\b|\bhonte\b|scandal\w*|menteur|mensonge|arrêtez|n'importe quoi|ridicule"
                         r"|inadmissible|démission|assez\s*!)", I),
        "en": re.compile(r"\b(no|shame|shameful|rubbish|nonsense|disgrace\w*|resign|liar|ridiculous|withdraw)\b", I)},
    "procedural": {
        "fr": re.compile(r"(la parole est à|avis de la commission|quel est l'avis|^\s*(avis\s+)?(dé)?favorable|la séance est"
                         r"|je mets aux voix|je suis saisi|est adopté|n'est pas adopté|retiré|sous-amendement)", I),
        "en": re.compile(r"(\bi yield\b|yield back|yield the floor|unanimous consent|\bi move\b|suspend the rules"
                         r"|point of order|the clerk will|reserve the balance|absence of a quorum|i beg to move"
                         r"|the question is on|order\.\s*order)", I)},
}
MAX_WORDS = {"approval": 6, "protest": 6, "procedural": 40}


def flags(path: Path) -> pd.DataFrame:
    out = []
    for c in pd.read_csv(path, usecols=["id", "source", "clean_text"], chunksize=100_000):
        texts = c["clean_text"].fillna("")
        nw = texts.str.split().str.len().to_numpy()
        lang = c["source"].map(LANG).to_numpy()
        f = {"id": c["id"].to_numpy(), "n_words": nw}
        for typ, pats in PATTERNS.items():
            hit = np.array([bool(pats[l].search(t)) for l, t in zip(lang, texts)])
            if typ in MAX_WORDS:
                hit &= nw <= MAX_WORDS[typ]
            f[f"type_{typ}"] = hit.astype("float32")
        out.append(pd.DataFrame(f))
    return pd.concat(out, ignore_index=True)


def main():
    data, ftdir, llm_path = map(Path, sys.argv[1:4])
    t0 = time.time()
    cache = ftdir / "speech_types.parquet"
    if cache.exists():
        T = pd.read_parquet(cache)
    else:
        T = pd.concat([flags(data / "x_train_final.csv").assign(split="train"),
                       flags(data / "x_test_final.csv").assign(split="test")], ignore_index=True)
        T.to_parquet(cache, index=False)
    print(f"type flags ready ({time.time() - t0:.0f}s)")
    types = [c for c in T.columns if c.startswith("type_")]
    # approval and protest can both match ("Non, très bien"); protest wins only if approval absent
    T.loc[T["type_approval"] == 1, "type_protest"] = 0.0

    D = pd.read_parquet(ftdir / "features.parquet").merge(T, on=["id", "split"], validate="1:1")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    print("share of speeches per type (test): "
          + ", ".join(f"{t[5:]} {te[t].mean():.2%}" for t in types))
    for t in types:
        print(f"  {t[5:]:10s} by source: " + ", ".join(f"{s} {te.loc[te.source == s, t].mean():.2%}" for s in SOURCES))

    def best_weights(extra=None):
        w = negation_weights()
        w = {"valence": {**w["valence"], "ft3_V": 1.0}, "arousal": {**w["arousal"], "ft3_A": 1.0}}
        for t, f, s in (extra or []):
            w[t][f] = s
        return w

    llm = pd.read_csv(llm_path)
    y = te[["id"]].merge(llm, on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    best = NegationFormulaModel(best_weights(), negation="flip").train(tr)
    p_best = best.predict(te)

    # ---- diagnostic per type (evaluation only)
    pl = pd.DataFrame(y).rank(pct=True).to_numpy()
    po = pd.DataFrame(p_best).rank(pct=True).to_numpy()
    rows = []
    for t in types + ["(none)"]:
        m = (te[types].sum(axis=1) == 0).to_numpy() if t == "(none)" else (te[t] == 1).to_numpy()
        rows.append({"type": t.replace("type_", ""), "n": int(m.sum()),
                     "LLM V": y[m, 0].mean(), "ours V": p_best[m, 0].mean(), "pct err V": (po[m, 0] - pl[m, 0]).mean(),
                     "LLM A": y[m, 1].mean(), "ours A": p_best[m, 1].mean(), "pct err A": (po[m, 1] - pl[m, 1]).mean()})
    pd.set_option("display.width", 220)
    print("\nDIAGNOSTIC (test): means and mean percentile error (+ = we rank too high)\n"
          + pd.DataFrame(rows).set_index("type").round(3).to_string())
    for t in ("type_approval", "type_protest"):
        top = te.loc[te[t] == 1].merge(llm, on="id")
        print(f"\nmost frequent {t[5:]} texts in test, with LLM labels:")
        txt = pd.concat([c for c in pd.read_csv(data / "x_test_final.csv", usecols=["id", "clean_text"],
                                                 chunksize=200_000)])
        top = top.merge(txt, on="id")
        g = top.groupby("clean_text").agg(n=("id", "size"), llm_V=("valence_chunks_weighted_mean", "first"),
                                          llm_A=("arousal_chunks_weighted_mean", "first"))
        print(g.sort_values("n", ascending=False).head(8).to_string())

    # ---- pre-declared candidates
    TRIB = [("valence", "type_tribute", 1.0)]
    INTJ = [("valence", "type_approval", 1.0), ("valence", "type_protest", -1.0), ("arousal", "type_protest", 1.0)]
    PROC = [("arousal", "type_procedural", -1.0)]
    cands = {"best (N-flip + FT-3)": (best_weights(), False),
             "+ tribute": (best_weights(TRIB), False),
             "+ interjections": (best_weights(INTJ), False),
             "+ procedural": (best_weights(PROC), True),
             "+ tribute + interjections": (best_weights(TRIB + INTJ), False),
             "+ all four": (best_weights(TRIB + INTJ + PROC), True)}
    out = ftdir / "submissions"
    res = []
    for name, (w, neutral_proc) in cands.items():
        p = NegationFormulaModel(w, negation="flip", name=name).train(tr).predict(te)
        if neutral_proc:
            p[te["type_procedural"].to_numpy() == 1, 0] = 0.5
        r = Evaluator().evaluate(y, p, groups=te["source"])
        t = r.table
        row = {"candidate": name, "mean": r.score, "valence": t.loc["all", "valence_ccc"],
               "arousal": t.loc["all", "arousal_ccc"],
               **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
               **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}}
        res.append(row)
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                      "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(out / f"submission_type_{slug}.csv", index=False)
    res = pd.DataFrame(res).set_index("candidate")
    res.to_csv(ftdir / "speech_type_results.csv")
    print("\nRESULTS (CCC vs LLM test labels)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
