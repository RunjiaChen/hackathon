"""Speech types, round 2: stage directions, extended procedural patterns, tribute without condolences.

Usage: python -I experiments/speech_type_eval2.py <data_dir> <ft_dir> <llm_submission.csv>

Base = N-flip + FT-3 + the four round-1 types (leaderboard 0.43 / 0.40). Directions from meaning:
  applause  stage direction / "Hear, hear"        valence +1, arousal +1
  uproar    protests, exclamations, interruptions  valence -1, arousal +1
  laughter  (Rires) / (Laughter)                   arousal +1 (laughter can mock: no valence sign)
  procedural+   round-1 procedural patterns plus more formulas (replaces the procedural flag)
  tribute-      tribute flag without mourning terms (replaces the tribute flag)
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
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, NegationFormulaModel  # noqa: E402
from vapred.model import negation_weights  # noqa: E402
from speech_type_eval import PATTERNS as P1  # noqa: E402

LANG = {"uk_commons": "en", "us_congress": "en", "assemblee": "fr", "senat": "fr"}
SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
I = re.IGNORECASE

P2 = {
    "applause": {"fr": re.compile(r"\((?:vifs |nouveaux )?applaudissements", I),
                 "en": re.compile(r"\(applause|\[applause|hon\.? members?:\s*hear,? hear", I)},
    "uproar": {"fr": re.compile(r"\((?:vives |nouvelles )?(?:protestations|exclamations|murmures|huées|bruit|brouhaha|interruptions)", I),
               "en": re.compile(r"\[interruption|\(interruption|hon\.? members?:\s*(?:shame|resign|oh|no|withdraw|rubbish)", I)},
    "laughter": {"fr": re.compile(r"\((?:vifs? |nouveaux )?rires", I),
                 "en": re.compile(r"\(laughter|\[laughter", I)},
    "procedural_plus": {
        "fr": re.compile(P1["procedural"]["fr"].pattern +
                         r"|^\s*(même avis|sagesse|retrait|avis conforme)|rappel au règlement|vous avez la parole"
                         r"|je donne la parole|la commission (est|émet)", I),
        "en": re.compile(P1["procedural"]["en"].pattern +
                         r"|^\s*order[.!]|\bi call\b|question put|the house divided|without objection|so ordered"
                         r"|the clerk will report|the clerk read|i shall now put the question|the ayes have it|the noes have it", I)},
    "tribute_minus": {
        "fr": re.compile(r"\b(hommage|félicit\w*|anniversaire)", I),
        "en": re.compile(r"\b(pay(?:s|ing)? tribute|tribute to|congratulat\w*|commend\w*|birthday|anniversary)", I)},
}
MAX_WORDS = {"procedural_plus": 40}


def flags(path: Path) -> pd.DataFrame:
    out = []
    for c in pd.read_csv(path, usecols=["id", "source", "clean_text"], chunksize=100_000):
        texts = c["clean_text"].fillna("")
        nw = texts.str.split().str.len().to_numpy()
        lang = c["source"].map(LANG).to_numpy()
        f = {"id": c["id"].to_numpy()}
        for typ, pats in P2.items():
            hit = np.array([bool(pats[l].search(t)) for l, t in zip(lang, texts)])
            if typ in MAX_WORDS:
                hit &= nw <= MAX_WORDS[typ]
            f[f"type_{typ}"] = hit.astype("float32")
        out.append(pd.DataFrame(f))
    return pd.concat(out, ignore_index=True)


def main():
    data, ftdir, llm_path = map(Path, sys.argv[1:4])
    t0 = time.time()
    cache = ftdir / "speech_types2.parquet"
    if cache.exists():
        T2 = pd.read_parquet(cache)
    else:
        T2 = pd.concat([flags(data / "x_train_final.csv").assign(split="train"),
                        flags(data / "x_test_final.csv").assign(split="test")], ignore_index=True)
        T2.to_parquet(cache, index=False)
    print(f"round-2 flags ready ({time.time() - t0:.0f}s)")
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    D = (pd.read_parquet(ftdir / "features.parquet")
         .merge(T1, on=["id", "split"], validate="1:1").merge(T2, on=["id", "split"], validate="1:1"))
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    new = [c for c in T2.columns if c.startswith("type_")]
    print("share of test speeches: " + ", ".join(f"{t[5:]} {te[t].mean():.2%}" for t in new + ["type_procedural", "type_tribute"]))
    for t in ("type_applause", "type_uproar", "type_laughter", "type_procedural_plus"):
        print(f"  {t[5:]:16s} by source: " + ", ".join(f"{s} {te.loc[te.source == s, t].mean():.2%}" for s in SOURCES))

    llm = pd.read_csv(llm_path)
    y = te[["id"]].merge(llm, on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()

    def weights(tribute="type_tribute", procedural="type_procedural", stage=False):
        w = negation_weights()
        w = {"valence": {**w["valence"], "ft3_V": 1.0, tribute: 1.0, "type_approval": 1.0, "type_protest": -1.0},
             "arousal": {**w["arousal"], "ft3_A": 1.0, "type_protest": 1.0, procedural: -1.0}}
        if stage:
            w["valence"].update({"type_applause": 1.0, "type_uproar": -1.0})
            w["arousal"].update({"type_applause": 1.0, "type_uproar": 1.0, "type_laughter": 1.0})
        return w, procedural

    cands = {
        "base (N-flip + FT-3 + 4 types)": weights(),
        "+ stage directions": weights(stage=True),
        "procedural+ (extended)": weights(procedural="type_procedural_plus"),
        "tribute without condolences": weights(tribute="type_tribute_minus"),
        "+ stage + procedural+": weights(procedural="type_procedural_plus", stage=True),
        "+ all three": weights(tribute="type_tribute_minus", procedural="type_procedural_plus", stage=True),
    }
    out = ftdir / "submissions"
    res = []
    for name, (w, proc) in cands.items():
        p = NegationFormulaModel(w, negation="flip", name=name).train(tr).predict(te)
        p[te[proc].to_numpy() == 1, 0] = 0.5                 # procedural lines: neutral valence
        r = Evaluator().evaluate(y, p, groups=te["source"])
        t = r.table
        res.append({"candidate": name, "mean": r.score, "valence": t.loc["all", "valence_ccc"],
                    "arousal": t.loc["all", "arousal_ccc"],
                    **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
                    **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}})
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                      "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(out / f"submission_type2_{slug}.csv", index=False)
    res = pd.DataFrame(res).set_index("candidate")
    res.to_csv(ftdir / "speech_type2_results.csv")
    pd.set_option("display.width", 230)
    print("\nRESULTS (CCC vs LLM test labels)\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
