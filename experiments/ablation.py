"""Ablation of the best model: remove one component at a time and re-score.

Usage: python -I experiments/ablation.py <ft_dir> <llm_submission.csv>

Full model = provided-feature formula with negation flip (N-flip) + fastText word scores (ft3)
             + speech types (tribute, approval, protest, procedural+, stage directions).
Each row removes one component (or keeps only one). LLM test labels: evaluation only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import DEFAULT_WEIGHTS, Evaluator, FormulaModel, NegationFormulaModel  # noqa: E402
from vapred.model import negation_weights  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
TYPES_V = {"type_tribute": 1.0, "type_approval": 1.0, "type_protest": -1.0, "type_applause": 1.0, "type_uproar": -1.0}
TYPES_A = {"type_protest": 1.0, "type_procedural_plus": -1.0, "type_applause": 1.0, "type_uproar": 1.0, "type_laughter": 1.0}


def main():
    ftdir, llm_path = map(Path, sys.argv[1:3])
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    D = (pd.read_parquet(ftdir / "features.parquet")
         .merge(T1, on=["id", "split"]).merge(pd.read_parquet(ftdir / "speech_types2.parquet"), on=["id", "split"]))
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    llm = pd.read_csv(llm_path)
    y = te[["id"]].merge(llm, on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()

    l1 = {t: {f: float(np.sign(v)) for f, v in ws.items()} for t, ws in DEFAULT_WEIGHTS.items()}

    def spec(lexicon=True, negation=True, ft=True, types=True):
        if lexicon:
            w = negation_weights() if negation else l1
            w = {t: dict(v) for t, v in w.items()}
        else:
            w = {"valence": {}, "arousal": {}}
        if ft:
            w["valence"]["ft3_V"] = 1.0
            w["arousal"]["ft3_A"] = 1.0
        if types:
            w["valence"].update(TYPES_V)
            w["arousal"].update(TYPES_A)
        cls = NegationFormulaModel if (lexicon and negation) else FormulaModel
        return w, cls, types

    cands = {
        "full (N-flip + FT-3 + types)": spec(),
        "− FT-3 (no embedding model)": spec(ft=False),
        "− negation flip": spec(negation=False),
        "− speech types": spec(types=False),
        "− provided features (FT-3 + types only)": spec(lexicon=False),
        "FT-3 only": spec(lexicon=False, types=False),
        "provided features only (N-flip)": spec(ft=False, types=False),
    }
    rows = []
    for name, (w, cls, types) in cands.items():
        kw = {"negation": "flip"} if cls is NegationFormulaModel else {}
        p = cls(w, name=name, **kw).train(tr).predict(te)
        if types:
            p[te["type_procedural_plus"].to_numpy() == 1, 0] = 0.5
        r = Evaluator().evaluate(y, p, groups=te["source"])
        t = r.table
        rows.append({"candidate": name, "mean": r.score, "valence": t.loc["all", "valence_ccc"],
                     "arousal": t.loc["all", "arousal_ccc"],
                     **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES},
                     **{f"A {s}": t.loc[s, "arousal_ccc"] for s in SOURCES}})
    res = pd.DataFrame(rows).set_index("candidate")
    full = res.iloc[0]
    res["Δ valence"] = res["valence"] - full["valence"]
    res["Δ arousal"] = res["arousal"] - full["arousal"]
    res.to_csv(ftdir / "ablation_results.csv")
    pd.set_option("display.width", 240)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
