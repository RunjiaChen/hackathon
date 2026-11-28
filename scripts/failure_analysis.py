"""Where does a trained model disagree most with the LLM labels, and is there a pattern?

    python scripts/failure_analysis.py runs/negation_flip.json

For each target (valence, arousal):
  1. Predict the test set and compute the per-row error  pred - llm.
  2. Flag "failures": the rows with the largest |error| (top --top share, default 10%), split into
     over-predictions (model too high) and under-predictions (model too low).
  3. Compare failures with all other rows:
       - failure rate by source and by speech length;
       - text cues (procedural formula, interjection, stage directions, ...): how much more
         often they appear among failures (lift);
       - every provided numeric feature: standardised mean difference (failures vs rest);
       - what the LLM said versus what the model said on failures.
  4. Write the worst rows, with text and the LLM's rationales, for reading.

Outputs go to runs/failures/<model>/ : summary.md, worst_<target>.csv.

The LLM labels are a stand-in for the truth and may only be used for evaluation. Use this to
understand errors, then fix them with reasoning about what features mean, not by tuning weights
to the LLM. Note: on the leaderboard the LLM tracked the real valence well but not arousal, so
arousal "failures" here may partly be LLM habits (e.g. length).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import FormulaModel, NegationFormulaModel  # noqa: E402

TARGETS = ("valence", "arousal")
SUB_COLS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
LENGTH_BINS = [0, 5, 15, 50, 150, 1e9]
LENGTH_LABELS = ["1-5", "6-15", "16-50", "51-150", "151+"]

# Text cues (regular expressions, case-insensitive). Purely descriptive: used to find patterns.
CUES = {
    "procedural: 'la parole est à'": r"^\s*la parole est à",
    "procedural: avis/défavorable/favorable": r"^\s*(avis\s+)?(dé)?favorable\b",
    "procedural: amendement": r"\bamendement",
    "procedural: 'I beg to move' / 'I yield'": r"i beg to move|i yield|yield back|i reserve the balance",
    "procedural: 'I ask unanimous consent'": r"unanimous consent",
    "procedural: Mr./Madam Speaker/President opener": r"^\s*(mr|mrs|ms|madam)\.?\s+(speaker|president|deputy speaker)",
    "question mark": r"\?",
    "exclamation mark": r"!",
    "stage direction (parentheses)": r"\((applaudissements|exclamations|rires|protestations|murmures|laughter|interruption)",
    "stage direction [brackets]": r"\[",
    "thanks / congratulations": r"\b(thank|merci|remercie|congratulat|félicit)",
    "tribute / condolence": r"\b(tribute|honou?r the memory|passed away|condolence|hommage|décès|disparu)",
    "numbers / money": r"\d",
    "sarcasm-ish: 'quelle surprise' / scare quotes": r"quelle surprise|so-called|soi-disant",
}


def load_features(path: Path, columns: list[str]) -> pd.DataFrame:
    """Stream a big CSV, keeping only `columns` (floats stored as float32)."""
    parts = []
    for c in pd.read_csv(path, usecols=columns, chunksize=200_000):
        num = c.select_dtypes("number").columns.drop("id", errors="ignore")
        parts.append(c.astype({k: "float32" for k in num}))
    return pd.concat(parts, ignore_index=True)


def numeric_feature_columns(path: Path) -> list[str]:
    head = pd.read_csv(path, nrows=50)
    return [c for c in head.columns if c not in ("id", "clean_text", "date", "source")
            and pd.api.types.is_numeric_dtype(head[c])]


def lift_table(mask_fail: np.ndarray, flags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cue in flags.columns:
        f = flags[cue].to_numpy()
        share_fail, share_rest = f[mask_fail].mean(), f[~mask_fail].mean()
        rows.append({"cue": cue, "share_in_failures": share_fail, "share_in_rest": share_rest,
                     "lift": share_fail / share_rest if share_rest > 0 else np.nan})
    return pd.DataFrame(rows).sort_values("lift", ascending=False)


def smd_table(mask_fail: np.ndarray, X: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    """Standardised mean difference: (mean_fail - mean_rest) / sd_all, per numeric feature."""
    sd = X.std(ddof=0).replace(0, np.nan)
    d = (X[mask_fail].mean() - X[~mask_fail].mean()) / sd
    d = d.dropna()
    return d.reindex(d.abs().sort_values(ascending=False).index).head(top).rename("smd").to_frame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="saved FormulaModel / NegationFormulaModel JSON (runs/*.json)")
    ap.add_argument("--test", default=str(ROOT / "vapred/data/x_test_final.csv"))
    ap.add_argument("--llm", default=str(ROOT / "vapred/eval_data/submission_llm.csv"))
    ap.add_argument("--rationales", default=str(ROOT / "vapred/eval_data/labels_test.csv"))
    ap.add_argument("--top", type=float, default=0.10, help="share of rows flagged as failures")
    ap.add_argument("--n-worst", type=int, default=200)
    args = ap.parse_args()

    cls = {"FormulaModel": FormulaModel, "NegationFormulaModel": NegationFormulaModel}[
        json.loads(Path(args.model).read_text()).get("class", "FormulaModel")]
    model = cls.load(args.model)
    out = ROOT / "runs" / "failures" / Path(args.model).stem
    out.mkdir(parents=True, exist_ok=True)

    test = Path(args.test)
    feats = numeric_feature_columns(test)
    X = load_features(test, ["id", "source", *feats])
    text = load_features(test, ["id", "clean_text"])
    print(f"test: {len(X):,} rows, {len(feats)} numeric features")

    llm = pd.read_csv(args.llm).rename(columns={v: f"llm_{k}" for k, v in SUB_COLS.items()})
    X = X.merge(llm, on="id", how="left", validate="1:1")
    if X[[f"llm_{t}" for t in TARGETS]].isna().any().any():
        raise SystemExit("some test ids have no LLM label")
    P = model.predict(X)
    for j, t in enumerate(TARGETS):
        X[f"pred_{t}"] = P[:, j]
        X[f"err_{t}"] = X[f"pred_{t}"] - X[f"llm_{t}"]

    words = np.rint(np.expm1(X["log_n_words"])).clip(lower=1) if "log_n_words" in X else None
    X["length"] = pd.cut(words, LENGTH_BINS, labels=LENGTH_LABELS)
    t_low = text["clean_text"].fillna("").str.lower()
    flags = pd.DataFrame({cue: t_low.str.contains(rx, regex=True) for cue, rx in CUES.items()})
    flags["interjection (<=5 words)"] = (words <= 5).to_numpy()

    rat = pd.concat([c for c in pd.read_csv(args.rationales, usecols=["id", "valence_rationale",
                                                                     "arousal_rationale"],
                                            chunksize=200_000)], ignore_index=True)

    md = [f"# Failure analysis: `{Path(args.model).name}`",
          f"Test rows: {len(X):,}. Failure = top {args.top:.0%} of |pred − LLM| per target, "
          "split into over-predictions (model too high) and under-predictions (model too low).",
          "Shares and lifts compare failures with all other rows. Lift = how many times more "
          "common among failures; > 1.5 is worth a look.\n"]
    for t in TARGETS:
        err = X[f"err_{t}"].to_numpy()
        thr = np.quantile(np.abs(err), 1 - args.top)
        fail = np.abs(err) >= thr
        over, under = fail & (err > 0), fail & (err < 0)
        md += [f"## {t}", f"Threshold |error| ≥ {thr:.3f}. Failures: {fail.sum():,} "
               f"(over {over.sum():,}, under {under.sum():,}). Mean |error| overall "
               f"{np.abs(err).mean():.3f}.\n"]

        rate = pd.DataFrame({
            "rows": X.groupby("source").size(),
            "fail_rate": pd.Series(fail).groupby(X["source"]).mean(),
            "over_rate": pd.Series(over).groupby(X["source"]).mean(),
            "under_rate": pd.Series(under).groupby(X["source"]).mean()})
        md += ["### By source", rate.round(3).to_markdown(), ""]
        rate_len = pd.DataFrame({
            "rows": X.groupby("length", observed=True).size(),
            "fail_rate": pd.Series(fail).groupby(X["length"], observed=True).mean(),
            "over_rate": pd.Series(over).groupby(X["length"], observed=True).mean(),
            "under_rate": pd.Series(under).groupby(X["length"], observed=True).mean(),
            "mean_err": pd.Series(err).groupby(X["length"], observed=True).mean()})
        md += ["### By length (words)", rate_len.round(3).to_markdown(), ""]

        for name, m in (("over-predictions (model too high)", over),
                        ("under-predictions (model too low)", under)):
            md += [f"### {name}",
                   f"LLM label on these rows: mean {X.loc[m, f'llm_{t}'].mean():.2f}; "
                   f"model: mean {X.loc[m, f'pred_{t}'].mean():.2f}.\n",
                   "Text cues:", lift_table(m, flags).round(3).head(8).to_markdown(index=False), "",
                   "Features that differ most (standardised mean difference, failures vs rest):",
                   smd_table(m, X[feats]).round(2).to_markdown(), ""]

        worst = X.loc[fail].assign(abs_err=np.abs(err[fail])).nlargest(args.n_worst, "abs_err")
        worst = worst.merge(text, on="id").merge(rat, on="id")
        keep = ["id", "source", "length", f"llm_{t}", f"pred_{t}", f"err_{t}", "clean_text",
                f"{t}_rationale"] + [c for c in model.requires if c in worst][:12]
        worst[keep].to_csv(out / f"worst_{t}.csv", index=False)
        md += [f"Worst {len(worst)} rows with text and LLM rationale: `worst_{t}.csv`.\n"]

    (out / "summary.md").write_text("\n".join(md))
    print(f"wrote {out}/summary.md and worst_*.csv")


if __name__ == "__main__":
    main()
