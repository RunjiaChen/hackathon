"""Evaluation: score a prediction file against a truth file, make folds, run cross-validation.

The core is `Scorer`: two tables (predictions, truth) joined on `id`, giving one score plus
breakdowns. Everything else in this module exists only to *produce* honest prediction files:

  - `make_folds` assigns every training row to one of k folds, keeping identical texts together.
  - `cross_validate` fits a predictor k times (each time leaving one fold out) and stitches the
    left-out predictions into one out-of-fold (OOF) file that covers the whole training set.

See docs/EVALUATION.md for the reasoning.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .columns import ID, SUBMISSION_NAMES, TARGETS, TEXT

LENGTH_BUCKETS = [0, 5, 15, 50, 150, np.inf]
LENGTH_LABELS = ["1-5", "6-15", "16-50", "51-150", "151+"]


# --------------------------------------------------------------------------------------- scoring
def _normalise_target_names(df: pd.DataFrame) -> pd.DataFrame:
    """Accept both `valence`/`arousal` and the competition's long column names."""
    back = {v: k for k, v in SUBMISSION_NAMES.items()}
    return df.rename(columns={c: back[c] for c in df.columns if c in back})


def ccc(y: np.ndarray, p: np.ndarray) -> float:
    """Lin's concordance correlation coefficient, in [-1, 1].

    2 cov(y, p) / (var(y) + var(p) + (mean(y) - mean(p))^2), with population (1/n) moments.
    Equals Pearson only when p has the same mean and spread as y; any shift or scale mismatch
    lowers it. A constant prediction scores 0.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    my, mp = y.mean(), p.mean()
    cov = ((y - my) * (p - mp)).mean()
    denom = y.var() + p.var() + (my - mp) ** 2
    return float(2 * cov / denom) if denom > 0 else float("nan")


NORMALISATION = "abs"   # how the competition maps CCC in [-1, 1] to [0, 1]; see ccc_norm


def ccc_norm(y, p, how: str | None = None) -> float:
    """CCC mapped to [0, 1]. The competition's exact mapping is not documented:
      "abs"   |CCC|            (default; the user's reading of the leaderboard)
      "shift" (CCC + 1) / 2
      "clip"  max(CCC, 0)
    All three rank positively correlated predictions identically. They differ for a constant
    prediction (0, 0.5, 0) and for anti-correlated ones (|CCC| rewards a perfectly inverted
    prediction as much as a perfect one). Submitting the all-zeros template once tells them apart.
    """
    c = ccc(y, p)
    how = how or NORMALISATION
    if how == "abs":
        return abs(c)
    if how == "shift":
        return (c + 1) / 2
    if how == "clip":
        return max(c, 0.0)
    raise ValueError(f"unknown normalisation {how!r}")


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    sst = ((y - y.mean()) ** 2).sum()
    pearson = float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else float("nan")
    return {
        "ccc": ccc(y, p),
        "ccc_norm": ccc_norm(y, p),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mae": float(np.abs(err).mean()),
        "pearson": pearson,
        "r2": float(1 - (err ** 2).sum() / sst) if sst > 0 else float("nan"),
        "bias": float(err.mean()),          # mean(pred - true): systematic over/under-prediction
        "sd_ratio": float(p.std() / y.std()) if y.std() > 0 else float("nan"),  # 1 = same spread
    }


@dataclass
class ScoreReport:
    """Result of `Scorer.score`. `score` = mean normalised CCC of valence and arousal: higher is better."""
    score: float
    overall: dict                                   # target -> metrics
    by_group: dict = field(default_factory=dict)    # group column -> DataFrame
    n: int = 0
    n_missing: int = 0

    def summary(self) -> str:
        lines = [f"score (mean normalised CCC of valence and arousal, higher is better) = {self.score:.4f}   n = {self.n:,}"]
        if self.n_missing:
            lines.append(f"WARNING: {self.n_missing:,} truth ids have no prediction (excluded)")
        lines.append(pd.DataFrame(self.overall).T.round(4).to_string())
        for col, tab in self.by_group.items():
            lines.append(f"\nby {col}:\n" + tab.round(4).to_string())
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"score": self.score, "n": self.n, "n_missing": self.n_missing,
                "overall": self.overall,
                "by_group": {k: v.reset_index().to_dict(orient="records")
                             for k, v in self.by_group.items()}}


class Scorer:
    """Score predictions against truth. Both are tables with `id`, `valence`, `arousal`.

    Long competition column names are accepted too. If the truth table also has `source` or
    `n_words` (the prepared truth files do), the report breaks the error down by them.
    Rows are scored one per id, so a text that appears 8,000 times counts 8,000 times, exactly
    as on the leaderboard.

        Scorer().score("runs/p0_ridge/oof.csv", "data/train_truth.csv").summary()
    """

    def __init__(self, group_by: tuple[str, ...] = ("source", "length"), clip: bool = True):
        self.group_by = group_by
        self.clip = clip

    @staticmethod
    def _read(x) -> pd.DataFrame:
        return x if isinstance(x, pd.DataFrame) else pd.read_csv(x)

    def score(self, predictions, truth) -> ScoreReport:
        pred = _normalise_target_names(self._read(predictions))
        true = _normalise_target_names(self._read(truth))
        for name, d in [("predictions", pred), ("truth", true)]:
            missing = {ID, *TARGETS} - set(d.columns)
            if missing:
                raise ValueError(f"{name} is missing columns {sorted(missing)}")
        if pred[ID].duplicated().any():
            raise ValueError("predictions contain duplicate ids")
        if pred[TARGETS].isna().any().any():
            raise ValueError("predictions contain NaN")

        extra = [c for c in true.columns if c not in (ID, *TARGETS)]
        m = true.merge(pred[[ID, *TARGETS]], on=ID, how="inner", suffixes=("_true", ""))
        n_missing = len(true) - len(m)
        if len(m) == 0:
            raise ValueError("no ids in common between predictions and truth")

        overall = {}
        for t in TARGETS:
            p = m[t].to_numpy(float)
            if self.clip:
                p = np.clip(p, 0, 1)
                m[t] = p
            overall[t] = _metrics(m[f"{t}_true"].to_numpy(float), p)
        score = float(np.mean([overall[t]["ccc_norm"] for t in TARGETS]))

        by_group = {}
        if "length" in self.group_by and "n_words" in extra:
            m["length"] = pd.cut(m["n_words"], LENGTH_BUCKETS, labels=LENGTH_LABELS)
        for col in self.group_by:
            if col in m.columns:
                by_group[col] = self._grouped(m, col)
        return ScoreReport(score, overall, by_group, n=len(m), n_missing=n_missing)

    @staticmethod
    def _grouped(m: pd.DataFrame, col: str) -> pd.DataFrame:
        rows = {}
        for g, d in m.groupby(col, observed=True):
            r = {"n": len(d)}
            for t in TARGETS:
                mt = _metrics(d[f"{t}_true"].to_numpy(float), d[t].to_numpy(float))
                for k in ("ccc", "pearson", "bias", "sd_ratio"):
                    r[f"{t}_{k}"] = mt[k]
            rows[g] = r
        return pd.DataFrame(rows).T.rename_axis(col)


# ----------------------------------------------------------------------------------------- folds
def make_folds(df: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.Series:
    """Assign each row a fold in 0..k-1. Identical texts always share a fold.

    Without this, "Très bien !" (21k training copies) would sit in both the training and the
    validation part, and the model would be graded on texts it memorised. Distinct texts are
    shuffled within each source and dealt out round-robin, so every fold has the same source mix.
    """
    texts = df[[TEXT, "source"]].drop_duplicates(TEXT)
    rng = np.random.default_rng(seed)
    fold_of_text = {}
    for _, g in texts.groupby("source"):
        order = rng.permutation(len(g))
        for i, t in zip(order, g[TEXT].to_numpy()):
            fold_of_text[t] = i % k
    return df[TEXT].map(fold_of_text).astype("int8").rename("fold")


# ------------------------------------------------------------------------------ cross-validation
def cross_validate(predictor_factory, df: pd.DataFrame, folds=None, verbose: bool = True
                   ) -> pd.DataFrame:
    """Out-of-fold predictions for every row of `df` (which must have a `fold` column).

    `predictor_factory()` must return a fresh, unfitted Predictor each call, so no state leaks
    between folds. `folds` limits which folds are held out (e.g. [0] for a quick single split);
    rows of other folds get no prediction.
    """
    folds = sorted(df["fold"].unique()) if folds is None else list(folds)
    out = []
    for f in folds:
        t0 = time.time()
        train, valid = df[df["fold"] != f], df[df["fold"] == f]
        pred = predictor_factory().fit(train, train[TARGETS].to_numpy(float)).predict(valid)
        out.append(pred)
        if verbose:
            r = Scorer(group_by=()).score(pred, valid[[ID, *TARGETS]])
            print(f"  fold {f}: score {r.score:.4f}  ({time.time() - t0:.0f}s, "
                  f"train {len(train):,}, valid {len(valid):,})", flush=True)
    return pd.concat(out, ignore_index=True).sort_values(ID).reset_index(drop=True)


def append_leaderboard(path: str | Path, name: str, report: ScoreReport, **extra) -> None:
    """Append one row per experiment to a CSV, so every run is comparable at a glance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"name": name, "score": report.score, "n": report.n,
           **{f"{t}_{k}": report.overall[t][k] for t in TARGETS for k in ("ccc", "pearson", "bias", "sd_ratio", "rmse")},
           **extra, "time": time.strftime("%Y-%m-%d %H:%M")}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def save_report(path: str | Path, report: ScoreReport) -> None:
    Path(path).write_text(json.dumps(report.to_dict(), indent=1, default=str))
