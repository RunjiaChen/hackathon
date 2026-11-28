"""Evaluator: compare predicted against actual valence/arousal with the competition metric.

The metric is Lin's concordance correlation coefficient (CCC), averaged over the two targets:

    CCC = 2·cov(y, p) / (var(y) + var(p) + (mean(y) − mean(p))²)        (population moments)

CCC equals Pearson correlation only when predictions also have the right mean and spread, so the
report adds three diagnostics that say *why* a CCC is low:
    pearson    ordering alone (the best CCC this ranking could reach with perfect scale)
    bias       mean(pred) − mean(true)
    sd_ratio   sd(pred) / sd(true); 1 is ideal
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGETS = ("valence", "arousal")


def ccc(y_true, y_pred) -> float:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    my, mp = y.mean(), p.mean()
    denom = y.var() + p.var() + (my - mp) ** 2
    return float(2 * ((y - my) * (p - mp)).mean() / denom) if denom > 0 else float("nan")


def _row(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"n": len(y)}
    for j, t in enumerate(TARGETS):
        yt, pt = y[:, j], p[:, j]
        out[f"{t}_ccc"] = ccc(yt, pt)
        out[f"{t}_pearson"] = (float(np.corrcoef(yt, pt)[0, 1])
                               if yt.std() > 0 and pt.std() > 0 else float("nan"))
        out[f"{t}_bias"] = float(pt.mean() - yt.mean())
        out[f"{t}_sd_ratio"] = float(pt.std() / yt.std()) if yt.std() > 0 else float("nan")
    out["score"] = float(np.mean([out[f"{t}_ccc"] for t in TARGETS]))
    return out


@dataclass
class Report:
    score: float              # mean CCC over valence and arousal, all rows
    table: pd.DataFrame       # one row "all", plus one per group if groups were given

    def __str__(self) -> str:
        cols = ["n", "score"] + [f"{t}_{k}" for t in TARGETS
                                 for k in ("ccc", "pearson", "bias", "sd_ratio")]
        return f"score (mean CCC) = {self.score:.4f}\n" + self.table[cols].round(3).to_string()


class Evaluator:
    """`evaluate(y_true, y_pred)`: both of shape (n, 2), columns valence then arousal, rows in
    the same order. Optional `groups` (length n, e.g. the `source` column) adds one row per group.
    """

    def evaluate(self, y_true, y_pred, groups=None) -> Report:
        y = np.asarray(y_true, float)
        p = np.asarray(y_pred, float)
        if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2:
            raise ValueError(f"expected two arrays of shape (n, 2), got {y.shape} and {p.shape}")
        if np.isnan(y).any() or np.isnan(p).any():
            raise ValueError("NaN in y_true or y_pred")
        rows = {"all": _row(y, p)}
        if groups is not None:
            g = np.asarray(groups)
            if len(g) != len(y):
                raise ValueError("groups must have one entry per row")
            for k in sorted(pd.unique(g)):
                m = g == k
                rows[k] = _row(y[m], p[m])
        table = pd.DataFrame(rows).T
        return Report(score=float(table.loc["all", "score"]), table=table)
