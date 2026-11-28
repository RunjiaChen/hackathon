"""Models: a table of provided features in, valence and arousal out.

`Model` is the interface. `FormulaModel` is the Phase 0A model: a fixed, hand-written formula
over the provided columns. It learns nothing from labels; `train()` only measures each feature's
own mean and spread (to put features on a common scale) and the spread of the combined score
(to turn it into a percentile). One formula serves both languages.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

TARGETS = ("valence", "arousal")


class Model:
    """Base class. Subclasses implement `predict`; `train` is optional and never sees labels."""

    name: str = "model"

    @property
    def requires(self) -> list[str]:
        """Columns of X this model reads."""
        return []

    def train(self, X: pd.DataFrame) -> "Model":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return shape (n, 2): column 0 valence, column 1 arousal, each in [0, 1]."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


# A sensible starting formula. Every column is available for both languages: the nrc_*, ctx_*
# and en_* families were computed on the organisers' English translation of French speeches.
# Signs come from what each feature means; weights are hand-set (1 = core signal, 0.5 = support).
DEFAULT_WEIGHTS = {
    "valence": {
        "nrc_V_mean": 1.0,                       # average lexicon valence of matched words
        "nrc_V_fraction_above_060": 1.0,         # share of clearly positive words
        "nrc_V_fraction_below_040": -1.0,        # share of clearly negative words
        "ctx_extreme_positive_fraction": 0.5,    # very positive words
        "ctx_extreme_negative_fraction": -0.5,   # very negative words
        "en_positive_frame_density": 0.5,        # "improve", "success", "welcome", ...
        "en_negative_frame_density": -0.5,       # "fail", "crisis", "problem", ...
        "en_thanks_density": 0.5,                # thanks and congratulations
        "en_confrontation_density": -0.5,        # attacks on the other side
    },
    "arousal": {
        "nrc_A_mean": 1.0,                       # average lexicon arousal of matched words
        "nrc_A_fraction_above_060": 1.0,         # share of clearly high-arousal words
        "ctx_high_arousal_fraction": 0.5,
        "ctx_lexical_emotional_magnitude_mean": 0.5,  # how far words sit from neutral overall
        "nrc_V_mean_abs_neutral": 0.5,           # strong feeling either way tends to be heated
        "en_confrontation_density": 0.5,
        "en_emphasis_density": 0.5,
        "en_intensifier_density": 0.5,           # "very", "absolutely", ...
        "en_question_sentence_fraction": 0.25,   # rhetorical questions (English has few "!")
        "en_exclamation_sentence_fraction": 0.5, # in practice only French transcripts have "!"
        "interruption_cue_present": 0.5,
    },
}


class FormulaModel(Model):
    """score = output_scale( Σ_f w_f · z_f ), per target.

    z_f      feature f standardised with its training mean and sd, clipped to [-clip, clip] so
             a few extreme rows can't dominate.
    w_f      hand-set weight; its sign says which direction means "more positive / more heated".
    output   the combined score's percentile among training rows, mapped through the normal
             curve: center + spread · Φ⁻¹(percentile), clipped to [0, 1]. Only relative weights
             matter, and outliers can't stretch the scale.

    `center` and `spread` set the output's mean and sd. They're fixed choices: no labels (and no
    LLM statistics) may set them. The defaults put both targets on the lexicon's own scale,
    neutral = 0.5, with an sd of 0.15. Treat them as assumptions to test on the leaderboard.

    Levels: 0A-L0 = one feature with weight 1; 0A-L1 = the same weights, all ±1; 0A-L2 = the
    hand-set weights above.
    """

    def __init__(self, weights: dict | None = None, center=(0.5, 0.5), spread=(0.15, 0.15),
                 clip: float = 3.0, n_quantiles: int = 2001, name: str = "formula"):
        self.weights = {t: dict(w) for t, w in (weights or DEFAULT_WEIGHTS).items()}
        missing = set(TARGETS) - set(self.weights)
        if missing:
            raise ValueError(f"weights missing targets {sorted(missing)}")
        self.center = tuple(center)
        self.spread = tuple(spread)
        self.clip = clip
        self.n_quantiles = n_quantiles
        self.name = name
        self.stats_: dict | None = None

    @property
    def requires(self) -> list[str]:
        return sorted({f for t in TARGETS for f in self.weights[t]})

    # ------------------------------------------------------------------------------------ train
    def train(self, X: pd.DataFrame) -> "FormulaModel":
        """Measure feature means/sds and the distribution of each combined score. No labels."""
        self._check_columns(X)
        cols = self.requires
        mean = X[cols].mean()
        sd = X[cols].std(ddof=0).replace(0, 1.0)     # a constant column contributes nothing
        self.stats_ = {"mean": mean.to_dict(), "sd": sd.to_dict()}
        raw = self._raw(X)
        qs = np.linspace(0, 1, self.n_quantiles)
        self.stats_["quantiles"] = {t: np.quantile(raw[:, j], qs).tolist()
                                    for j, t in enumerate(TARGETS)}
        return self

    # ---------------------------------------------------------------------------------- predict
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.stats_ is None:
            raise RuntimeError("call train(X_train) first: the formula needs feature means and sds")
        self._check_columns(X)
        raw = self._raw(X)
        out = np.empty_like(raw)
        for j, t in enumerate(TARGETS):
            q = np.asarray(self.stats_["quantiles"][t])
            # mid-rank among the stored quantiles: ties (many speeches share a score) get the
            # middle of their range instead of an arbitrary end
            lo, hi = np.searchsorted(q, raw[:, j], "left"), np.searchsorted(q, raw[:, j], "right")
            pct = (lo + hi) / (2 * len(q))
            eps = 0.5 / len(q)
            z = norm.ppf(np.clip(pct, eps, 1 - eps))
            out[:, j] = np.clip(self.center[j] + self.spread[j] * z, 0.0, 1.0)
        return out

    def contributions(self, X: pd.DataFrame, target: str = "valence") -> pd.DataFrame:
        """w_f · z_f per feature and row, before the output scale. For the demo and sign checks."""
        Z = self._z(X, list(self.weights[target]))
        return Z * pd.Series(self.weights[target])

    # -------------------------------------------------------------------------------- internals
    def _z(self, X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        m = pd.Series(self.stats_["mean"])[cols]
        s = pd.Series(self.stats_["sd"])[cols]
        return ((X[cols].astype(float) - m) / s).clip(-self.clip, self.clip)

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for t in TARGETS:
            w = pd.Series(self.weights[t])
            cols.append((self._z(X, list(w.index)) * w).sum(axis=1).to_numpy() / w.abs().sum())
        return np.column_stack(cols)

    def _check_columns(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.requires if c not in X.columns]
        if missing:
            raise KeyError(f"X is missing columns {missing}")

    # ------------------------------------------------------------------------------ persistence
    def save(self, path) -> None:
        Path(path).write_text(json.dumps({
            "name": self.name, "weights": self.weights, "center": self.center,
            "spread": self.spread, "clip": self.clip, "n_quantiles": self.n_quantiles,
            "stats": self.stats_}, indent=1))

    @classmethod
    def load(cls, path) -> "FormulaModel":
        d = json.loads(Path(path).read_text())
        m = cls(d["weights"], d["center"], d["spread"], d["clip"], d["n_quantiles"], d["name"])
        m.stats_ = d["stats"]
        return m
