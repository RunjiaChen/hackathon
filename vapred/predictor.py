"""Predictor = feature set + model. The unit you cross-validate, ensemble, save and demo.

`predict(df)` returns a DataFrame with `id`, `valence`, `arousal`, clipped to [0, 1], so the
output can go straight into `Scorer` or be written as a submission.
"""
from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .columns import ID, SUBMISSION_NAMES, TARGETS, TEXT
from .features import FeatureSet
from .models import Model


class Predictor:
    def __init__(self, features: FeatureSet, model: Model, name: str | None = None):
        self.features = features
        self.model = model
        self.name = name or f"{features.name} -> {model.name}"

    @property
    def phase(self) -> int:
        return self.features.phase

    @property
    def needs_provided(self) -> bool:
        return self.features.needs_provided

    def fit(self, df: pd.DataFrame, Y: np.ndarray | None = None) -> "Predictor":
        Y = df[TARGETS].to_numpy(float) if Y is None else np.asarray(Y, float)
        self.model.fit(self.features.fit_transform(df), Y)
        return self

    def predict_array(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(self.features.transform(df)), 0.0, 1.0)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        P = self.predict_array(df)
        ids = df[ID].to_numpy() if ID in df.columns else np.arange(len(df))
        return pd.DataFrame({ID: ids, TARGETS[0]: P[:, 0], TARGETS[1]: P[:, 1]})

    def predict_texts(self, texts: list[str], source: str | list[str] = "uk_commons") -> pd.DataFrame:
        """Score raw speeches (live demo). Only works for predictors that don't need the
        organisers' precomputed columns."""
        if self.needs_provided:
            raise RuntimeError(f"{self.name} uses the organisers' precomputed features, which "
                               "don't exist for new text. Demo a text-only (Phase 1) predictor.")
        from .columns import language
        src = [source] * len(texts) if isinstance(source, str) else list(source)
        df = pd.DataFrame({TEXT: texts, "source": src, "lang": [language(s) for s in src]})
        return self.predict(df).drop(columns=ID).assign(text=texts)

    # ------------------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "Predictor":
        return joblib.load(path)

    def __repr__(self) -> str:
        return f"Predictor({self.name})"


class GroupedPredictor(Predictor):
    """A separate copy of the predictor per group (e.g. one for French, one for English).

    Useful when the same feature means different things per group: the `en_*` cue-word columns
    are near-empty for French speeches, and the NRC lexicon is a translation for French.
    """

    def __init__(self, features: FeatureSet, model: Model, by: str = "lang", name: str | None = None):
        super().__init__(features, model, name or f"[per {by}] {features.name} -> {model.name}")
        self.by = by

    def fit(self, df, Y=None):
        Y = df[TARGETS].to_numpy(float) if Y is None else np.asarray(Y, float)
        self.members_ = {}
        for g, idx in df.groupby(self.by).indices.items():
            p = Predictor(copy.deepcopy(self.features), copy.deepcopy(self.model))
            self.members_[g] = p.fit(df.iloc[idx], Y[idx])
        return self

    def predict_array(self, df):
        P = np.full((len(df), len(TARGETS)), np.nan)
        for g, idx in df.groupby(self.by).indices.items():
            if g not in self.members_:
                raise ValueError(f"no model for {self.by}={g!r} (not seen in training)")
            P[idx] = self.members_[g].predict_array(df.iloc[idx])
        return P


def to_submission(pred: pd.DataFrame, path: str | Path) -> None:
    """Write predictions in the competition format (id + the two long column names)."""
    out = pred[[ID, *TARGETS]].rename(columns=SUBMISSION_NAMES)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
