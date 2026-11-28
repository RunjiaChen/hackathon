"""Ensembles: combine several predictors into one.

Two kinds:
  - `MeanEnsemble`: weighted average of the members. No extra fitting; a safe default.
  - `StackingEnsemble`: a small Ridge learns how to combine the members' predictions. It must be
    trained on *out-of-fold* predictions (predictions each member made on rows it didn't train
    on); trained on in-sample predictions it would trust whichever member overfits most.

Both are Predictors, so they can be cross-validated, saved and demoed like any other.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .columns import ID, TARGETS
from .predictor import Predictor


class _Ensemble(Predictor):
    def __init__(self, members: list[Predictor], name: str):
        self.members = members
        self.name = name

    @property
    def phase(self):
        return max(m.phase for m in self.members)

    @property
    def needs_provided(self):
        return any(m.needs_provided for m in self.members)

    def fit(self, df, Y=None):
        for m in self.members:
            m.fit(df, Y)
        return self

    def _member_preds(self, df) -> np.ndarray:
        """Shape (n, n_members * 2): valence and arousal of member 0, then member 1, ..."""
        return np.hstack([m.predict_array(df) for m in self.members])


class MeanEnsemble(_Ensemble):
    def __init__(self, members: list[Predictor], weights=None, name: str | None = None):
        super().__init__(members, name or "mean(" + ", ".join(m.name for m in members) + ")")
        w = np.ones(len(members)) if weights is None else np.asarray(weights, float)
        self.weights = w / w.sum()

    def predict_array(self, df):
        P = np.stack([m.predict_array(df) for m in self.members])   # (members, n, 2)
        return np.tensordot(self.weights, P, axes=1)


class StackingEnsemble(_Ensemble):
    """Combiner per target: Ridge on all members' valence and arousal predictions.

    Typical use, with OOF files already written by scripts/run_cv.py:

        ens = StackingEnsemble([p1, p2, p3])
        ens.fit_combiner([oof1, oof2, oof3], truth)   # OOF DataFrames + truth with id/targets
        ens.fit(train_df)                             # refit members on all training rows
        ens.predict(test_df)
    """

    def __init__(self, members: list[Predictor], alpha: float = 1.0, name: str | None = None):
        super().__init__(members, name or "stack(" + ", ".join(m.name for m in members) + ")")
        self.alpha = alpha

    @staticmethod
    def stack_frames(frames: list[pd.DataFrame], ids) -> np.ndarray:
        cols = []
        for f in frames:
            f = f.set_index(ID).loc[ids]
            cols.append(f[TARGETS].to_numpy(float))
        return np.hstack(cols)

    def fit_combiner(self, oof_frames: list[pd.DataFrame], truth: pd.DataFrame) -> "StackingEnsemble":
        ids = truth[ID].to_numpy()
        Z = self.stack_frames(oof_frames, ids)
        Y = truth[TARGETS].to_numpy(float)
        self.combiners_ = [Ridge(alpha=self.alpha).fit(Z, Y[:, j]) for j in range(len(TARGETS))]
        return self

    def combine(self, Z: np.ndarray) -> np.ndarray:
        return np.clip(np.column_stack([c.predict(Z) for c in self.combiners_]), 0, 1)

    def predict_array(self, df):
        return self.combine(self._member_preds(df))

    def weights(self) -> pd.DataFrame:
        names = [f"{m.name}:{t}" for m in self.members for t in TARGETS]
        return pd.DataFrame({t: c.coef_ for t, c in zip(TARGETS, self.combiners_)}, index=names)


def cv_combiner(oof_frames: list[pd.DataFrame], truth: pd.DataFrame, alpha: float = 1.0
                ) -> pd.DataFrame:
    """Honest score for a stacking combiner without refitting any member.

    `truth` needs id, targets and fold. For each fold f the combiner is fitted on the OOF
    predictions of the other folds and applied to fold f. Returns OOF predictions of the stack.
    """
    ids = truth[ID].to_numpy()
    Z = StackingEnsemble.stack_frames(oof_frames, ids)
    Y = truth[TARGETS].to_numpy(float)
    P = np.zeros_like(Y)
    folds = truth["fold"].to_numpy()
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        for j in range(len(TARGETS)):
            P[va, j] = Ridge(alpha=alpha).fit(Z[tr], Y[tr, j]).predict(Z[va])
    P = np.clip(P, 0, 1)
    return pd.DataFrame({ID: ids, TARGETS[0]: P[:, 0], TARGETS[1]: P[:, 1]})
