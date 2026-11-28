"""Models: matrix in, (n, 2) predictions out (column 0 = valence, column 1 = arousal).

All models predict both targets at once, so predictors and ensembles never special-case a model.
Models that only handle one target (LightGBM) are wrapped by `PerTarget`.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor


class Model(ABC):
    name: str = "model"

    @abstractmethod
    def fit(self, X, Y: np.ndarray) -> "Model":
        ...

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"


class MeanModel(Model):
    """Always predicts the training mean. The floor every other model must beat."""
    name = "mean"

    def fit(self, X, Y):
        self.mean_ = np.asarray(Y, float).mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mean_, (X.shape[0], 1))


class RidgeModel(Model):
    """Linear regression with an L2 penalty. Works on dense and sparse (TF-IDF) input."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.name = f"ridge(a={alpha})"

    def fit(self, X, Y):
        self.model_ = Ridge(alpha=self.alpha).fit(X, Y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class MLPModel(Model):
    """Small feed-forward neural network (scikit-learn). Needs standardised dense input."""

    def __init__(self, hidden=(256, 128), alpha: float = 1e-4, max_iter: int = 30,
                 batch_size: int = 1024, seed: int = 0):
        self.params = dict(hidden_layer_sizes=tuple(hidden), alpha=alpha, max_iter=max_iter,
                           batch_size=batch_size, early_stopping=True, random_state=seed)
        self.name = f"mlp{tuple(hidden)}"

    def fit(self, X, Y):
        self.model_ = MLPRegressor(**self.params).fit(X, Y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class PerTarget(Model):
    """Fits one copy of a single-output model per target."""

    def __init__(self, base: Model):
        self.base = base
        self.name = f"per_target({base.name})"

    def fit(self, X, Y):
        Y = np.asarray(Y, float)
        self.models_ = [copy.deepcopy(self.base).fit(X, Y[:, j]) for j in range(Y.shape[1])]
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models_])


class LGBMModel(Model):
    """Gradient-boosted trees (LightGBM), single target; use `LGBM(...)` for both targets."""

    def __init__(self, n_estimators: int = 2000, learning_rate: float = 0.05,
                 num_leaves: int = 127, min_child_samples: int = 50, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, n_jobs: int = -1, seed: int = 0):
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=min_child_samples,
                           subsample=subsample, subsample_freq=1,
                           colsample_bytree=colsample_bytree, n_jobs=n_jobs,
                           random_state=seed, verbose=-1)
        self.name = f"lgbm(n={n_estimators},lr={learning_rate},leaves={num_leaves})"

    def fit(self, X, y):
        import lightgbm as lgb      # imported lazily: only needed if you use this model
        self.model_ = lgb.LGBMRegressor(**self.params).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def LGBM(**kw) -> PerTarget:
    return PerTarget(LGBMModel(**kw))
