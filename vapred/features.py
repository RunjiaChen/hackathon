"""Feature sets: turn a DataFrame of speeches into a model-ready matrix.

Every feature set has the same interface (`fit(df)`, `transform(df)`), so Phase 0 and Phase 1
models are built from the same parts. `FeatureUnion` glues several sets side by side.

`needs_provided` says whether the set reads the organisers' precomputed columns. Those exist only
for rows of the provided files, so a predictor using them cannot score a new speech typed in
during a live demo. Sets that work from `clean_text` alone (TF-IDF, your own Phase 1 features)
can.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .columns import ALL_FAMILIES, TEXT, family_columns


class FeatureSet(ABC):
    name: str = "features"
    phase: int = 0
    needs_provided: bool = False

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "FeatureSet":
        ...

    @abstractmethod
    def transform(self, df: pd.DataFrame):
        """Return a 2-D numpy array or scipy sparse matrix with one row per row of df."""

    def fit_transform(self, df: pd.DataFrame):
        return self.fit(df).transform(df)

    def feature_names(self) -> list[str]:
        return []

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"


class ProvidedFeatures(FeatureSet):
    """The organisers' numeric columns, selected by family (surface, native, en, nrc, ctx, glove).

    Missing values are filled with the training median; with `standardise=True` each column is
    scaled to mean 0, sd 1 (needed for linear models and neural nets, harmless for trees).
    """
    phase = 0
    needs_provided = True

    def __init__(self, families=ALL_FAMILIES, standardise: bool = True):
        self.families = list(families)
        self.standardise = standardise
        self.name = "provided[" + ",".join(self.families) + "]"

    def fit(self, df):
        self.columns_ = family_columns(df.columns, self.families)
        if not self.columns_:
            raise ValueError(f"no columns found for families {self.families}")
        X = df[self.columns_].to_numpy(np.float32)
        self.imputer_ = SimpleImputer(strategy="median").fit(X)
        X = self.imputer_.transform(X)
        self.scaler_ = StandardScaler().fit(X) if self.standardise else None
        return self

    def transform(self, df):
        X = self.imputer_.transform(df[self.columns_].to_numpy(np.float32))
        if self.scaler_ is not None:
            X = self.scaler_.transform(X)
        return X.astype(np.float32)

    def feature_names(self):
        return list(self.columns_)


class OneHot(FeatureSet):
    """One-hot encoding of a categorical column such as `source` or `lang`."""
    phase = 0
    needs_provided = False      # `source` is known for a demo speech if you say where it is from

    def __init__(self, column: str = "source"):
        self.column = column
        self.name = f"onehot[{column}]"

    def fit(self, df):
        self.levels_ = sorted(df[self.column].astype(str).unique())
        return self

    def transform(self, df):
        v = df[self.column].astype(str).to_numpy()
        return np.stack([(v == lv) for lv in self.levels_], axis=1).astype(np.float32)

    def feature_names(self):
        return [f"{self.column}={lv}" for lv in self.levels_]


class TfidfText(FeatureSet):
    """TF-IDF on `clean_text`. Phase 1 (computed from raw text, not provided).

    analyzer="word" with ngram_range=(1, 2) captures words and word pairs; analyzer="char_wb"
    with (3, 5) captures word pieces, which copes with French inflection and typos.
    """
    phase = 1
    needs_provided = False

    def __init__(self, analyzer: str = "word", ngram_range=(1, 2), max_features: int = 200_000,
                 min_df: int = 3, sublinear_tf: bool = True):
        self.params = dict(analyzer=analyzer, ngram_range=tuple(ngram_range),
                           max_features=max_features, min_df=min_df, sublinear_tf=sublinear_tf,
                           dtype=np.float32, lowercase=True)
        self.name = f"tfidf[{analyzer},{ngram_range[0]}-{ngram_range[1]}]"

    def fit(self, df):
        self.vec_ = TfidfVectorizer(**self.params).fit(df[TEXT].fillna("").astype(str))
        return self

    def transform(self, df):
        return self.vec_.transform(df[TEXT].fillna("").astype(str))

    def feature_names(self):
        return list(self.vec_.get_feature_names_out())


class FeatureUnion(FeatureSet):
    """Several feature sets side by side. The output is sparse if any part is sparse."""

    def __init__(self, parts: list[FeatureSet]):
        self.parts = parts
        self.name = " + ".join(p.name for p in parts)
        self.phase = max(p.phase for p in parts)
        self.needs_provided = any(p.needs_provided for p in parts)

    def fit(self, df):
        for p in self.parts:
            p.fit(df)
        return self

    def transform(self, df):
        mats = [p.transform(df) for p in self.parts]
        if any(sp.issparse(m) for m in mats):
            return sp.hstack([sp.csr_matrix(m) for m in mats], format="csr", dtype=np.float32)
        return np.hstack(mats)

    def feature_names(self):
        return [n for p in self.parts for n in p.feature_names()]
