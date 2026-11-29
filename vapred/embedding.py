"""Type 2: word-embedding model.

`WordEmbedding`: self-trained word2vec vectors (one space per language, trained on training speeches only)
plus a Ridge mapping from a word's vector to its NRC valence/arousal (supervision = human word ratings).
Every word in the vocabulary gets a predicted score; a speech's score is the mean over its words.
`EmbeddingModel`: those speech scores through the usual output scale.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from .lexicon import LANG, load_nrc, tokenize
from .model import FormulaModel, Model

LANGS = ("en", "fr")


class WordEmbedding:
    def __init__(self, vectors: dict, lexicon: dict[str, pd.DataFrame]):
        """vectors: {lang: gensim KeyedVectors}; lexicon: {lang: DataFrame[V, A] indexed by word}."""
        self.vectors = vectors
        self.lexicon = lexicon
        self.table_: dict[str, np.ndarray] | None = None

    @classmethod
    def load(cls, w2v_dir, nrc_dir) -> "WordEmbedding":
        from gensim.models import Word2Vec
        vec = {l: Word2Vec.load(str(Path(w2v_dir).expanduser() / f"w2v_{l}.model")).wv for l in LANGS}
        return cls(vec, load_nrc(nrc_dir)).fit_mapping()

    @classmethod
    def train_vectors(cls, texts: pd.Series, sources: pd.Series, lexicon, vector_size=100, window=5,
                      min_count=5, epochs=5, workers=4, seed=0) -> "WordEmbedding":
        """Train word2vec (skip-gram) per language on the given (training) speeches."""
        from gensim.models import Word2Vec
        lang = sources.map(LANG)
        vec = {}
        for l in LANGS:
            sents = [tokenize(t) for t in texts[lang == l].fillna("")]
            vec[l] = Word2Vec(sentences=[s for s in sents if s], vector_size=vector_size, window=window,
                              min_count=min_count, epochs=epochs, sg=1, workers=workers, seed=seed).wv
        return cls(vec, lexicon).fit_mapping()

    def fit_mapping(self) -> "WordEmbedding":
        """Ridge vector -> NRC score per language/target, fitted on lexicon words that have a vector."""
        self.table_ = {}
        for l, wv in self.vectors.items():
            lex = self.lexicon[l]
            words = [w for w in lex.index if w in wv.key_to_index]
            X = np.stack([wv[w] for w in words])
            cols = []
            for d in ("V", "A"):
                m = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(X, lex.loc[words, d].to_numpy())
                cols.append(m.predict(wv.vectors))
            self.table_[l] = np.column_stack(cols)
        return self

    def word_score(self, word: str, lang: str):
        i = self.vectors[lang].key_to_index.get(word)
        return None if i is None else self.table_[lang][i]

    def _ids(self, text, lang):
        k2i = self.vectors[lang].key_to_index
        return [k2i[w] for w in tokenize(text) if w in k2i]

    def scores(self, texts: pd.Series, sources: pd.Series) -> np.ndarray:
        """(n, 2): mean predicted valence/arousal over each speech's in-vocabulary words (0.5 if none)."""
        out = np.full((len(texts), 2), 0.5)
        for r, (t, s) in enumerate(zip(texts.fillna(""), sources)):
            l = LANG[s]
            ids = self._ids(t, l)
            if ids:
                out[r] = self.table_[l][ids].mean(axis=0)
        return out

    def mean_vectors(self, texts: pd.Series, sources: pd.Series) -> np.ndarray:
        """(n, d): mean word2vec vector per speech (zeros if no known word). Rows from different languages
        live in different spaces: never mix them in one model."""
        d = next(iter(self.vectors.values())).vector_size
        out = np.zeros((len(texts), d), np.float32)
        for r, (t, s) in enumerate(zip(texts.fillna(""), sources)):
            l = LANG[s]
            ids = self._ids(t, l)
            if ids:
                out[r] = self.vectors[l].vectors[ids].mean(axis=0)
        return out


EMBEDDING_GROUPS = {"valence": {"word2vec": {"w2v_V": 1}}, "arousal": {"word2vec": {"w2v_A": 1}}}


class EmbeddingModel(Model):
    """Type 2. Mean word-embedding score per speech, through the usual output scale (centre 0.5, sd 0.15)."""

    groups = EMBEDDING_GROUPS

    def __init__(self, embedding: WordEmbedding, center=(0.5, 0.5), spread=(0.15, 0.15), name="embedding"):
        self.embedding = embedding
        self.center, self.spread = tuple(center), tuple(spread)
        self.name = name
        self.formula_: FormulaModel | None = None

    @property
    def requires(self) -> list[str]:
        return ["clean_text", "source"]

    def featurize(self, X: pd.DataFrame) -> pd.DataFrame:
        if {"w2v_V", "w2v_A"} <= set(X.columns):
            return X
        S = self.embedding.scores(X["clean_text"], X["source"])
        return X.assign(w2v_V=S[:, 0], w2v_A=S[:, 1])

    def train(self, X: pd.DataFrame) -> "EmbeddingModel":
        self.formula_ = FormulaModel({"valence": {"w2v_V": 1.0}, "arousal": {"w2v_A": 1.0}},
                                     center=self.center, spread=self.spread).train(self.featurize(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.formula_ is None:
            raise RuntimeError("call train(X_train) first")
        return self.formula_.predict(self.featurize(X))
