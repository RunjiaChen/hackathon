"""Type 4: distilled model.

A teacher (any trained Model, e.g. the ensemble) scores the training speeches; a small MLP per language learns
to reproduce the teacher's standardised valence/arousal from the speech's mean word2vec vector. The student
needs only the raw text, so it can score sentences typed in during a demo. Labels are never used.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .embedding import LANGS, WordEmbedding
from .lexicon import LANG
from .model import FormulaModel, Model


def _mlp(d: int, hidden: tuple) -> nn.Module:
    layers, prev = [], d
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.SiLU(), nn.Dropout(0.1)]
        prev = h
    layers.append(nn.Linear(prev, 2))
    return nn.Sequential(*layers)


class DistilledModel(Model):
    def __init__(self, teacher: Model, embedding: WordEmbedding, hidden=(200,), max_epochs=40, patience=4,
                 lr=1e-3, batch_size=2048, seed=0, name="distilled"):
        self.teacher, self.embedding = teacher, embedding
        self.hidden, self.max_epochs, self.patience = tuple(hidden), max_epochs, patience
        self.lr, self.batch_size, self.seed = lr, batch_size, seed
        self.name = name
        self.nets_: dict[str, nn.Module] = {}
        self.xstats_: dict[str, tuple] = {}            # per-language input mean / sd
        self.scale_: FormulaModel | None = None

    @property
    def requires(self) -> list[str]:
        return ["clean_text", "source"]

    def _fit_one(self, X: np.ndarray, Y: np.ndarray) -> nn.Module:
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        held = torch.rand(len(X), generator=g) < 0.1
        net = _mlp(X.shape[1], self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-5)
        Xt, Yt = torch.tensor(X), torch.tensor(Y)
        best, state, bad = np.inf, None, 0
        for _ in range(self.max_epochs):
            net.train()
            idx = torch.where(~held)[0][torch.randperm(int((~held).sum()), generator=g)]
            for s in range(0, len(idx), self.batch_size):
                b = idx[s:s + self.batch_size]
                loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                hl = ((net(Xt[held]) - Yt[held]) ** 2).mean().item()
            if hl < best - 1e-5:
                best, state, bad = hl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(state)
        return net.eval()

    def _student(self, texts: pd.Series, sources: pd.Series) -> np.ndarray:
        V = self.embedding.mean_vectors(texts, sources)
        lang = sources.map(LANG).to_numpy()
        out = np.zeros((len(V), 2), np.float32)
        with torch.no_grad():
            for l in LANGS:
                m = lang == l
                if m.any():
                    mu, sd = self.xstats_[l]
                    out[m] = self.nets_[l](torch.tensor((V[m] - mu) / sd)).numpy()
        return out

    def train(self, X: pd.DataFrame, teacher_scores: np.ndarray | None = None) -> "DistilledModel":
        """X: training speeches (clean_text, source, plus whatever the teacher needs).
        teacher_scores: optional precomputed teacher.predict(X)."""
        T = self.teacher.predict(X) if teacher_scores is None else np.asarray(teacher_scores)
        mu, sd = T.mean(0), T.std(0)
        Tz = ((T - mu) / sd).astype(np.float32)
        V = self.embedding.mean_vectors(X["clean_text"], X["source"])
        lang = X["source"].map(LANG).to_numpy()
        for l in LANGS:
            m = lang == l
            if m.any():
                mu, sd = V[m].mean(0), V[m].std(0) + 1e-6
                self.xstats_[l] = (mu, sd)
                self.nets_[l] = self._fit_one(((V[m] - mu) / sd).astype(np.float32), Tz[m])
        S = self._student(X["clean_text"], X["source"])
        self.scale_ = FormulaModel({"valence": {"sV": 1.0}, "arousal": {"sA": 1.0}}).train(
            pd.DataFrame({"sV": S[:, 0], "sA": S[:, 1]}))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.scale_ is None:
            raise RuntimeError("call train(X_train) first")
        S = self._student(X["clean_text"], X["source"])
        return self.scale_.predict(pd.DataFrame({"sV": S[:, 0], "sA": S[:, 1]}))

    def predict_text(self, texts: list[str], source: str = "uk_commons") -> np.ndarray:
        """Demo: score raw sentences (source picks the language: uk_commons/us_congress = en, assemblee/senat = fr)."""
        return self.predict(pd.DataFrame({"clean_text": texts, "source": source}))

    def save(self, path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "DistilledModel":
        with open(path, "rb") as f:
            return pickle.load(f)
