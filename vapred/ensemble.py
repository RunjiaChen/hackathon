"""Type 3: ensemble of handcrafted and embedding models.

Members contribute their evidence groups; the ensemble is one evidence-weighted formula over all of them:
  weighting='feature'  every feature ±1             -> equals S3, the leaderboard best (0.44 / 0.44)
  weighting='group'    every evidence group weight 1 -> equals SB1 (word2vec gets its own vote)
"""
from __future__ import annotations

import pandas as pd

from .handcrafted import FormulaEnsembleBase


class EnsembleModel(FormulaEnsembleBase):
    def __init__(self, members: list, weighting: str = "feature", **kw):
        kw.setdefault("name", f"ensemble_{weighting}")
        super().__init__(weighting=weighting, **kw)
        self.members = members
        groups: dict = {}
        for m in members:
            for t, gs in m.groups.items():
                for g, fs in gs.items():
                    groups.setdefault(t, {}).setdefault(g, {}).update(fs)
        self.groups = groups

    def featurize(self, X: pd.DataFrame) -> pd.DataFrame:
        X = super().featurize(X)
        for m in self.members:
            X = m.featurize(X)
        return X
