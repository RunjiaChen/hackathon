"""Type 1: handcrafted-feature model.

A fixed formula over the organisers' provided columns plus our text features (speech types, short
exclamation). Nothing is learned from labels: train() only measures feature means/sds and the distribution
of the combined score. Features are organised in evidence groups so an ensemble can weight per group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import EvidenceFormulaModel, Model, build_weights
from .text_features import add_text_features

# {target: {group: {feature: sign}}}. The *_neg columns are the negation-corrected NRC valence features
# derived by NegationFormulaModel from the organisers' ctx_negation_scope_* columns.
HANDCRAFTED_GROUPS = {
    "valence": {
        "lexicon": {"nrc_V_mean_neg": 1, "nrc_V_fraction_above_060_neg": 1, "nrc_V_fraction_below_040_neg": -1,
                    "ctx_extreme_positive_fraction": 1, "ctx_extreme_negative_fraction": -1},
        "cue words": {"en_positive_frame_density": 1, "en_negative_frame_density": -1, "en_thanks_density": 1,
                      "en_confrontation_density": -1},
        "speech types": {"type_tribute": 1, "type_approval": 1, "type_protest": -1},
    },
    "arousal": {
        "lexicon": {"nrc_A_mean": 1, "nrc_A_fraction_above_060": 1, "ctx_high_arousal_fraction": 1,
                    "ctx_lexical_emotional_magnitude_mean": 1, "nrc_V_mean_abs_neutral": 1},
        "cue words": {"en_confrontation_density": 1, "en_emphasis_density": 1, "en_intensifier_density": 1},
        "form": {"en_question_sentence_fraction": 1, "en_exclamation_sentence_fraction": 1,
                 "interruption_cue_present": 1, "short_exclaim": 1},
        "speech types": {"type_protest": 1, "type_procedural": -1},
    },
}


class FormulaEnsembleBase(Model):
    """Shared engine for formula models built from evidence groups (types 1 and 3)."""

    groups: dict

    def __init__(self, weighting: str = "feature", evidence_k: float = 5.0, procedural_rule: bool = True,
                 center=(0.5, 0.5), spread=(0.15, 0.15), name: str = "formula"):
        self.weighting = weighting
        self.evidence_k = evidence_k
        self.procedural_rule = procedural_rule
        self.center, self.spread = tuple(center), tuple(spread)
        self.name = name
        self.engine_: EvidenceFormulaModel | None = None

    def weights(self) -> dict:
        return build_weights(self.groups, self.weighting)

    def featurize(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_text_features(X)

    @property
    def requires(self) -> list[str]:
        eng = self.engine_ or EvidenceFormulaModel(self.weights(), k=self.evidence_k)
        return eng.requires

    def train(self, X: pd.DataFrame):
        X = self.featurize(X)
        self.engine_ = EvidenceFormulaModel(self.weights(), k=self.evidence_k, center=self.center,
                                            spread=self.spread, name=self.name).train(X)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.engine_ is None:
            raise RuntimeError("call train(X_train) first")
        X = self.featurize(X)
        p = self.engine_.predict(X)
        if self.procedural_rule:
            p[X["type_procedural"].to_numpy() == 1, 0] = 0.5     # procedural lines: neutral valence
        return p

    def contributions(self, X: pd.DataFrame, target: str = "valence") -> pd.DataFrame:
        return self.engine_.contributions(self.featurize(X), target)


class HandcraftedModel(FormulaEnsembleBase):
    """Type 1. Provided columns (negation-corrected NRC, ctx, cue words, punctuation) + speech types,
    with evidence weighting and the procedural rule. weighting='feature' (±1 each) or 'group'."""

    groups = HANDCRAFTED_GROUPS

    def __init__(self, weighting: str = "feature", **kw):
        kw.setdefault("name", "handcrafted")
        super().__init__(weighting=weighting, **kw)
