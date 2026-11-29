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

    def featurize(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add any columns the model computes from raw text. Default: none."""
        return X

    def save_fitted(self, path) -> None:
        """Pickle the whole fitted model (statistics, word vectors, lookup tables) for inference-only use."""
        import pickle
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load_fitted(path) -> "Model":
        import pickle
        with open(Path(path).expanduser(), "rb") as f:
            return pickle.load(f)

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

    Subclasses can build extra columns from the provided ones by overriding `derive` and listing
    them in `derived` (and the columns they read in `derive_inputs`).
    """

    derived: tuple[str, ...] = ()        # columns created by derive(), not read from X
    derive_inputs: tuple[str, ...] = ()  # provided columns that derive() reads

    def __init__(self, weights: dict | None = None, center=(0.5, 0.5), spread=(0.15, 0.15),
                 clip: float = 3.0, n_quantiles: int = 2001, name: str = "formula",
                 evidence_k: float | None = None):
        self.weights = {t: dict(w) for t, w in (weights or DEFAULT_WEIGHTS).items()}
        missing = set(TARGETS) - set(self.weights)
        if missing:
            raise ValueError(f"weights missing targets {sorted(missing)}")
        self.center = tuple(center)
        self.spread = tuple(spread)
        self.clip = clip
        self.n_quantiles = n_quantiles
        self.name = name
        # Evidence shrinkage: multiply each combined score by n / (n + k), n = number of
        # NRC-matched words. A speech whose score rests on one or two words is pulled toward the
        # average; well-evidenced speeches keep theirs. None = off.
        self.evidence_k = evidence_k
        self.stats_: dict | None = None

    @property
    def features(self) -> list[str]:
        """Columns the formula weights (provided or derived)."""
        return sorted({f for t in TARGETS for f in self.weights[t]})

    @property
    def requires(self) -> list[str]:
        """Provided columns X must contain."""
        cols = (set(self.features) - set(self.derived)) | set(self.derive_inputs)
        if self.evidence_k is not None:
            cols.add("nrc_hit_count_log")            # ln(1 + number of NRC-matched words)
        return sorted(cols)

    def derive(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add derived columns. Default: none."""
        return X

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_columns(X)
        return self.derive(X)

    # ------------------------------------------------------------------------------------ train
    def train(self, X: pd.DataFrame) -> "FormulaModel":
        """Measure feature means/sds and the distribution of each combined score. No labels."""
        X = self._prepare(X)
        cols = self.features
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
        raw = self._raw(self._prepare(X))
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
        Z = self._z(self._prepare(X), list(self.weights[target]))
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
        raw = np.column_stack(cols)
        if self.evidence_k is not None:
            n = np.expm1(X["nrc_hit_count_log"].to_numpy(float))
            raw = raw * (n / (n + self.evidence_k))[:, None]
        return raw

    def _check_columns(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.requires if c not in X.columns]
        if missing:
            raise KeyError(f"X is missing columns {missing}")

    # ------------------------------------------------------------------------------ persistence
    def _extra_params(self) -> dict:
        """Constructor arguments a subclass adds; saved alongside the base ones."""
        return {}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({
            "class": type(self).__name__, "name": self.name, "weights": self.weights,
            "center": self.center, "spread": self.spread, "clip": self.clip,
            "n_quantiles": self.n_quantiles, "evidence_k": self.evidence_k,
            "extra": self._extra_params(),
            "stats": self.stats_}, indent=1))

    @classmethod
    def load(cls, path) -> "FormulaModel":
        d = json.loads(Path(path).read_text())
        m = cls(weights=d["weights"], center=d["center"], spread=d["spread"], clip=d["clip"],
                n_quantiles=d["n_quantiles"], name=d["name"], evidence_k=d.get("evidence_k"),
                **d.get("extra", {}))
        m.stats_ = d["stats"]
        return m


# ------------------------------------------------------------------------------------ negation
NEGATION_INPUTS = (
    "nrc_V_mean", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040",
    "ctx_negation_scope_hit_fraction",       # h: share of NRC hits within 4 tokens after a negation
    "ctx_negation_scope_valence_mean",       # v̄n: their mean valence (0.5 if none)
    "ctx_negation_scope_positive_fraction",  # share of NRC hits that are V>0.6 and negated
    "ctx_negation_scope_negative_fraction",  # share of NRC hits that are V<0.4 and negated
)
_NEG_SWAP = {"nrc_V_mean": "nrc_V_mean_neg",
             "nrc_V_fraction_above_060": "nrc_V_fraction_above_060_neg",
             "nrc_V_fraction_below_040": "nrc_V_fraction_below_040_neg"}


def negation_weights() -> dict:
    """0A-L1 weights (signs of DEFAULT_WEIGHTS, all ±1) with the three lexicon valence features
    replaced by their negation-corrected versions. Arousal is unchanged."""
    w = {t: {f: float(np.sign(v)) for f, v in ws.items()} for t, ws in DEFAULT_WEIGHTS.items()}
    w["valence"] = {_NEG_SWAP.get(f, f): v for f, v in w["valence"].items()}
    return w


class NegationFormulaModel(FormulaModel):
    """FormulaModel whose lexicon valence accounts for negation ("not good", "pas efficace").

    The provided NRC features average every matched word, including words right after "not".
    The ctx_negation_scope_* features say how many matched words were negated (h, a share of all
    matched words, the same denominator as nrc_V_mean) and their mean valence v̄n. Re-scoring
    each negated word as v -> 0.5 - λ(v - 0.5) changes the mean exactly by -(1+λ)·h·(v̄n - 0.5):

      negation="flip"     λ = 1: "not good" counts like "bad" (polarity reversed)
      negation="neutral"  λ = 0: "not good" counts as neutral (polarity removed)

    The shares of clearly positive (>0.6) / negative (<0.4) words are corrected the same way:
    negated positives leave the positive share (and, with flip, join the negative share), and
    vice versa. Works for both languages: French speeches were translated before these features
    were computed. No labels are used.
    """

    derived = tuple(_NEG_SWAP.values())
    derive_inputs = NEGATION_INPUTS

    def __init__(self, weights: dict | None = None, negation: str = "flip", **kw):
        if negation not in ("flip", "neutral"):
            raise ValueError("negation must be 'flip' or 'neutral'")
        self.negation = negation
        kw.setdefault("name", f"negation_{negation}")
        super().__init__(weights or negation_weights(), **kw)

    def _extra_params(self) -> dict:
        return {"negation": self.negation}

    def derive(self, X: pd.DataFrame) -> pd.DataFrame:
        lam = 1.0 if self.negation == "flip" else 0.0
        h = X["ctx_negation_scope_hit_fraction"].astype(float)
        vn = X["ctx_negation_scope_valence_mean"].astype(float)
        pos = X["ctx_negation_scope_positive_fraction"].astype(float)
        neg = X["ctx_negation_scope_negative_fraction"].astype(float)
        return X.assign(
            nrc_V_mean_neg=(X["nrc_V_mean"] - (1 + lam) * h * (vn - 0.5)).clip(0, 1),
            nrc_V_fraction_above_060_neg=(X["nrc_V_fraction_above_060"] - pos + lam * neg).clip(0, 1),
            nrc_V_fraction_below_040_neg=(X["nrc_V_fraction_below_040"] - neg + lam * pos).clip(0, 1),
        )


# --------------------------------------------------------------------------- evidence weighting
LEXICON_COLUMNS = ("nrc_V_mean_neg", "nrc_V_fraction_above_060_neg", "nrc_V_fraction_below_040_neg",
                   "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction",
                   "nrc_A_mean", "nrc_A_fraction_above_060", "ctx_high_arousal_fraction",
                   "ctx_lexical_emotional_magnitude_mean", "nrc_V_mean_abs_neutral")
EMBEDDING_COLUMNS = ("w2v_V", "w2v_A")


class EvidenceFormulaModel(NegationFormulaModel):
    """Negation-flip formula whose LEXICON-BASED inputs are shrunk toward their training mean by n / (n + k).

    n = number of NRC-matched words (from nrc_hit_count_log) for the NRC/ctx columns, and the word count
    (n_words) for the word-embedding scores. A 2-word text keeps ~30% of its lexicon signal, a long speech
    almost all of it; punctuation, cue-word and speech-type inputs are never shrunk, so they carry short texts.
    """

    def __init__(self, weights: dict, k: float = 5.0, **kw):
        kw.setdefault("name", "evidence_formula")
        super().__init__(weights, negation="flip", **kw)
        self.k = k
        self.mu_ = None

    @property
    def requires(self) -> list[str]:
        return sorted(set(super().requires) | {"nrc_hit_count_log", "n_words"})

    def derive(self, X: pd.DataFrame) -> pd.DataFrame:
        X = super().derive(X)
        if self.mu_ is None:
            return X
        X = X.copy()
        n = np.expm1(X["nrc_hit_count_log"].astype(float))
        e_lex = n / (n + self.k)
        w = X["n_words"].astype(float)
        e_emb = w / (w + self.k)
        for c in LEXICON_COLUMNS:
            if c in X and c in self.mu_:
                X[c] = self.mu_[c] + e_lex * (X[c] - self.mu_[c])
        for c in EMBEDDING_COLUMNS:
            if c in X and c in self.mu_:
                X[c] = self.mu_[c] + e_emb * (X[c] - self.mu_[c])
        return X

    def train(self, X: pd.DataFrame) -> "EvidenceFormulaModel":
        Xd = NegationFormulaModel.derive(self, X)
        self.mu_ = Xd[[c for c in LEXICON_COLUMNS + EMBEDDING_COLUMNS if c in Xd]].mean()
        return super().train(X)


def build_weights(groups: dict, weighting: str = "feature") -> dict:
    """groups = {target: {group: {feature: sign}}} -> FormulaModel weights.
    'feature': every feature weight = its sign (±1).  'group': each group's total weight = 1."""
    if weighting not in ("feature", "group"):
        raise ValueError("weighting must be 'feature' or 'group'")
    out = {}
    for t, gs in groups.items():
        out[t] = {}
        for g, fs in gs.items():
            for f, s in fs.items():
                out[t][f] = float(np.sign(s)) / (len(fs) if weighting == "group" else 1)
    return out
