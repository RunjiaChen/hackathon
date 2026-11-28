"""Named experiments. Add a line here, then run `python scripts/run_cv.py <name>`.

Each entry is a function returning a fresh, unfitted Predictor (a fresh one per fold matters:
nothing fitted on one fold may leak into another). Names start with p0_ (provided features only)
or p1_ (own features). Within a phase, entries are listed in order of increasing complexity.
"""
from __future__ import annotations

from .features import FeatureUnion, OneHot, ProvidedFeatures, TfidfText
from .models import LGBM, MeanModel, MLPModel, RidgeModel
from .predictor import GroupedPredictor, Predictor

PROVIDED = ["surface", "native", "en", "nrc", "ctx", "glove"]

REGISTRY = {
    # ---------------------------------------------------------- Phase 0: provided features only
    # L0 floors: what you get without reading the speech at all.
    "p0_mean": lambda: Predictor(OneHot("source"), MeanModel(), "p0_mean"),
    "p0_source_mean": lambda: Predictor(OneHot("source"), RidgeModel(alpha=1e-6), "p0_source_mean"),
    # L1 linear on everything provided (+ source).
    "p0_ridge": lambda: Predictor(
        FeatureUnion([ProvidedFeatures(PROVIDED), OneHot("source")]), RidgeModel(10.0), "p0_ridge"),
    # Ablations: which families carry the signal?
    "p0_ridge_nrc_ctx": lambda: Predictor(
        FeatureUnion([ProvidedFeatures(["nrc", "ctx"]), OneHot("source")]), RidgeModel(10.0),
        "p0_ridge_nrc_ctx"),
    "p0_ridge_no_glove": lambda: Predictor(
        FeatureUnion([ProvidedFeatures(["surface", "native", "en", "nrc", "ctx"]), OneHot("source")]),
        RidgeModel(10.0), "p0_ridge_no_glove"),
    # L2 linear, one model per language.
    "p0_ridge_lang": lambda: GroupedPredictor(
        FeatureUnion([ProvidedFeatures(PROVIDED), OneHot("source")]), RidgeModel(10.0), by="lang",
        name="p0_ridge_lang"),
    # L3 gradient-boosted trees.
    "p0_lgbm": lambda: Predictor(
        FeatureUnion([ProvidedFeatures(PROVIDED, standardise=False), OneHot("source")]),
        LGBM(n_estimators=1500, learning_rate=0.05, num_leaves=127), "p0_lgbm"),
    # L4 small neural network.
    "p0_mlp": lambda: Predictor(
        FeatureUnion([ProvidedFeatures(PROVIDED), OneHot("source")]), MLPModel((256, 128)), "p0_mlp"),

    # ------------------------------------------------------------------- Phase 1: own features
    # L1 TF-IDF baselines (text only: these can be demoed live on new speeches).
    "p1_tfidf_word_ridge": lambda: Predictor(
        FeatureUnion([TfidfText("word", (1, 2)), OneHot("source")]), RidgeModel(3.0),
        "p1_tfidf_word_ridge"),
    "p1_tfidf_char_ridge": lambda: Predictor(
        FeatureUnion([TfidfText("char_wb", (3, 5), max_features=300_000), OneHot("source")]),
        RidgeModel(3.0), "p1_tfidf_char_ridge"),
    # L2 TF-IDF + provided features in one linear model.
    "p1_tfidf_plus_provided_ridge": lambda: Predictor(
        FeatureUnion([TfidfText("word", (1, 2)), ProvidedFeatures(PROVIDED), OneHot("source")]),
        RidgeModel(3.0), "p1_tfidf_plus_provided_ridge"),
}


def get(name: str):
    if name not in REGISTRY:
        raise KeyError(f"unknown experiment {name!r}. Known: {', '.join(REGISTRY)}")
    return REGISTRY[name]
