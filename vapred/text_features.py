"""Features computed from the raw speech text (`clean_text`): speech types and the short-exclamation flag.

Speech types are fixed text patterns (French for assemblee/senat, English for uk_commons/us_congress):
  type_tribute     hommage, félicit…, condoléances | pay tribute, congratulat…, passed away, birthday, …
  type_approval    <= 6 words: très bien, bravo, exactement | hear hear, well said, quite right, …
  type_protest     <= 6 words: non, faux, honte, scandale | no, shame, rubbish, … (0 if also approval)
  type_procedural  <= 40 words: la parole est à, avis de la commission | I yield, unanimous consent, …
  short_exclaim    <= 6 words and the organisers' exclamation_present flag
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .lexicon import LANG

I = re.IGNORECASE
PATTERNS = {
    "tribute": {
        "fr": re.compile(r"\b(hommage|félicit\w*|condoléances|salue\w* la mémoire|anniversaire|décès|nous a quittés)", I),
        "en": re.compile(r"\b(pay(?:s|ing)? tribute|tribute to|congratulat\w*|commend\w*|in (?:loving )?memory|passed away"
                         r"|condolence\w*|birthday|anniversary)", I)},
    "approval": {
        "fr": re.compile(r"\b(très bien|bravo|exactement|tout à fait|c'est vrai|excellent|parfait)\b", I),
        "en": re.compile(r"\b(hear,? hear|well said|quite right|exactly|excellent|bravo)\b", I)},
    "protest": {
        "fr": re.compile(r"(\bnon\b|\bfaux\b|\bhonte\b|scandal\w*|menteur|mensonge|arrêtez|n'importe quoi|ridicule"
                         r"|inadmissible|démission|assez\s*!)", I),
        "en": re.compile(r"\b(no|shame|shameful|rubbish|nonsense|disgrace\w*|resign|liar|ridiculous|withdraw)\b", I)},
    "procedural": {
        "fr": re.compile(r"(la parole est à|avis de la commission|quel est l'avis|^\s*(avis\s+)?(dé)?favorable|la séance est"
                         r"|je mets aux voix|je suis saisi|est adopté|n'est pas adopté|retiré|sous-amendement)", I),
        "en": re.compile(r"(\bi yield\b|yield back|yield the floor|unanimous consent|\bi move\b|suspend the rules"
                         r"|point of order|the clerk will|reserve the balance|absence of a quorum|i beg to move"
                         r"|the question is on|order\.\s*order)", I)},
}
MAX_WORDS = {"approval": 6, "protest": 6, "procedural": 40}
TEXT_COLUMNS = ["n_words", "type_tribute", "type_approval", "type_protest", "type_procedural", "short_exclaim"]


def speech_types(texts: pd.Series, sources: pd.Series) -> pd.DataFrame:
    """n_words and the four type flags (float32), one row per speech."""
    texts = texts.fillna("").astype(str)
    nw = texts.str.split().str.len().to_numpy()
    lang = sources.map(LANG).to_numpy()
    out = {"n_words": nw}
    for typ, pats in PATTERNS.items():
        hit = np.array([bool(pats[l].search(t)) for l, t in zip(lang, texts)])
        if typ in MAX_WORDS:
            hit &= nw <= MAX_WORDS[typ]
        out[f"type_{typ}"] = hit.astype("float32")
    df = pd.DataFrame(out, index=texts.index)
    df.loc[df["type_approval"] == 1, "type_protest"] = 0.0
    return df


def add_text_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add any missing TEXT_COLUMNS (needs clean_text and source; short_exclaim needs exclamation_present)."""
    missing = [c for c in TEXT_COLUMNS if c not in X.columns]
    if not missing:
        return X
    X = X.copy()
    if any(c != "short_exclaim" for c in missing):
        T = speech_types(X["clean_text"], X["source"])
        for c in T.columns:
            if c not in X.columns:
                X[c] = T[c]
    if "short_exclaim" not in X.columns:
        X["short_exclaim"] = ((X["n_words"] <= 6) & (X["exclamation_present"] > 0)).astype("float32")
    return X
