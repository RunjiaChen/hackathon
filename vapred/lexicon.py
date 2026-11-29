"""NRC VAD lexicons and the word splitter shared by every text-based model.

English: NRC VAD v2.1 single words, rescaled from [-1, 1] to [0, 1]. This is the version the organisers
used (it recomputes their nrc_V_mean at r = 0.95).
French: NRC VAD v1's machine-translated French words, joined via their English word to the v2.1 scores, so
both languages share one scale. Multi-word translations are dropped; duplicates are averaged.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

TOKEN = re.compile(r"[^\W\d_]+")          # runs of letters (any alphabet); "l'homme" -> l, homme
WORD_ONLY = re.compile(r"^[^\W\d_]+$")
LANG = {"uk_commons": "en", "us_congress": "en", "assemblee": "fr", "senat": "fr"}


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


def load_nrc(nrc_dir) -> dict[str, pd.DataFrame]:
    """{"en": DataFrame[V, A] indexed by word, "fr": ...}, scores in [0, 1]."""
    nrc = Path(nrc_dir).expanduser()
    v2 = pd.read_csv(nrc / "v2.1/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt",
                     sep="\t", keep_default_na=False)
    v2 = v2.rename(columns={"term": "en", "valence": "V", "arousal": "A", "dominance": "D"})
    v2[["V", "A", "D"]] = (v2[["V", "A", "D"]] + 1) / 2
    v2["en"] = v2["en"].str.lower()
    en = v2[v2["en"].str.match(WORD_ONLY)].groupby("en")[["V", "A"]].mean()

    fr = pd.read_csv(nrc / "v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt",
                     sep="\t", keep_default_na=False)
    fr = fr.rename(columns={"English Word": "en", "French Word": "fr"})[["en", "fr"]]
    fr["en"], fr["fr"] = fr["en"].str.lower(), fr["fr"].str.lower().str.strip()
    fr = fr[fr["fr"].str.match(WORD_ONLY)].merge(en, left_on="en", right_index=True)
    fr = fr.groupby("fr")[["V", "A"]].mean()
    return {"en": en, "fr": fr}
