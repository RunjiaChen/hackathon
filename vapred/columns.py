"""Column names and feature families of the provided data.

The provided files have 218 columns. Everything except the id/text/meta columns is a numeric
feature, grouped into families by name prefix (see docs/DESIGN.md for what each family holds).
"""
from __future__ import annotations

from typing import Iterable

TARGETS = ["valence", "arousal"]

# Column names the competition expects in the submission (y_test_zero.csv).
SUBMISSION_NAMES = {
    "valence": "valence_chunks_weighted_mean",
    "arousal": "arousal_chunks_weighted_mean",
}

ID = "id"
TEXT = "clean_text"
META = ["id", "clean_text", "date", "source"]
# Columns added by scripts/prepare_data.py (never used as provided features).
DERIVED = ["lang", "n_words", "fold", *TARGETS]

FRENCH_SOURCES = {"assemblee", "senat"}

# Prefix families. "surface" = every other numeric column (lengths, punctuation, ratios).
PREFIX_FAMILIES = {
    "native": "native_",   # cue words in the speech's own language (37)
    "en": "en_",           # English cue words (38)
    "nrc": "nrc_",         # NRC VAD lexicon aggregates (32)
    "ctx": "ctx_",         # NRC in context: negation / intensifier scope etc. (28)
    "glove": "glove_",     # mean GloVe vector (50)
}
ALL_FAMILIES = ["surface", *PREFIX_FAMILIES]


def family_columns(columns: Iterable[str], families: Iterable[str] = ALL_FAMILIES) -> list[str]:
    """Return the provided feature columns that belong to the requested families, in file order."""
    families = list(families)
    unknown = set(families) - set(ALL_FAMILIES)
    if unknown:
        raise ValueError(f"unknown families {sorted(unknown)}; choose from {ALL_FAMILIES}")
    excluded = set(META) | set(DERIVED)
    out = []
    for c in columns:
        if c in excluded:
            continue
        fam = next((f for f, p in PREFIX_FAMILIES.items() if c.startswith(p)), "surface")
        if fam in families:
            out.append(c)
    return out


def language(source: str) -> str:
    return "fr" if source in FRENCH_SOURCES else "en"
