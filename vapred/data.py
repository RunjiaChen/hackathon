"""Load the prepared parquet files written by scripts/prepare_data.py.

Never read the raw CSVs whole on a laptop (x_train_final.csv is 2 GB). prepare_data.py streams
them once on the cluster; afterwards everything reads parquet, optionally only some columns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .columns import TEXT


def load(path: str | Path, columns: list[str] | None = None, sample: int | None = None,
         seed: int = 0) -> pd.DataFrame:
    """Read a prepared parquet file. `sample` keeps a random subset of distinct texts (all copies
    of each kept text stay together, so the duplicate structure matches the full data)."""
    df = pd.read_parquet(path, columns=columns)
    if sample and sample < len(df):
        texts = df[TEXT].drop_duplicates()
        frac = sample / len(df)
        keep = texts.sample(frac=min(1.0, frac), random_state=seed)
        df = df[df[TEXT].isin(set(keep))]
    return df.reset_index(drop=True)


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """float64 -> float32 halves memory (870k rows x 215 features: ~1.5 GB -> ~0.75 GB)."""
    f = df.select_dtypes("float64").columns
    df[f] = df[f].astype(np.float32)
    return df
