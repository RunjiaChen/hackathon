"""Route 1, step 1: train fastText word vectors per language on TRAINING text only (no labels).

Usage: python -I experiments/ft_train.py <x_train.csv> <out_dir>
Writes <out_dir>/corpus_{en,fr}.txt (one tokenised speech per line) and ft_{en,fr}.model.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd
from gensim.models import FastText

LANG = {"uk_commons": "en", "us_congress": "en", "assemblee": "fr", "senat": "fr"}
TOKEN = re.compile(r"[^\W\d_]+")          # runs of letters (any alphabet); splits "l'homme" -> l, homme


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def write_corpora(xtrain: Path, out: Path) -> None:
    files = {l: open(out / f"corpus_{l}.txt", "w", encoding="utf-8") for l in ("en", "fr")}
    n = {"en": 0, "fr": 0}
    for c in pd.read_csv(xtrain, usecols=["source", "clean_text"], chunksize=100_000):
        for src, text in zip(c["source"], c["clean_text"].fillna("")):
            toks = tokenize(text)
            if toks:
                l = LANG[src]
                files[l].write(" ".join(toks) + "\n")
                n[l] += len(toks)
    for f in files.values():
        f.close()
    print(f"corpus tokens: en {n['en']:,}  fr {n['fr']:,}", flush=True)


def main():
    xtrain, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "corpus_fr.txt").exists():
        t0 = time.time()
        write_corpora(xtrain, out)
        print(f"corpora written in {time.time() - t0:.0f}s", flush=True)
    for l in ("en", "fr"):
        path = out / f"ft_{l}.model"
        if path.exists():
            continue
        t0 = time.time()
        m = FastText(corpus_file=str(out / f"corpus_{l}.txt"), vector_size=100, window=5,
                     min_count=5, epochs=5, sg=1, min_n=3, max_n=6, workers=10, seed=0)
        m.save(str(path))
        print(f"ft_{l}: vocab {len(m.wv.key_to_index):,} words, trained in {time.time() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
