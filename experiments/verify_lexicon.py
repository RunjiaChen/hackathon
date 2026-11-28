"""Which NRC VAD version (and word splitting) reproduces the organisers' nrc_V_mean / nrc_A_mean?
Usage: python -I experiments/verify_lexicon.py <x_train.csv> <nrc_vad_dir>"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

xtrain, nrc = Path(sys.argv[1]), Path(sys.argv[2])
v1 = pd.read_csv(nrc / "v1/NRC-VAD-Lexicon/NRC-VAD-Lexicon.txt", sep="\t", header=None,
                 names=["w", "V", "A", "D"], keep_default_na=False)
v2 = pd.read_csv(nrc / "v2.1/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt", sep="\t",
                 keep_default_na=False).rename(columns={"term": "w", "valence": "V", "arousal": "A", "dominance": "D"})
v2[["V", "A", "D"]] = (v2[["V", "A", "D"]] + 1) / 2          # -1..1 -> 0..1 for comparison
lex = {"v1": v1.set_index("w")[["V", "A"]].to_dict("index"), "v2.1": v2.set_index("w")[["V", "A"]].to_dict("index")}

rows = []
for c in pd.read_csv(xtrain, usecols=["source", "clean_text", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"], chunksize=100_000):
    rows.append(c[c.source.isin(["uk_commons", "us_congress"])].head(1500))
    if sum(len(r) for r in rows) >= 3000:
        break
d = pd.concat(rows).head(3000)
print(f"{len(d)} English rows")

splitters = {"letters": r"[a-z]+", "letters+apostrophe": r"[a-z]+(?:'[a-z]+)?", "word chars": r"\w+"}
for lname, L in lex.items():
    for sname, pat in splitters.items():
        V, A, H = [], [], []
        for t in d.clean_text.fillna("").str.lower():
            hits = [L[w] for w in re.findall(pat, t) if w in L]
            V.append(np.mean([h["V"] for h in hits]) if hits else 0.5)
            A.append(np.mean([h["A"] for h in hits]) if hits else 0.5)
            H.append(np.log1p(len(hits)))
        V, A, H = map(np.array, (V, A, H))
        exact = np.mean(np.isclose(V, d.nrc_V_mean, atol=5e-4) & np.isclose(A, d.nrc_A_mean, atol=5e-4))
        print(f"{lname:5s} {sname:20s} exact match {exact:6.1%} | corr V {np.corrcoef(V, d.nrc_V_mean)[0,1]:.4f} "
              f"A {np.corrcoef(A, d.nrc_A_mean)[0,1]:.4f} | hit-count match {np.mean(np.isclose(H, d.nrc_hit_count_log, atol=1e-3)):.1%}")
