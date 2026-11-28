"""Systematic failures of a submission: tag every test speech, count tags among the worst disagreements.

Usage: python -I experiments/failure_tags.py <submission.csv> <labels_test.csv> <ft_dir> [--top 0.05]

Failure = the --top share of test speeches with the largest rank gap (our percentile minus the LLM's)
in each direction, per target. For each failure group and tag: count, share of failures with the tag,
share of all speeches with the tag, and lift (= ratio). Repeated texts are counted once per distinct text.
Evaluation only.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
I = re.IGNORECASE
TAGS_TEXT = {
    "exclamation '!'": re.compile(r"!"),
    "question '?'": re.compile(r"\?"),
    "negation (not/no/never/n't | ne/pas/jamais/aucun)": re.compile(
        r"\b(not|no|never|nothing|none|cannot)\b|n't|\b(ne|n'|pas|jamais|aucun|aucune|rien)\b", I),
    "opponent defeat (battu/perdu/rejeté | defeated/lost/rejected)": re.compile(
        r"\b(battu|battue|perdu|perdue|rejeté|rejetée|défaite|échec|defeated|lost|rejected|defeat)\b", I),
    "stance against (contre/lutter/combattre | against/condemn/fight/oppose)": re.compile(
        r"\b(contre|lutter|lutte|combattre|condamn\w*|against|condemn\w*|fight\w*|oppos\w*|combat\w*)\b", I),
    "second person (vous/votre | you/your)": re.compile(r"\b(vous|votre|vos|you|your)\b", I),
    "sarcasm cue (quelle surprise/bravo/merci pour | so-called/what a surprise)": re.compile(
        r"quelle surprise|soi-disant|bel exemple|so-called|what a surprise|congratulations to the government", I),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("labels_test")
    ap.add_argument("ft_dir")
    ap.add_argument("--x-test", default="vapred/data/x_test_final.csv")
    ap.add_argument("--top", type=float, default=0.05)
    a = ap.parse_args()

    lab = pd.concat([c for c in pd.read_csv(a.labels_test, usecols=["id", "text", "valence", "arousal"], chunksize=50_000)])
    sub = pd.read_csv(a.submission)
    src = pd.concat([c for c in pd.read_csv(a.x_test, usecols=["id", "source"], chunksize=200_000)])
    T = pd.read_parquet(Path(a.ft_dir) / "speech_types.parquet")
    T = T[T.split == "test"].drop(columns="split")
    d = lab.merge(sub, on="id").merge(src, on="id").merge(T, on="id")
    d["text"] = d["text"].fillna("")
    for t, col in TARGETS.items():
        d[f"gap_{t}"] = d[col].rank(pct=True) - d[t].rank(pct=True)

    tags = pd.DataFrame(index=d.index)
    tags["English speech"] = d["source"].isin(["uk_commons", "us_congress"])
    tags["very short (1-5 words)"] = d["n_words"] <= 5
    tags["long (151+ words)"] = d["n_words"] > 150
    tags["procedural line (type flag)"] = d["type_procedural"] == 1
    tags["tribute (type flag)"] = d["type_tribute"] == 1
    tags["approval/protest interjection (type flags)"] = (d["type_approval"] == 1) | (d["type_protest"] == 1)
    for name, pat in TAGS_TEXT.items():
        tags[name] = d["text"].map(lambda s, p=pat: bool(p.search(s)))

    uniq = ~d["text"].duplicated()
    base = tags[uniq].mean()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 80)
    summary = []
    for t in TARGETS:
        g = d[f"gap_{t}"]
        for direction, mask in (("too HIGH", g >= g.quantile(1 - a.top)), ("too LOW", g <= g.quantile(a.top))):
            m = mask & uniq
            share = tags[m].mean()
            tab = pd.DataFrame({"failures with tag": tags[m].sum(), "share of failures": share,
                                "share of all speeches": base, "lift": share / base.clip(lower=1e-4)})
            tab = tab.sort_values("lift", ascending=False)
            print(f"\n=== {t} {direction}: {int(m.sum()):,} distinct failing texts "
                  f"(LLM {t} mean {d.loc[m, t].mean():.2f} vs all {d[t].mean():.2f})\n"
                  + tab.round(3).to_string())
            for tag, r in tab.iterrows():
                summary.append({"group": f"{t} {direction}", "tag": tag, **r.to_dict()})
    out = Path(a.submission).with_name(Path(a.submission).stem + "_failure_tags.csv")
    pd.DataFrame(summary).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
