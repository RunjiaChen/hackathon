"""Which test speeches does a submission get most wrong (vs the LLM labels), and why, according to
the LLM's own rationales (its chain of thought)?

Usage: python -I experiments/diagnose.py <submission.csv> <labels_test.csv> [--top 0.05]

Errors are measured in PERCENTILES: rank of our prediction minus rank of the LLM's score, both
within the test set (−1..1). This ignores the known difference in average level and spread, so it
shows ordering mistakes, which is what CCC punishes after scale.

For each target, the worst --top share in each direction ("we're too high" / "we're too low") is
compared with all rows:
  - failure rate by source and by length;
  - words and word pairs in the LLM's rationales that are over-represented (lift) among failures;
  - example rows with text, our percentile, the LLM's score and its rationale.

Evaluation only: the LLM labels may never be used to fit anything. Remember the LLM is biased on
short reactions and procedural lines (prompt rules), and its arousal does not track the leaderboard.
"""
import argparse
import re
from collections import Counter

import numpy as np
import pandas as pd

TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
LENGTH_BINS = [0, 5, 15, 50, 150, 1e9]
LENGTH_LABELS = ["1-5", "6-15", "16-50", "51-150", "151+"]
WORD = re.compile(r"[a-z']+")
STOP = set("""a an the and or of to in on for with by is are was were be been it its this that as at from but not no
              into than then so such very more most less any some only also has have had their there which who
              while about over under between without within out up down can may might will would""".split())


def load(labels_path, sub_path, x_test_sources):
    keep = []
    for c in pd.read_csv(labels_path, chunksize=50_000,
                         usecols=["id", "text", "valence", "arousal", "valence_rationale", "arousal_rationale"]):
        c["n_words"] = c["text"].fillna("").str.split().str.len()
        c["text"] = c["text"].fillna("").str.slice(0, 500)
        keep.append(c)
    lab = pd.concat(keep, ignore_index=True)
    sub = pd.read_csv(sub_path).rename(columns={v: f"pred_{k}" for k, v in TARGETS.items()})
    d = lab.merge(sub, on="id", validate="1:1").merge(x_test_sources, on="id", validate="1:1")
    d["length"] = pd.cut(d["n_words"], LENGTH_BINS, labels=LENGTH_LABELS)
    for t in TARGETS:
        d[f"pct_{t}"] = d[f"pred_{t}"].rank(pct=True)
        d[f"err_{t}"] = d[f"pct_{t}"] - d[t].rank(pct=True)
    return d


def rate(d, mask, by):
    g = d.groupby(by, observed=True)
    return (100 * d[mask].groupby(by, observed=True).size() / g.size()).round(1)


def terms(texts):
    c = Counter()
    for t in texts:
        w = [x for x in WORD.findall(str(t).lower()) if x not in STOP and len(x) > 2]
        c.update(set(w) | {" ".join(p) for p in zip(w, w[1:])})
    return c


def lift_table(fail, rest, min_count=25, n=15):
    """Terms in the LLM's rationales, counted once per DISTINCT text (repeated texts like
    "Très bien !" share one rationale and would otherwise dominate). Lift is smoothed."""
    cf, cr = terms(fail), terms(rest)
    nf, nr = len(fail), len(rest)
    rows = [(k, v, v / nf, cr.get(k, 0) / nr) for k, v in cf.items() if v >= min_count]
    df = pd.DataFrame(rows, columns=["term", "texts", "share_fail", "share_rest"])
    df["lift"] = (df["texts"] + 1) / (nf + 1) / ((df["share_rest"] * nr + 5) / (nr + 5))
    return df.sort_values("lift", ascending=False).head(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("labels_test")
    ap.add_argument("--x-test", default="vapred/data/x_test_final.csv")
    ap.add_argument("--top", type=float, default=0.05)
    args = ap.parse_args()

    src = pd.concat([c for c in pd.read_csv(args.x_test, usecols=["id", "source"], chunksize=200_000)])
    d = load(args.labels_test, args.submission, src)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 160)
    print(f"{len(d):,} test rows; failures = worst {args.top:.0%} in each direction\n")

    for t in TARGETS:
        e = d[f"err_{t}"]
        hi, lo = e >= e.quantile(1 - args.top), e <= e.quantile(args.top)
        print("=" * 100 + f"\n{t.upper()}\n" + "=" * 100)
        for by in ("source", "length"):
            tab = pd.DataFrame({"too high %": rate(d, hi, by), "too low %": rate(d, lo, by),
                                "rows": d.groupby(by, observed=True).size()})
            print(f"failure rate by {by} ({args.top:.0%} each = average):\n" + tab.to_string() + "\n")
        for name, mask in [("WE'RE TOO HIGH (model more positive/heated than the LLM)", hi),
                           ("WE'RE TOO LOW (model more negative/calm than the LLM)", lo)]:
            f = d[mask]
            print(f"\n--- {name}: {mask.sum():,} rows; LLM {t} mean {f[t].mean():.2f} vs all {d[t].mean():.2f}")
            fu = f.drop_duplicates("text")
            ru = d.loc[~mask].drop_duplicates("text")
            print(f"distinct texts: {len(fu):,} (of {len(f):,} rows)")
            print("rationale terms over-represented among these texts (one count per distinct text):\n"
                  + lift_table(fu[f"{t}_rationale"], ru[f"{t}_rationale"]).round(3).to_string(index=False))
            ex = fu.reindex(fu[f"err_{t}"].abs().sort_values(ascending=False).index)
            ex = pd.concat([ex.head(6), ex.iloc[50:56], ex.iloc[500:504]])   # worst, and further down
            print("\nexamples (our percentile | LLM score | LLM rationale | text):")
            for _, r in ex.iterrows():
                print(f"  [{r.source}, {r.n_words}w] ours p{100 * r[f'pct_{t}']:.0f} | "
                      f"LLM {r[t]:.2f} | {r[f'{t}_rationale']}\n      {r.text[:220]!r}")
        print()


if __name__ == "__main__":
    main()
