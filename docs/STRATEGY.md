# Strategy when no labels may be used for training

Written 2026-11-28, after the rule was clarified: **the LLM labels are for evaluation only.**

## What kind of task this is

Without any target to fit, this is **not supervised learning**. It's closest to:
- **Unsupervised, knowledge-based scoring:** build a scoring function from domain knowledge, mostly the NRC VAD lexicon, and check it against references you're not allowed to fit.
- **Formula recovery:** the target is named `valence_chunks_weighted_mean`, which suggests the organisers produced it with a fixed pipeline: split each speech into chunks, score each chunk, take a weighted mean. If they scored chunks with the NRC lexicon, the target is a deterministic function of words you already have, and the task is to find that function.

"Not an NLP task" fits both readings. The organisers already did the language processing: translation to English, lexicon lookup, GloVe and cue-word counts. What's left is building a score from those columns (tabular), not understanding text.

## Has this been done on Kaggle?

The closest precedent is **Jigsaw Rate Severity of Toxic Comments** (2021–22):
- There was no training set. Participants got ~30k validation pairs ("which of these two comments is more toxic?"), and predictions were scored against human rankings.
- Approaches were either (a) models trained on *other* labelled datasets and transferred, or (b) lexicon and rule-based scores, with the validation pairs used only to choose between candidates.
- Route (a) isn't open to you here: no outside pretrained models, and no other VAD-labelled corpus provided. **Route (b) is the template.**

Academic analogue: lexicon-based document VAD. Average the NRC scores of matched words, sometimes per paragraph and then aggregated. That is exactly what `nrc_V_mean` is.

## So how do you "train"?

You don't fit parameters to a target. You *design* a scorer and *evaluate* it. Three sources of signal are allowed:

1. **The NRC lexicon itself is the supervision.** It's word-level human ratings. A model can be fitted on those word labels and still respect the rule, because they aren't LLM outputs:
   - Lexicon expansion: give words missing from NRC a score from the words they co-occur with (PMI with known words, a classic unsupervised method).
   - Text-level scoring rules: negation flips, intensifier scaling, emphasis on emotional words, punctuation/stage directions for arousal.
2. **The leaderboard.** Every submission is scored against the real targets. Use the few you have for decisive probes, not fine-tuning.
3. **The LLM labels, for evaluation.**
   - Compare a *small, pre-decided* set of candidate scorers. Picking 1 of 5 hand-built formulas is evaluation. Tuning 50 weights to maximise agreement with the LLM is training on the LLM by another name; don't.
   - Bigger caveat: **the LLM may be a poor proxy for the real target.** On the 200-row sample in `eval_data/` (Spearman, English): LLM arousal tracks speech length at **+0.76** but NRC arousal at only **+0.20**. If the real target is lexicon-based, matching the LLM would push you *away* from it.

## The first two submissions decide which world we're in

| submission | file | tells you |
|---|---|---|
| A: raw lexicon | `nrc_V_mean`, `nrc_A_mean` copied straight into the submission columns | how close the target is to a plain NRC average |
| B: LLM | `out/submission_llm.csv` (ready ~14:30) | how close the target is to human-like judgement of tone |

- **A ≫ B:** the target is lexicon-driven. Work on recovering the chunk-weighted lexicon formula. The LLM labels are then mostly useless, even for evaluation.
- **B ≫ A:** the target reflects tone. Build richer rule-based scorers, and the LLM labels become a reasonable evaluation proxy.
- **Close:** blend, and keep probing.

One detail to test early: if each chunk's score is a mean over its matched words, and chunks are weighted by their number of matched words, then the weighted mean of chunk means is **exactly** the mean over all matched words, i.e. `nrc_V_mean`. Other weightings (by chunk length in words or characters, or equal weights) give slightly different numbers, which you can compute yourself from `clean_text` once you have the lexicon.

## What carries over from the existing code

- `Scorer` and `scripts/score.py` are unchanged: score any candidate against `eval_data/*.csv`, the full LLM labels, or a leaderboard-shaped file.
- `FeatureSet` is the right home for lexicon scorers. A rule-based scorer is just a `Model` whose `fit` ignores Y.
- The supervised `p0_*`/`p1_*` entries become *reference ceilings*: "with this feature set, a fitted model could at best reach X". They're never submitted.

## Sources

- [Which one is more toxic? Findings from Jigsaw Rate Severity of Toxic Comments](https://arxiv.org/abs/2206.13284)
- [Jigsaw Rate Severity, 14th place write-up](https://amontgomerie.github.io/2022/02/08/jigsaw-toxic-severity-competition.html)
- [A Framework for the Computational Linguistic Analysis of Dehumanization (paragraph-level NRC VAD averaging)](https://arxiv.org/pdf/2003.03014)
