# Project brief

Updated 2026-11-28. The one-page summary; details are in STRATEGY.md, EVALUATION.md and DESIGN.md.

## Goals
- Predict **valence** and **arousal** (each 0–1) for each of the 372,812 test speeches. Submit `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`, in the `y_test_zero.csv` format.
- **Maximise the mean normalised CCC** over the two targets.
- Show a **live demo** of your own model scoring speeches.

## Constraints
- **No training labels exist.** The LLM labels (Ministral 3 14B) may be used **for evaluation only**, never for training.
- The final model must not be an LLM, and no outside pretrained models are allowed.
- The organisers call it **"not an NLP task"**: the language processing is already done in the provided features.
- **Train and test share no texts** (measured: 0% exact overlap); the organisers split by text.
- **Practical:**
  - Never open the big CSVs whole on the Mac.
  - Cluster downloads and installs run on the CPU partition only.
  - At most 4 running cluster jobs at a time.

## Provided

**Data** (`drive-download-.../`):

| file | rows | content |
|---|---|---|
| `x_train_final.csv` | 869,896 | `id`, `clean_text`, `date`, `source` + 214 numeric features, **no labels** |
| `x_test_final.csv` | 372,812 | same columns; ids from 869896 |
| `y_test_zero.csv` | 372,812 | submission template (zeros) |
| `x_Italia.csv` | ? | Italian speeches, no id/source columns (unused so far) |
| `sample_x_test.csv` | — | small sample of the test file |
| `Features_dictionary_EN_FR.xlsx` | 342 entries | describes every feature. Only 218 columns exist: the word and character TF-IDF+SVD families are missing. NRC, GloVe and TF-IDF were computed on an **English translation** (`text_en`), which isn't provided |
| `dictionnaire_thematiques_parlement.xlsx` | 10 sheets | theme vocabularies (economy, immigration, climate, ...) in French, English and Italian |

Sources: assemblee and senat (French), uk_commons and us_congress (English).

Feature families: surface statistics (~30), French cue words `native_` (37), English cue words `en_` (38), NRC VAD aggregates `nrc_` (32), NRC in context `ctx_` (28), mean GloVe `glove_` (50).

**Resources:** the **NRC VAD lexicon**: human valence/arousal/dominance ratings per English word.

**Produced so far (by us):**
- LLM labels with rationales for all training rows (`~/hackathon/out/labels_train.csv` on the cluster). The test-set labels and `out/submission_llm.csv` are due ~14:30 on 2026-11-28.
- `eval_data/`: 100 English + 100 French training rows with LLM labels.
- The `vapred` package: `Scorer` (two CSVs → score), grouped folds, and the feature/model/predictor/ensemble classes.

## Evaluation metric
- **Lin's concordance correlation coefficient (CCC), normalised to 0–1** and presumably averaged over valence and arousal. The normalisation is probably |CCC| (the user's reading); (CCC + 1) / 2 would rank submissions identically. Tell them apart by submitting the all-zeros template once: it scores 0 under |CCC|, 0.5 under (CCC + 1) / 2. Under |CCC| a constant prediction scores 0, and an inverted prediction scores as well as a correct one. `Scorer` reports |CCC| as its headline.
- CCC = 2·cov / (var_pred + var_true + (mean_pred − mean_true)²). It is **Pearson correlation discounted for any mean shift or spread mismatch**, computed over the whole test set.
- **Consequences:**
  - Predictions must have the right **mean and spread**, not just the right order. On `eval_data/` (English), raw `nrc_V_mean` gets Pearson +0.24 against the LLM but CCC +0.09 (its sd is 0.046 vs 0.167). Matching mean and sd recovers +0.24.
  - Least-squares regression and averaging ensembles both shrink spread, so rescale afterwards.
  - CCC is computed across all sources together, so differences in average level between sources count. Getting each source's mean right is part of the score.
- **Offline evaluation** = CCC against the LLM labels. It's only a proxy: the LLM may differ from the real target (its arousal tracks speech length at +0.76). Only the leaderboard measures the real thing.

## Exploration paths

**1. Similar competitions**
- **Jigsaw Rate Severity of Toxic Comments** (Kaggle, 2021–22): no training labels, only validation pairs. Winners either brought in outside labelled data or used lexicon/rule scores with the pairs for selection. That second route is the template here. Read the top write-ups for how they used validation data without overfitting to it.
- **Valence/arousal challenges scored by CCC:** AVEC (2015–2019), Aff-Wild / ABAW, MuSe, OMG-Emotion. These are supervised (audio/video), but their post-processing tricks for CCC carry over: scaling, bias correction, smoothing.
- No Kaggle competition with CCC as its official metric was found.

**2. How CCC is optimised in supervised tasks, and what carries over**
- **CCC as a loss:** 1 − CCC, often averaged over valence and arousal, or mixed with a little MSE. It beat MSE loss on CCC in speech emotion work (Atmaja & Akagi). It only applies when fitting to labels, so for us it's relevant only if labels become allowed.
- **Post-hoc calibration** (applies to us): a linear rescale a + b·p of any score to the target's mean and sd raises CCC to equal its Pearson correlation. That's the biggest cheap win, but it needs the **target's mean and sd**, which are unknown. Options:
  - (a) use the LLM labels' mean/sd per target (and per source?). That's 2–8 numbers taken from LLM outputs, so **check with the organisers whether that counts as "training"**.
  - (b) estimate them from a few leaderboard submissions. Each submission p = a + b·x gives one equation in (ρ, mean, sd). Make the other target constant so it contributes exactly 0.5 and isolates one target. **Check the submission limit and whether probing is allowed.**
  - (c) principled defaults, e.g. a [0, 1] scale centred at 0.5.
- **Per-source calibration:** decide whether each source gets its own offset, since CCC rewards getting between-source differences right.
- **First two probes:** (A) the lexicon score, rescaled to a sensible spread; (B) `out/submission_llm.csv`. Comparing them tells you whether the target is lexicon-like or tone-like (see STRATEGY.md).

## Sources
- [Concordance correlation coefficient (Wikipedia)](https://en.wikipedia.org/wiki/Concordance_correlation_coefficient)
- [Which one is more toxic? Findings from Jigsaw Rate Severity of Toxic Comments](https://arxiv.org/abs/2206.13284)
- [Jigsaw Rate Severity, 14th place write-up](https://amontgomerie.github.io/2022/02/08/jigsaw-toxic-severity-competition.html)
- [Atmaja & Akagi: error- vs correlation-based loss for dimensional speech emotion recognition](https://arxiv.org/pdf/2003.10724)
- [Continuous multimodal emotion recognition for AVEC 2017 (CCC as official metric)](https://arxiv.org/pdf/1709.05861)
- [Aff-Wild2 (CCC for valence/arousal)](https://arxiv.org/pdf/1811.07770)
- [VEATIC dataset (CCC + MSE loss)](https://arxiv.org/pdf/2309.06745)
