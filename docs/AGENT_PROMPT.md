# Prompt for a fresh agent

Copy everything below the line into a new agent session.

---

You're helping me with a hackathon. Read this whole brief before doing anything. Everything here was verified on 2026-11-28 unless marked as a guess.

## The task
Predict two numbers for each of the 372,812 parliamentary speeches in the test set:
- **valence**: how negative (0) or positive (1) the speech's tone is;
- **arousal**: how calm (0) or heated (1) it is.

The submission is a CSV in the format of `y_test_zero.csv`: columns `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`, with ids from 869896 upward.

Speeches come from four sources:
- French: `assemblee`, `senat`;
- English: `uk_commons`, `us_congress`.

The training set has exactly 217,474 rows per source.

## Hard rules
1. **No training labels exist.** Nobody gives us the true valence/arousal for any speech.
2. **I labelled every training speech and the test set with an LLM (large language model; Ministral 3 14B).** Those labels may be used **only to evaluate** a model, never to train, fit or tune one.
   - Choosing between a few pre-declared candidates by their score is evaluation.
   - Fitting weights, or tuning many settings, to maximise agreement with the LLM labels is training, and is forbidden.
3. **The final model must not be an LLM, and no outside pretrained models are allowed.** I must be able to run it in a **live demo**.
4. **Allowed inputs:**
   - the organisers' provided columns (below);
   - the raw speech text;
   - the **NRC VAD lexicon**: human-rated valence, arousal and dominance scores per English word, from the National Research Council Canada.
5. **The organisers say this is "not an NLP task"** (not a natural-language-processing problem), and confirmed that the provided features are most if not all of what we need. The language processing has been done for us; the job is to build good scores from those columns.
6. **Everything runs locally on my Mac** (16 GB RAM, 12 cores, only ~29 GB free disk).
   - **Never load the big CSVs whole** (it crashes the Mac): stream them with `pd.read_csv(..., chunksize=...)`, read only the columns you need (`usecols`), or read headers and first rows.
   - Convert once, in chunks, to parquet with float32 columns, and read column subsets from then on.
   - Watch the disk: don't write several full-size copies of the data.

## Evaluation metric
- **Lin's concordance correlation coefficient (CCC)**, normalised to 0–1, presumably averaged over valence and arousal:

  CCC = 2·cov(y, p) / (var(y) + var(p) + (mean(y) − mean(p))²)

- I believe the normalisation is |CCC|. (CCC + 1) / 2 would rank sensible submissions the same way; under |CCC| a constant prediction scores 0. Under |CCC| an inverted prediction would also score well, so **always report the signed CCC**.
- **CCC is Pearson correlation discounted for any mismatch in mean and spread.** Predictions must have the right average level and the right spread, not just the right order.
- Measured on a 100-row English sample: the provided `nrc_V_mean` correlates +0.24 with the LLM valence, but its CCC is only +0.09, because its standard deviation is 0.046 against the LLM's 0.167. Rescaling it to the LLM's mean and spread recovers +0.24.
- **Open question for the organisers:** may we set each output's mean and spread from the LLM labels' statistics? **Ask me before doing that.**

## What's provided
**On my Mac, `~/Desktop/hackathon/drive-download-20261127T202534Z-1-001/`:**

| file | rows | content |
|---|---|---|
| `x_train_final.csv` | 869,896 | 2 GB |
| `x_test_final.csv` | 372,812 | |
| `y_test_zero.csv` | 372,812 | the submission template |
| `x_Italia.csv` | — | Italian speeches, no id/source columns, unused |
| `sample_x_test.csv` | — | small sample of the test file |
| `Features_dictionary_EN_FR.xlsx` | 342 entries | definition and formula for every feature |
| `dictionnaire_thematiques_parlement.xlsx` | 10 sheets | topic vocabularies in French, English and Italian |

**Columns** (218): `id`, `clean_text`, `date`, `source`, plus 214 numeric features. Every feature is filled for every row; none are blank.

| family | prefix | count | computed on |
|---|---|---|---|
| A surface (lengths, punctuation densities) | none | ~30 | original-language text |
| F cue words in the speech's own language | `native_` | 37 | original-language text (bilingual curated lists) |
| G English cue words | `en_` | 38 | English translation |
| B NRC lexicon aggregates per axis (mean, sd, min/max, median, q10/q90, share below 0.4 / above 0.6, distance from 0.5) | `nrc_` | 32 | English translation + NRC |
| H NRC in context (negation scope, intensifier scope, emotion before "!", runs) | `ctx_` | 28 | English translation + NRC |
| D mean of pretrained 50-dimensional GloVe word vectors | `glove_mean_` | 50 | English translation + GloVe |

**The translation step:**
- **French speeches stay in French in `clean_text`.** The organisers translated them to English internally (`text_en`) to compute families B, D, G and H, but **didn't give us the translation**.
- Evidence: all 100 French sample rows have non-zero `en_*` cues, and French NRC word coverage is ~70%, like English.
- So for French rows, the `nrc_*`, `ctx_*`, `glove_mean_*` and `en_*` columns reflect a machine translation, which is noisier. You **cannot recompute** them from `clean_text`.
- Translating French yourself would need a pretrained model, which isn't allowed.

**Missing on purpose (probably):** the word and character TF-IDF + SVD families (64 columns each), described in the dictionary but absent from the files. That doesn't matter much: abstract SVD components are only usable by a model fitted to labels, which we can't do.

**The English transcripts almost never contain "!".** Measured over all training rows:

| contains | assemblee | senat | uk_commons | us_congress |
|---|---|---|---|---|
| "!" | 23.4% | 23.7% | 0.34% | 0.17% |
| "…" / "..." | 5.7% | 8.7% | 0.46% | 0.01% |
| "?" | 19.7% | 20.4% | 38.6% | 11.9% |
| "applaus…" | 1.03% | 0.05% | 0.18% | 0.82% |

- This is a transcription convention: UK Hansard and the US Congressional Record don't print exclamation marks.
- **Exclamation-based features are effectively French-only:** `exclamation_density`, `native_exclamation_*`, `en_exclamation_*` and `ctx_before_exclamation_arousal_mean`.
- An arousal score built on them rates every English speech as calm. **English arousal needs other cues:** questions, stage directions, confrontation and emphasis words, lexicon arousal.
- `native_positive_frame_density` was zero for all 100 French sample rows, so the French cue lists may be weaker. Check per language before trusting any cue family.

**Other facts:**
- **No overlap:** 0% of test texts appear verbatim in the training set; the organisers split by text.
- NRC features fall back to 0.5 when no word matches.

**Full LLM labels** (evaluation only), in `~/Desktop/hackathon/llm_labels/` once I've copied them over. If that folder doesn't exist yet, use `eval_data/` and tell me.
- `labels_train.csv` (~545 MB): one row per training id, 869,895 rows. Columns `text`, `valence_rationale`, `valence`, `arousal_rationale`, `arousal`, `id`. Stream it with `usecols=["id", "valence", "arousal"]`; never load the text columns whole.
- `labels_test.csv`: the same for the test set.
- `submission_llm.csv`: the LLM's test labels in submission format (leaderboard probe B).

**Already prepared:**
- `~/Desktop/hackathon/hackathon/eval_data/train_labeled_{en,fr}.csv`: 100 English and 100 French training rows, with all provided columns plus `llm_valence`, `llm_arousal` and their rationales. Good for reading; too small to rank close candidates (a correlation on 100 rows is roughly ±0.1 noisy).
- `~/Desktop/hackathon/hackathon/vapred/evaluation.py` has a tested `ccc()` function and a `Scorer`: two CSVs in (id + the two targets), score out, plus breakdowns by source and length. Reuse it or reimplement it. **The rest of that package is a supervised-learning pipeline built before the evaluation-only rule; don't build on it.**

## What we know about the LLM labels (don't over-trust them)

| | valence | arousal |
|---|---|---|
| mean | 0.47 | 0.33 |
| sd | 0.18 | 0.20 |

- Valence and arousal correlate at −0.32 (Spearman).
- By source: `us_congress` is the most positive (mean valence 0.54) and `assemblee` the most negative (0.41).
- **Correlations on the 200-row sample (Spearman):**
  - English LLM arousal: +0.76 with `log_n_words` (length), +0.20 with `nrc_A_mean`.
  - French LLM arousal: +0.62 with `exclamation_present`.
  - So the LLM leans on length where there is no "!", and it may be a biased stand-in for the real target. **Only the leaderboard measures the real target.**

## The plan: phases and levels

### Phase 0: provided features only
Split into two halves. Both may learn from the features and the NRC lexicon, never from LLM labels.

**Phase 0A: no learning (fixed formulas).** Weights come from the meaning of each feature.

| level | model |
|---|---|
| 0A-L0 | one feature, rescaled: `nrc_V_mean` for valence, `nrc_A_mean` for arousal |
| 0A-L1 | expert composite: pick the features that mean valence (or arousal), give each a sign from its meaning, standardise, average. One version per language, so the French-only "!" features aren't applied to English |
| 0A-L2 | the same with hand-set weights, e.g. emotional-word shares count more than plain means |

Standardising uses each feature's own mean and spread, which needs no labels.

**Phase 0B: learning without labels.** Weights are learned from the structure of the features.

| level | model | what it learns |
|---|---|---|
| 0B-L1 | **factor model**: PCA (principal component analysis) or factor analysis on a *curated* set of 10–20 indicators per target, fitted per language, with the sign fixed so the factor points toward the lexicon's positive direction | weights from how the indicators agree. PCA on all 214 features would just find speech length |
| 0B-L2 | **lexicon as teacher (two-view)**: treat a lexicon composite as a noisy stand-in label; train Ridge, then LightGBM, to predict it from *non-lexicon* features (GloVe, cue words, surface); average the two views | the part of lexicon valence that other evidence supports, which averages out lexicon-only noise. GloVe → lexicon valence also gives a "valence direction" covering French rows. It inherits lexicon biases |
| 0B-L3 | **weak supervision**: combine the separate heuristic scorers (lexicon, cue words, punctuation/stage directions, questions), weighting each by how much it agrees with the others | trust weights per view; essentially a factor model over the views |

**Selection without fitting to the LLM:**
- Unsupervised checks: do independent views agree; is a factor stable when refitted on another half of the data; are the signs sensible.
- External check: CCC against the LLM labels, for the pre-declared candidates only.

### Phase 1: our own features (after Phase 0)
Only where the provided columns fall short. Candidates:
- per-chunk lexicon scores, to test the "chunks weighted mean" hypothesis (English only: French needs the hidden translation);
- inverse-document-frequency weighting of lexicon words;
- extra stage-direction and confrontation patterns.

Raw text processing on French is fine for punctuation, stage directions and French word lists. Lexicon scores for French would need a French word list: NRC distributes machine translations of its lexicons; check whether French is included and whether the organisers accept it.

## Hypotheses worth testing (guesses, not facts)
- **The target is a formula.** Its name, `valence_chunks_weighted_mean`, suggests the organisers split each speech into chunks, scored each chunk, and took a weighted mean.
  - If each chunk was scored with the NRC lexicon and chunks were weighted by matched-word count, the result equals the plain mean over matched words, i.e. the provided `nrc_V_mean`.
  - Other weightings (by words, characters, or equal) give different numbers.
- **Lexicon facts to build in:**
  - most words, function words included, sit near 0.5, so plain means barely vary; the emotional words carry the signal;
  - the lexicon has no context, so negations ("not good") and intensifiers ("very bad") are invisible to it;
  - it scores topic rather than tone ("war", "cancer" and "tax" are negative words in neutral speeches);
  - arousal shows more in form (exclamations in French, stage directions such as "(Applaudissements)", "(Exclamations)", "[Interruption]", "(Laughter)") than in words.

## What I want from you, in order
1. **Load the data** into parquet (streamed, float32) and confirm the facts above that you rely on: per-language feature behaviour, the "!" gap.
2. **Get the NRC VAD lexicon** (download to the Mac). Identify the version and verify it by recomputing `nrc_V_mean` / `nrc_A_mean` for some English training rows from `clean_text`. Report the match rate and the word splitting that reproduces it.
3. **Write down the Phase 0 candidate list** (0A and 0B, both targets, per language) *before* scoring any. Each candidate exposes `predict(df) -> (valence, arousal)`.
4. **Handle scale explicitly**, since CCC punishes a wrong mean or spread. Propose how to set each output's mean and spread without the LLM labels, and ask me before using their statistics.
5. **Evaluate every candidate the same way:** signed CCC, normalised score, Pearson, mean bias and sd ratio, per target and per source, against the full LLM labels (fall back to `eval_data/` only if they're missing). Also report the unsupervised checks for 0B.
6. **Prepare leaderboard probe files**, but don't submit anything. I submit.
   - Probe A: the best Phase 0 candidate.
   - Probe B: `~/Desktop/hackathon/llm_labels/submission_llm.csv`.

   Their comparison says whether the real target is lexicon-like or tone-like. Also say what submitting the all-zeros template would reveal about the normalisation.
7. **Write a short report** (markdown, in `~/Desktop/hackathon/hackathon/`). One section per step; separate what was measured from what was guessed; state each decision and why. Recommend what Phase 1 should add.

## How to work with me
- Define technical terms and abbreviations the first time you use them.
- Be blunt about what doesn't work, and about anything that would break the evaluation-only rule.
- Ask before anything irreversible, before using LLM-label statistics for calibration, and before submitting anything.
