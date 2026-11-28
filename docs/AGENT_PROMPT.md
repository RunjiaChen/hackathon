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

## Hard rules
1. **No training labels exist.** Nobody gives us the true valence/arousal for any training speech.
2. **I labelled every training speech and the test set with an LLM (large language model; Ministral 3 14B).** Those labels may be used **only to evaluate** a model, never to train or fit one.
   - Choosing between a few pre-decided candidates by their score is evaluation.
   - Fitting weights, or tuning many settings, to maximise agreement with the LLM labels is training, and is forbidden.
3. **The final model must not be an LLM, and no outside pretrained models are allowed.** I must be able to run it in a **live demo**, ideally scoring a sentence typed in on the spot.
4. **Allowed inputs:**
   - the organisers' provided columns (below);
   - the raw speech text;
   - the **NRC VAD lexicon**: human-rated valence, arousal and dominance scores per English word, from the National Research Council Canada.
5. **The organisers say this is "not an NLP task"** (not a natural-language-processing problem). Read it as: the language processing has been done for us in the provided features, and the job is to build a sensible score from them.
6. **Machine and cluster rules:**
   - **Never load the big CSVs whole on my Mac** (it crashes): stream them in chunks, or read headers and first rows only.
   - On the Slurm cluster, downloads and installs go **only** in `CPU`-partition jobs, never on GPU nodes or the login node.
   - Don't touch my running labelling jobs (names starting `va-` or `vt-`).

## Evaluation metric
- **Lin's concordance correlation coefficient (CCC)**, normalised to 0–1, presumably averaged over valence and arousal:

  CCC = 2·cov(y, p) / (var(y) + var(p) + (mean(y) − mean(p))²)

- I believe the normalisation is |CCC|, but (CCC + 1) / 2 would rank submissions the same; a constant prediction scores 0 under the first and 0.5 under the second.
- **CCC is Pearson correlation discounted for any mismatch in mean and spread.** Predictions must have the right average level and the right spread, not just the right order.
- Measured on a 100-row English sample: the provided `nrc_V_mean` correlates +0.24 with the LLM valence, but its CCC is only +0.09, because its standard deviation is 0.046 against the LLM's 0.167.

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

- **Columns** (218): `id`, `clean_text`, `date`, `source`, plus 214 numeric features in families:
  - surface statistics, ~30 (lengths, punctuation densities);
  - `native_*`, 37: cue words in the speech's own language;
  - `en_*`, 38: English cue words;
  - `nrc_*`, 32: NRC lexicon aggregates per axis (mean, sd, min/max, median, q10/q90, share below 0.4 / above 0.6, distance from 0.5);
  - `ctx_*`, 28: NRC in context, such as negation scope and intensifier scope;
  - `glove_mean_*`, 50: the average GloVe word vector.
- **Missing from the files:** the dictionary also describes word and character TF-IDF + SVD features (64 columns each).
- **Translation step:** per the dictionary, the NRC, GloVe and TF-IDF features were computed on an **English translation** (`text_en`) of each speech, which is **not** provided. NRC features fall back to 0.5 when no word matches.
- **No overlap:** **0% of test texts appear verbatim in the training set**; the organisers split by text.

**On the cluster** (`ssh telecom`, working directory `~/hackathon`):
- `data/` links to the same raw files.
- `.venv/` has pandas, pyarrow, scipy and vLLM; scikit-learn is not installed.
- `out/labels_train.csv`: the LLM labels for 869,895 training rows. Columns `text`, `valence_rationale`, `valence`, `arousal_rationale`, `arousal`, `id`.
- `out/labels_test.csv` and `out/submission_llm.csv`: the LLM labels for the test set, due ~14:30 on 2026-11-28. **Evaluation only.**
- Slurm limits: at most 4 running jobs per user, 36 h each. The `CPU` partition has internet access.

**Already prepared:**
- `~/Desktop/hackathon/hackathon/eval_data/train_labeled_{en,fr}.csv`: 100 English and 100 French training rows, with all provided columns plus `llm_valence`, `llm_arousal` and their rationales. Good for reading; too small to rank close candidates (a correlation on 100 rows is roughly ±0.1 noisy).
- `~/Desktop/hackathon/hackathon/vapred/evaluation.py` has a tested `ccc()` function and a `Scorer`: two CSVs in (id + the two targets), headline score out, plus breakdowns by source and length. Reuse it or reimplement it. **The rest of that package is a supervised-learning pipeline built before the evaluation-only rule; don't build on it.**

## What we know about the LLM labels (don't over-trust them)

| | valence | arousal |
|---|---|---|
| mean | 0.47 | 0.33 |
| sd | 0.18 | 0.20 |

- Valence and arousal correlate at −0.32 (Spearman).
- By source: `us_congress` is the most positive (mean valence 0.54) and `assemblee` the most negative (0.41).
- **LLM arousal tracks speech length strongly:** Spearman +0.76 with `log_n_words` on the English sample, but only +0.20 with `nrc_A_mean`. So the LLM may be a biased stand-in for the real target. **Only the leaderboard measures the real target.**

## Hypotheses worth testing (guesses, not facts)
- **The target is a formula.** Its name, `valence_chunks_weighted_mean`, suggests the organisers split each speech into chunks, scored each chunk, and took a weighted mean.
  - If each chunk was scored with the NRC lexicon and chunks were weighted by matched-word count, the result equals the plain mean over matched words, i.e. the provided `nrc_V_mean`.
  - Other weightings (by words, by characters, or equal) give different numbers you can compute yourself once you have the lexicon.
- **Lexicon facts to build in:**
  - most words, function words included, sit near 0.5, so plain means barely vary; the emotional words carry the signal;
  - the lexicon has no context, so negations ("not good") and intensifiers ("very bad") are invisible to it;
  - it scores topic rather than tone ("war", "cancer" and "tax" are negative words in neutral speeches);
  - for French it comes via translation, which is noisier;
  - arousal shows more in form (exclamations, stage directions such as "(Applaudissements)", "(Exclamations)", "[Interruption]") than in words.

## What I want from you, in order
1. **Get the NRC VAD lexicon** (download in a CPU job if on the cluster, or on the Mac). Identify the version, and verify it by recomputing `nrc_V_mean` / `nrc_A_mean` exactly for some English training rows from `clean_text`. Report the match rate and the tokenisation that reproduces it.
2. **Build a small, pre-declared set of candidate scorers** (write the list down before scoring any). For example:
   - (a) raw `nrc_*_mean`;
   - (b) emotional-word-weighted lexicon means;
   - (c) (b) plus negation and intensifier handling;
   - (d) a chunk-weighted variant;
   - (e) arousal from punctuation and stage-direction cues combined with lexicon arousal.

   Each candidate is a fixed formula, not fitted to LLM labels. It must expose `predict(df) -> (valence, arousal)` and, if text-only, `predict_text(text, source)` for the demo.
3. **Handle scale explicitly**, since CCC punishes a wrong mean or spread. Propose how to set each output's mean and spread without fitting to LLM labels, and **ask me before using the LLM labels' mean/sd** for that: I still need to confirm with the organisers whether that's allowed.
4. **Evaluate every candidate the same way:** CCC (signed), normalised score, Pearson, mean bias and sd ratio, per target and per source. Use the full LLM labels on the cluster, not only the 200-row sample.
5. **Prepare leaderboard probe files**, but don't submit anything. I submit.
   - Probe A: a lexicon candidate.
   - Probe B: `out/submission_llm.csv`.

   Their comparison says whether the real target is lexicon-like or tone-like. Also tell me what the all-zeros template would reveal about the normalisation.
6. **Write a short report** (markdown, in `~/Desktop/hackathon/hackathon/`). One section per step; state what was measured versus guessed; give the decisions with reasons.

## How to work with me
- Define technical terms and abbreviations the first time you use them.
- Be blunt about what doesn't work, and about anything that would break the evaluation-only rule.
- Ask before anything irreversible, before using LLM-label statistics for calibration, and before submitting anything.
