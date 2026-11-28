# Design

## Requirements (as agreed so far)

- **Task:** predict `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` (both 0–1) for 372,812 test speeches. Output in the `y_test_zero.csv` format: `id` plus those two columns.
- **Data:** French (assemblee, senat) and English (uk_commons, us_congress) parliamentary speeches.
- **No real labels, and the LLM labels may NOT be used for training** (clarified 2026-11-28; this replaces the earlier understanding). Ministral 3 14B rated every training speech (869,895 rows, see `../LABELING_NOTES.md`), but those labels are **for evaluation only**. See `docs/STRATEGY.md` for what "training" means under this rule.
- **Rules:**
  - The final model must not be an LLM, and must run in a **live demo**.
  - No outside pretrained models.
  - Allowed inputs: the organisers' features, `clean_text`, and the NRC VAD lexicon.
- **The organisers say this is "not an NLP task".**
- **Consequence for the code below:** `Predictor.fit(df, Y)` still exists, but for the final model Y must not be LLM labels. The `p0_*`/`p1_*` registry entries that fit on LLM labels are useful only as a *reference*: an upper bound on how far a feature set can go. They are not submissions.
- **Phases:**
  - Phase 0: provided features only.
  - Phase 1: own features.
  - Each phase uses models of increasing complexity; models are reused across phases and combined into ensembles.
- **Engineering:**
  - Object-oriented and reusable, with one evaluation pipeline.
  - Never open the big CSVs whole on the Mac: heavy work runs on the cluster.
  - Downloads and installs on CPU nodes only.

## The building blocks

```
FeatureSet  fit(df) / transform(df) -> matrix          vapred/features.py
  ProvidedFeatures(families)   organisers' columns, by family; median-fill + standardise
  OneHot(column)               source or lang
  TfidfText(analyzer, ngrams)  Phase 1: TF-IDF on clean_text
  FeatureUnion([...])          side by side; Phase 1 = Phase 0 parts + new parts

Model       fit(X, Y) / predict(X) -> (n, 2)            vapred/models.py
  MeanModel, RidgeModel, MLPModel, LGBMModel via LGBM() = PerTarget(LGBMModel)

Predictor   = FeatureSet + Model                        vapred/predictor.py
  fit(df) / predict(df) -> DataFrame(id, valence, arousal), clipped to [0, 1]
  save(path) / load(path) / predict_texts([...])  (live demo)
  GroupedPredictor(..., by="lang")   one copy per language

Ensembles are Predictors too                            vapred/ensemble.py
  MeanEnsemble(members, weights)
  StackingEnsemble(members).fit_combiner(oof_frames, truth)
  cv_combiner(oof_frames, truth)   honest score of a stack from cached OOF files

Evaluation                                              vapred/evaluation.py (docs/EVALUATION.md)
  Scorer().score(pred, truth) -> ScoreReport;  make_folds;  cross_validate

Experiments: vapred/registry.py maps a name to a function returning a fresh Predictor.
```

**Why these choices:**
- **Every model predicts both targets** as an n×2 array, so predictors and ensembles never special-case a model. LightGBM is single-output, so `PerTarget` wraps it.
- **Every predictor returns the same DataFrame**, so any output goes straight into `Scorer`, a stack, or a submission.
- **Experiments are named Python functions, not config files:** no YAML parser to maintain, and a new experiment is one line in `registry.py`.
- **`needs_provided`** marks feature sets that read the organisers' precomputed columns. Those don't exist for a sentence typed in during the demo, so `predict_texts` refuses such predictors with a clear message. **Only text-only (Phase 1) predictors can be demoed on new speeches.** Phase 0 models can only be demoed on existing rows.
- **Ensembles never refit base models to be scored.** `run_cv.py` writes each model's out-of-fold predictions once, and `stack.py` combines those files.

## Feature families in the provided data

| family | prefix | count | content |
|---|---|---|---|
| surface | (none) | ~30 | lengths, sentence stats, punctuation densities, type-token ratio, question/exclamation present |
| native | `native_` | 37 | cue words in the speech's own language: pronouns, negation, obligation, certainty, applause/laughter/interruption cues, `!`/`?` position |
| en | `en_` | 38 | English cue words: hedging, confrontation, thanks, intensifiers, politeness |
| nrc | `nrc_` | 32 | NRC VAD lexicon aggregates for V, A and D: mean, sd, min/max, median, q10/q90, share below 0.4 / above 0.6, distance from neutral |
| ctx | `ctx_` | 28 | NRC in context: negation scope, intensifier scope, emotion before `!`, emotional runs, first vs last third |
| glove | `glove_` | 50 | mean GloVe vector |

The data dictionary also describes TF-IDF/SVD families, **but they are not in the files**. TF-IDF from `clean_text` is therefore Phase 1.

## Model ladder

| level | Phase 0 (registry name) | Phase 1 |
|---|---|---|
| L0 floor | `p0_mean`, `p0_source_mean` | — |
| L1 linear | `p0_ridge` (+ ablations `p0_ridge_nrc_ctx`, `p0_ridge_no_glove`) | `p1_tfidf_word_ridge`, `p1_tfidf_char_ridge` |
| L2 | `p0_ridge_lang` (one model per language) | `p1_tfidf_plus_provided_ridge`; next: own NRC features (below) |
| L3 trees | `p0_lgbm` | to add: LightGBM on provided + compressed TF-IDF + own features |
| L4 neural | `p0_mlp` | to add: network trained from scratch on text (bag-of-embeddings or small CNN) |
| ensemble | `scripts/stack.py` over the best of both phases | |

## NRC VAD facts to build into Phase 1 features

1. **Means sit near the middle.** Most words, including function words, score 0.5–0.6, so `nrc_V_mean` barely varies (median 0.54–0.58 in every source). Use emotional words only: weight by distance from 0.5, or average only words below 0.4 or above 0.6.
2. **No context.** "not good" scores as "good". Flip valence around 0.5 within a few words after a negation (ne…pas, not, never), and amplify after intensifiers (très, very, extrêmement).
3. **The lexicon scores topic; the LLM was told to score tone.** "war", "cancer", "crime" and "tax" are negative words in neutral speeches, and set phrases ("honourable friend") look positive. Idea: an *adapted lexicon*, a per-word correction to NRC learned from the LLM labels, penalised to stay near the original score unless the data disagrees.
4. **French uses a translated lexicon** (~68% coverage, noisier). Let models treat languages separately (`GroupedPredictor`, or language × NRC interactions).
5. **Arousal is carried by form more than words.** In the pilot, LLM arousal tracked length (ρ 0.54) and exclamation density (0.37) far more than NRC arousal (0.20). Stage directions — "(Applaudissements)", "(Exclamations)", "[Interruption]", "(Laughter)" — deserve their own counts.
6. **Valence and arousal are linked.** In the LLM labels they correlate at −0.32, and arousal rises toward both valence extremes. Give arousal models the distance |V − 0.5|, or the predicted valence. Dominance separates anger (high) from fear (low).
7. **The target is a "chunks weighted mean"** while the LLM rated whole speeches; see EVALUATION.md.

## Known gaps

- No hyperparameter search yet: the alphas and tree settings are sensible defaults, not tuned.
- `MLPModel` uses scikit-learn, which is slow on 870k rows. Move to PyTorch on a GPU if L4 matters.
- `LGBMModel` has no early stopping (that needs a validation split inside each fold). 1,500 trees at learning rate 0.05 is a safe default.
- The cluster's `.venv` lacks scikit-learn and LightGBM. Install them from a CPU-partition job (see README).
