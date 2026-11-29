# vapred: valence and arousal of parliamentary speeches (no training labels)

Predict per-speech **valence** (negative 0 … positive 1) and **arousal** (calm 0 … heated 1) for 372,812 test speeches from four parliaments:
- French: `assemblee`, `senat`;
- English: `uk_commons`, `us_congress`.

**Metric:** Lin's concordance correlation coefficient (CCC), reported per target on the leaderboard.

**Rules (final, as stated by the user):**
- **No training labels exist.** Ministral 3 14B labels for train and test exist, but may be used **only for evaluation**: never to fit weights, and never to set the output mean or spread.
- **No LLM** and **no outside pretrained models** in the final model. It must run in a **live demo**.
- **Allowed inputs:** the organisers' provided columns, raw text, the NRC VAD lexicon.
- **Everything runs locally** (16 GB Mac, ~25 GB free disk). Never load the 2 GB CSVs whole: stream with `chunksize` / `usecols`.

**Data is not in git:**
- `vapred/data/` holds the raw CSVs;
- `vapred/eval_data/` holds the LLM test labels (`labels_test.csv`, `submission_llm.csv`);
- `runs/` holds models, cached features and submissions;
- the NRC lexicons are in `~/Desktop/hackathon/nrc_vad/`.

`.gitignore` blocks `*.csv`, `eval_data/`, `data/` and `runs/`. Never commit them.

## Current best model (leaderboard valence 0.44, arousal 0.44)

File: `runs/fasttext/submissions/submission_w2v_short_s3.csv` (named "S3"). A fixed formula (`vapred.model.FormulaModel` subclasses), each target = rank-to-normal scaling (centre 0.5, spread 0.15) of an equal-weight (±1) average of standardised inputs:

| part | valence inputs | arousal inputs |
|---|---|---|
| organisers' features (`DEFAULT_WEIGHTS` signs) | NRC valence mean / shares > 0.6 and < 0.4, **negation-corrected** (`NegationFormulaModel`, flip), extreme ±, en positive/negative frame, thanks (+), confrontation (−) | NRC arousal mean / share > 0.6, high-arousal share, emotional magnitude, distance from neutral, confrontation, emphasis, intensifiers, questions, exclamations, interruptions |
| **word2vec word scores** (`w2v_V`, `w2v_A`) | mean predicted valence of the speech's words | mean predicted arousal |
| **speech types** (regex, `experiments/speech_type_eval.py`) | tribute +, approval interjection +, protest interjection − | protest +, procedural line − |
| **short texts** (`experiments/short_text_eval.py`) | lexicon-based inputs shrunk toward their mean by n/(n+5), n = NRC-matched words | same shrinkage, plus a short-exclamation flag (≤ 6 words with "!") + |
| rule | procedural lines get valence 0.5 | |

**word2vec scores:**
- **Vectors:** gensim skip-gram (100 dims, window 5, min_count 5, 5 epochs), trained per language on **training text only**.
- **Mapping to scores:** Ridge regression from vector to NRC VAD **v2.1** scores, rescaled to 0–1. v2.1 is the lexicon version the organisers used: it recomputes their `nrc_V_mean` with r = 0.95.
- **French words:** v1's French translations, joined via their English word to the v2.1 scores.
- **Speech score:** the mean over in-vocabulary tokens.

### Reproduce (from the repo root; LLM files are only read for the evaluation printouts)
```bash
python -I experiments/ft_train.py vapred/data/x_train_final.csv runs/fasttext            # corpora + fastText (~6 min)
python -I experiments/ft_score.py vapred/data ~/Desktop/hackathon/nrc_vad runs/fasttext vapred/eval_data/submission_llm.csv   # features.parquet
python -I experiments/speech_type_eval.py vapred/data runs/fasttext vapred/eval_data/submission_llm.csv                      # speech_types.parquet
python -I experiments/w2v_eval.py vapred/data ~/Desktop/hackathon/nrc_vad runs/fasttext runs/w2v vapred/eval_data/submission_llm.csv   # word2vec + w2v_features.parquet
python -I experiments/short_text_eval.py runs/fasttext runs/w2v vapred/eval_data/labels_test.csv runs/disagreements_w2v_best.csv     # S3 + disagreement CSV
```

**Live demo:** S3 needs the organisers' precomputed columns, so it can only score existing rows. A text-only variant (word scores + speech types, no organisers' columns) matched the full model offline (`experiments/ablation.py`, built with fastText) and is the one to adapt for typed-in sentences.

## Model classes (package `vapred`)

All models share the `Model` interface: `train(X) -> self` (never sees labels) and `predict(X) -> (n, 2)` (valence, arousal in [0, 1]). `X` is a DataFrame of provided columns plus `clean_text` and `source`. Each model's `featurize(X)` adds the text features it needs.

| type | class | what it is |
|---|---|---|
| 1 handcrafted | `HandcraftedModel(weighting="feature" \| "group")` | evidence-weighted formula over provided columns (negation-corrected NRC, ctx, cue words, punctuation) plus speech types and the short-exclamation flag (`vapred/text_features.py`); procedural lines get valence 0.5 |
| 2 embedding | `EmbeddingModel(WordEmbedding)` | self-trained word2vec per language, mapped to NRC word ratings with Ridge; speech score = mean word score |
| 3 ensemble | `EnsembleModel([HandcraftedModel(), EmbeddingModel(...)], weighting=...)` | one formula over all members' evidence groups. `"feature"` = **S3 (current best)**; `"group"` = SB1 |
| 4 distilled | `DistilledModel(teacher, WordEmbedding)` | per-language MLP on the mean word2vec vector, trained to reproduce a teacher's scores; text-only, so `predict_text([...])` works in a live demo |

Building blocks: `vapred/lexicon.py` (NRC loading, tokenizer), `vapred/text_features.py` (speech types), `vapred/model.py` (`FormulaModel`, `NegationFormulaModel`, `EvidenceFormulaModel`, `build_weights`).

```python
from vapred import WordEmbedding, HandcraftedModel, EmbeddingModel, EnsembleModel, DistilledModel
emb = WordEmbedding.load("runs/w2v", "~/Desktop/hackathon/nrc_vad")     # word2vec models + NRC mapping
best = EnsembleModel([HandcraftedModel(), EmbeddingModel(emb)], weighting="feature").train(X_train)
pred = best.predict(X_test)                                             # == submission_w2v_short_s3.csv
demo = DistilledModel(best, emb).train(X_train)                         # text-only student
demo.predict_text(["C'est scandaleux !"], source="assemblee")
```

**Inference script:** `python -I scripts/infer.py <input.csv> [--num-row N] [--output predictions.csv]` trains the best model on the training CSV, read with `pd.read_csv(train, nrows=num_row, usecols=...)`, and writes predictions for `<input.csv>` in the submission format. With all training rows (no `--num-row`), `scripts/infer.py vapred/data/x_test_final.csv` reproduces `submission_w2v_short_s3.csv` exactly (difference 0), in about 3 minutes. A smaller `--num-row` shifts the predictions; and since the training CSV is sorted by source, small values give a one-chamber model (the script warns).

**Verified equivalence:** `python -I scripts/verify_ensemble.py vapred/data runs/w2v ~/Desktop/hackathon/nrc_vad runs/fasttext/submissions` rebuilds every feature from raw text with these classes (no cached features). It reproduces `submission_w2v_short_s3.csv` (weighting="feature") and `submission_s3_sb1.csv` (weighting="group") with a maximum difference of 1.1e-16.

The `experiments/` scripts are the research history that produced these classes. Results and decisions are in `experiments/README.md`.

## Leaderboard history (valence / arousal)

| submission | V | A |
|---|---|---|
| L1: organisers' features, ±1 formula | 0.33 | 0.32 |
| + negation flip (N-flip) | 0.36 | 0.32 |
| N-flip + fastText word scores | 0.38 | 0.35 |
| fastText word scores alone | 0.33 | 0.37 |
| N-flip + fastText + 4 speech types | 0.43 | 0.40 |
| same, fastText arousal weighted 50/50 | 0.43 | < 0.40 |
| N-flip + **word2vec** + 4 types | 0.44 | 0.41 |
| **+ short-text features (S3)** | **0.44** | **0.44** |
| S3 with arousal centred at 0.35 | 0.44 | 0.24 |
| S3 + confrontation / second-person / stance features | 0.44 | 0.44 |

The other session's probes: evidence shrinkage of the *whole* score lowered valence; formal-address-as-calm didn't help; lexicon-only arousal (`nrc_A_mean`) scored 0.13. The top team reports about 0.75–0.8.

## Insights for whoever continues

**About the LLM labels (evaluation proxy):**
- **Valence ranking: a good guide early on, now unreliable for small changes.** Leaderboard valence has stayed at 0.44 since word2vec, while offline valence rose 0.464 → 0.489 → 0.508 (short-text and confrontation features). It overstates gains from lexicon/embedding changes by roughly half (e.g. offline +0.025 → leaderboard +0.00 for short-text evidence weighting).
- **Arousal ranking: an unreliable guide** in both directions. fastText-only scored 0.16 offline and 0.37 real; the arousal reaction feature looked good only offline.
- **Scale (mean and spread): wrong for the real target.** The LLM's arousal averages 0.31 because of the band definitions in *our own prompt*. The real arousal average is **above 0.5**: moving our centre down to 0.35 dropped arousal 0.44 → 0.24. Never take output scale from the LLM.
- The LLM is biased exactly where its prompt imposed rules (short reactions kept moderate, procedural lines calm).

**About CCC:**
- CCC = Pearson r × scale match. Calibration can raise CCC at most to r; only better ranking raises r.
- Our centre 0.5 / spread 0.15 is an arbitrary choice. The user rejects tuning it on the leaderboard ("reward hacking").
- A defensible, label-free alternative not yet tried: output on the lexicon's natural scale (the mean and spread of word-rating averages over training speeches).

**Data facts (measured):**
- **No overlap:** 0% of test texts appear verbatim in train (split by text). But nearly all test sittings (date + source) also appear in train.
- **Rows are in debate order** (93% of consecutive train ids share date + source), and interjections sit between the parts of the speech they interrupt.
- **French `clean_text` is in French.** The `nrc_*`, `ctx_*`, `en_*` and `glove_*` features were computed by the organisers on a hidden English translation; surface and `native_*` features on the original text.
- **English transcripts almost never contain "!"** (0.2–0.3% vs 23% in French), so exclamation features are effectively French-only. English arousal is the weakest part (uk_commons arousal ≈ 0.1 against the LLM).
- The TF-IDF families in the feature dictionary are absent from the files.

**What worked:**
- negation flip;
- word-level scores from self-trained embeddings mapped to NRC (word2vec > fastText: letter pieces leak spelling into meaning);
- speech types;
- short-text handling.

**What didn't (offline, documented in `experiments/README.md`):**
- policy topics (theme dictionary);
- nearest-lexicon-word scoring (k = 5 ≈ ties regression; whole-speech-vector form useless);
- phrase tokens with continued word2vec training (word-level `not_good` works, no speech-level gain);
- neighbour-speech context;
- distant supervision from recorded reactions (approval vs protest is near chance within a chamber: it depends on who speaks, not tone);
- round-2 speech types (+0.003).

**Why 0.75–0.8 is probably out of reach under these rules:** without speech-level labels, everything here is lexicon/rule based. The literature shows such methods are weak per text, and arousal is largely unreadable from transcripts. Top scores almost certainly use a supervised signal or pretrained models. Re-check with the organisers whether training on LLM labels is really forbidden.

**Untried ideas, roughly by expected value:**
1. lexicon-natural output scale (label-free calibration);
2. valence shifters as rules (stop / prevent / against / lutter contre before a negative word), for moral-stance speeches;
3. a text-only demo model rebuilt on word2vec;
4. separate output centres per source.

## Code map

```
vapred/model.py       Model interface; FormulaModel (standardise → ±1 weighted sum → rank-to-normal output);
                      NegationFormulaModel (negation-corrected NRC valence); DEFAULT_WEIGHTS
vapred/evaluator.py   Evaluator.evaluate(y_true, y_pred, groups) → CCC (+ pearson, bias, sd_ratio) per target/group
tests/                python -m pytest -q
experiments/          every experiment script; results and decisions in experiments/README.md
  verify_lexicon.py   which NRC version the organisers used
  ft_train.py / ft_score.py        fastText route (corpora, vectors, NRC mapping, features)
  w2v_eval.py         word2vec route (current best word scores)
  speech_type_eval.py / speech_type_eval2.py   speech-type flags
  short_text_eval.py  S3 (current best) + disagreement CSV
  diagnose.py         worst disagreements vs the LLM, mined from its rationales
  ablation.py, topic_eval.py, knn_eval.py, w2v_phrases_eval.py, neighbour_eval.py, reaction_eval.py
scripts/failure_analysis.py        the other session's failure analysis
docs/                 AGENT_PROMPT.md (brief), LITERATURE.md (checked papers); BRIEF/STRATEGY/DESIGN/EVALUATION
                      describe an earlier supervised design (data facts still valid, code references stale)
```
