# Experiments

## Route 1: fastText word vectors + NRC lexicon supervision (2026-11-28)

**Goal:** give every word a valence/arousal score, including words missing from the NRC lexicon, by learning a mapping from self-trained fastText vectors to the lexicon's human word ratings. Then score speeches by averaging. No LLM labels are used for training; the LLM's test labels are used for evaluation only.

### How to run
```bash
python -I experiments/verify_lexicon.py vapred/data/x_train_final.csv ~/Desktop/hackathon/nrc_vad   # which NRC version matches
python -I experiments/ft_train.py vapred/data/x_train_final.csv runs/fasttext                      # ~6 min
python -I experiments/ft_score.py vapred/data ~/Desktop/hackathon/nrc_vad runs/fasttext vapred/eval_data/submission_llm.csv   # ~3 min
```
- Lexicons live outside the repo, in `~/Desktop/hackathon/nrc_vad/`: NRC VAD v1 (with translations) and v2.1, downloaded from saifmohammad.com. Free for non-commercial research and educational use.
- Outputs go to `runs/fasttext/` (git-ignored, 2.1 GB): models, `features.parquet`, `results.csv`, and `submissions/submission_<name>.csv` for every candidate.

### Steps and decisions
1. **Lexicon version:** NRC VAD **v2.1** (rescaled from −1…1 to 0–1) reproduces the organisers' `nrc_V_mean` with correlation 0.954 (arousal 0.901) on 3,000 English training speeches; v1 only reaches 0.785. So the organisers used v2.x. The match isn't exact (15% of rows identical), so their word splitting or phrase handling differs slightly.
2. **Lexicons used:**
   - English: v2.1 single words (44,721).
   - French: v1's machine-translated French words, joined via their English word to the v2.1 scores, so both languages share one scale (13,058 words).
3. **fastText:** trained separately per language on **training text only**: skip-gram, 100 dimensions, character pieces of 3–6, words seen at least 5 times, 5 epochs. English: 40.3M tokens, 47,751-word vocabulary. French: 22.6M tokens, 39,689 words.
4. **Mapping:** Ridge regression from word vector to V and A (regularisation strength picked by cross-validation on lexicon words). On 20% of lexicon words held out:

| | valence r | arousal r | (words in corpus vocabulary only) |
|---|---|---|---|
| English | 0.48 | 0.33 | V 0.62, A 0.38 |
| French | 0.44 | 0.37 | V 0.52, A 0.43 |

   This is weaker than published results with large pretrained vectors (my recollection: roughly 0.7–0.85 for valence). 40M tokens and 100 dimensions are small, and only 44% of the English lexicon appears 5+ times in the corpus.
5. **Speech features (pre-declared):**
   - `ft1`: mean of the *true* lexicon scores over matched words.
   - `ft2`: lexicon score where available, fastText-predicted otherwise, averaged over all words.
   - `ft3`: fastText-predicted scores for every word.

   Each target's feature goes through the same `FormulaModel` output scale (rank → bell curve, centre 0.5, sd 0.15).

### Results: test set (372,812 speeches), CCC against the LLM's test labels

| candidate | mean | valence | arousal | V assemblee | V senat | V uk_commons | V us_congress |
|---|---|---|---|---|---|---|---|
| reference L1 | 0.287 | 0.342 | 0.231 | 0.332 | 0.334 | 0.324 | 0.308 |
| reference N-flip | 0.306 | 0.382 | 0.231 | 0.391 | 0.390 | 0.344 | 0.319 |
| FT-1 lexicon on own tokens | 0.218 | 0.352 | 0.084 | 0.355 | 0.399 | 0.280 | 0.289 |
| FT-2 expanded lexicon | 0.274 | 0.412 | 0.136 | 0.452 | 0.455 | 0.269 | 0.390 |
| FT-3 domain-adapted | 0.278 | 0.396 | 0.161 | 0.445 | 0.400 | 0.282 | 0.392 |
| L1 + FT-2 | 0.304 | 0.376 | 0.232 | 0.383 | 0.387 | 0.325 | 0.331 |
| L1 + FT-3 | 0.316 | 0.389 | 0.242 | 0.394 | 0.380 | 0.343 | 0.359 |
| N-flip + FT-2 | 0.320 | 0.408 | 0.232 | 0.431 | 0.431 | 0.342 | 0.340 |
| **N-flip + FT-3** | **0.332** | **0.422** | **0.242** | 0.445 | 0.428 | 0.359 | 0.366 |

Arousal per source for N-flip + FT-3: assemblee 0.388, senat 0.388, uk_commons 0.092, us_congress 0.098.

### What it shows
- **Valence: route 1 helps clearly.**
  - FT-2 alone (0.412) beats every earlier model, including N-flip (0.382). Combined, N-flip + FT-3 reaches 0.422.
  - The gain is largest in French (assemblee 0.33 → 0.45) and us_congress (0.31 → 0.37).
  - For valence the LLM labels have tracked the leaderboard closely (L1: 0.342 offline, 0.33 leaderboard), so this gain should carry over.
- **Expanding the lexicon matters more than domain adaptation:**
  - Scoring French text directly with the translated lexicon (FT-1) is about as good as the organisers' translate-then-score features.
  - Adding predicted scores for words missing from the lexicon (FT-2) is what adds the gain.
- **uk_commons valence gets worse with FT features alone** (0.27–0.28 vs 0.32). Only the combinations keep it level.
- **Arousal: little change** (0.231 → 0.242). The fastText arousal features help French and do nothing for English, matching the literature (arousal is hard to read from transcripts). Arousal scores against the LLM also don't predict the leaderboard (L1: 0.23 offline vs 0.32 leaderboard), so judge arousal changes on the leaderboard only.
- **Predicted word scores are pulled toward the middle** (e.g. "honourable" 0.94 → 0.59, "war" 0.02 → 0.33). That's partly domain adaptation ("war" in parliament is often procedural) and partly regression shrinkage. The two can't be separated here. The speech-level rank transform removes the overall scale effect.
- **Live demo:** `ft2`/`ft3` are computed from raw text alone, so a text-only model (FT-2 or FT-3) can score a typed sentence. The combined models still need the organisers' provided columns.

### Caveats
- 9 candidates were pre-declared and compared against the LLM labels. That's evaluation, but picking the best of 9 on the same labels flatters the winner slightly.
- The fastText route is raw-text processing with self-trained vectors (Phase 1). Confirm with the organisers that this, and the v1 French translations, are acceptable.

## Topics as a signal (2026-11-28)

`experiments/topic_eval.py` tests whether *what a speech is about* carries valence/arousal, using the organisers' theme dictionary (`dictionnaire_thematiques_parlement.xlsx`: 10 policy themes × ~45 unambiguous terms; French terms for French speeches, English for English).

**Coverage:** only **24%** of speeches mention any theme term (assemblee/senat ~21%, uk_commons ~27%, us_congress 25%).

**Diagnostic** (test set, by dominant theme; evaluation only):

| theme | n | LLM valence | our valence | LLM arousal | our arousal |
|---|---|---|---|---|---|
| Finances publiques | 10,525 | 0.441 | 0.477 | 0.405 | 0.504 |
| Immigration & asile | 3,267 | 0.447 | 0.474 | 0.434 | 0.542 |
| Europe & souveraineté | 4,517 | 0.457 | 0.527 | 0.404 | 0.523 |
| Retraites & social | 7,875 | 0.473 | 0.508 | 0.411 | 0.494 |
| Économie & emploi | 21,783 | 0.483 | 0.519 | 0.421 | 0.530 |
| Institutions & démocratie | 19,474 | 0.485 | 0.513 | 0.300 | 0.467 |
| Climat & énergie | 3,653 | 0.485 | 0.513 | 0.387 | 0.514 |
| Numérique, IA & info | 2,024 | 0.485 | 0.521 | 0.383 | 0.520 |
| Santé & crise sanitaire | 7,899 | 0.492 | 0.504 | 0.421 | 0.531 |
| International & défense | 8,024 | 0.510 | 0.506 | 0.441 | 0.599 |
| (no theme) | 283,771 | 0.480 | 0.509 | 0.281 | 0.506 |

- **Policy topics barely move valence:** the LLM's theme means span only 0.44–0.51 (sd 0.020), against a per-speech sd of 0.17. Our model already reproduces that spread (sd 0.017). Ranking errors per theme are small (±0.06 percentile).
- **Arousal differs more** (themed speeches 0.38–0.44 vs 0.28 unthemed), but themed speeches are the longer, substantive ones. That's most likely the LLM's length habit, which the leaderboard has already shown not to reflect the real target.

**Label-free topic priors, tested both ways** (signal: +, remove: −). Corpus = the best model's mean prediction over training speeches mentioning the theme; lexicon = NRC rating of the theme's terms.

| candidate | mean CCC | valence | arousal | valence (themed speeches) |
|---|---|---|---|---|
| best (N-flip + FT-3) | **0.332** | **0.422** | 0.242 | **0.417** |
| + topic (corpus) | 0.332 | 0.413 | 0.252 | 0.377 |
| − topic (corpus) | 0.313 | 0.408 | 0.218 | 0.365 |
| + topic (lexicon) | 0.313 | 0.404 | 0.222 | 0.340 |
| − topic (lexicon) | 0.329 | 0.411 | 0.247 | 0.399 |

**Verdict:** policy topic adds no valence information beyond the words themselves; every topic variant lowers valence. The one possible gain, +0.01 arousal from "+ topic (corpus)", is within what LLM arousal can't be trusted to measure, and is likely length in disguise. Topic features are **not** adopted. Speech *type* (tribute, condolence, procedural, interjection, question) is a more promising "context" signal than policy topic.

## Speech type as a signal (2026-11-28)

`experiments/speech_type_eval.py` flags four speech types with fixed text patterns (French for assemblee/senat, English for the others). Each type's direction comes from its meaning, never from fitting:
- **tribute:** hommage, félicit…, condoléances / pay tribute, congratulat…, passed away, birthday…; valence +1.
- **approval interjection** (≤ 6 words): très bien, bravo, exactement / hear hear, well said; valence +1.
- **protest interjection** (≤ 6 words): non, faux, honte, scandale, n'importe quoi / no, shame, rubbish; valence −1, arousal +1.
- **procedural line** (≤ 40 words): la parole est à, avis de la commission, (dé)favorable / I yield, unanimous consent, I move; valence set to neutral, arousal −1.

**Coverage (test):** tribute 3.5% (us_congress 8%), approval 2.6% (French only), protest 0.6%, procedural 18.5% (assemblee 21%, senat 25%, us_congress 26%, uk_commons 1%).

**Diagnostic, best model per type** (mean percentile error, + = we rank too high): tributes −0.10 valence (we under-rate praise); approval interjections −0.08 valence; procedural lines +0.16 arousal (we call them more heated than the LLM).

| candidate (each added to N-flip + FT-3) | mean CCC | valence | arousal | V us_congress | V assemblee |
|---|---|---|---|---|---|
| best (N-flip + FT-3) | 0.332 | 0.422 | 0.242 | 0.366 | 0.445 |
| + tribute | 0.340 | 0.438 | 0.242 | 0.420 | 0.446 |
| + interjections | 0.339 | 0.434 | 0.244 | 0.366 | 0.468 |
| + procedural ⚠ | 0.353 | 0.425 | 0.280 | 0.422 | 0.444 |
| **+ tribute + interjections** | 0.347 | **0.450** | 0.244 | 0.420 | 0.469 |
| + all four ⚠ | **0.368** | 0.455 | 0.282 | 0.473 | 0.470 |

**Reading it:**
- **Tribute and interjection types give real valence gains** (+0.028 combined), aimed at exactly what the diagnosis found: praise under-rated in us_congress, and French approval/protest interjections.
- **⚠ Procedural gains are suspect.** The LLM's prompt itself ordered "procedural lines are neutral and calm", so the LLM rewards this rule whatever the real target is. The other session's similar change (formal address as calm) didn't move the leaderboard.
- **Interjections are also where the LLM is biased** (its prompt tried to keep short reactions moderate). Confirm on the leaderboard.

**Probe plan:** submit `submission_type_tribute_interjections.csv` first (valence change only). Then `submission_type_all_four.csv`, to test whether the procedural rule holds for the real target.

## Speech types, round 2 (2026-11-28)

`experiments/speech_type_eval2.py`. The base is round 1's "all four" (leaderboard 0.43 / 0.40). Pre-declared additions:
- **stage directions:** applause (valence +1, arousal +1), uproar (valence −1, arousal +1), laughter (arousal +1);
- **procedural+:** more formulas (même avis, sagesse, retrait, rappel au règlement / Order., I call, without objection, so ordered…);
- **tribute without condolences.**

**Coverage (test):** applause 0.22%, uproar 0.17%, laughter 0.03%, almost all in assemblee. The senat and English transcripts carry nearly no stage directions in `clean_text`. Procedural+ covers 19.6% (vs 18.5%); uk_commons coverage rises from 0.9% to 3.7%.

| candidate | mean CCC | valence | arousal |
|---|---|---|---|
| base (N-flip + FT-3 + 4 types) | 0.368 | 0.455 | 0.282 |
| + stage directions | 0.369 | 0.455 | 0.283 |
| procedural+ | 0.370 | 0.457 | 0.283 |
| tribute without condolences | 0.368 | 0.454 | 0.282 |
| + stage + procedural+ | **0.371** | **0.457** | **0.285** |
| + all three | 0.371 | 0.457 | 0.285 |

**Verdict:** round 2 is saturated (+0.003 at best). Stage directions are too rare once the transcripts have been cleaned. Extended procedural patterns help uk_commons arousal a little (0.080 → 0.092). Treating condolences as positive or not makes no difference. The remaining errors aren't in easily named speech types: the next gains have to come from how words are scored (valence shifters, evidence-aware weighting).

## Ablation of the best model (2026-11-28)

`experiments/ablation.py`: remove one component at a time from the full model (N-flip + FT-3 + speech types incl. round 2). CCC against the LLM's test labels:

| model | mean | valence | arousal | Δ valence | Δ arousal |
|---|---|---|---|---|---|
| full (N-flip + FT-3 + types) | 0.371 | 0.457 | 0.285 | | |
| − FT-3 (no embedding model) | 0.352 | 0.423 | 0.281 | −0.034 | −0.004 |
| − negation flip | 0.357 | 0.430 | 0.285 | −0.028 | 0.000 |
| − speech types | 0.332 | 0.422 | 0.242 | −0.036 | −0.043 |
| − provided features (FT-3 + types only) | 0.369 | **0.461** | 0.276 | +0.004 | −0.009 |
| FT-3 only | 0.278 | 0.396 | 0.161 | −0.062 | −0.124 |
| provided features only (N-flip) | 0.306 | 0.382 | 0.231 | −0.076 | −0.054 |

- **The embedding model is one of the three big valence components** (−0.034 without it, about as much as negation or speech types). For arousal it adds almost nothing once speech types are in.
- **A text-only model (FT-3 + types, none of the organisers' features) matches the full model:** valence 0.461, arousal 0.276. It's better for French (valence 0.50 vs 0.47) and us_congress, much worse for uk_commons (0.30 vs 0.38). It can score any typed sentence, so it's the natural **live-demo model** (`runs/fasttext/text_only_ft3_types.json`, `submissions/submission_text_only_ft3_types.csv`).

## Nearest lexicon words instead of regression (2026-11-28)

`experiments/knn_eval.py`: score a word by the mean NRC rating of its k nearest lexicon words in fastText space (cosine), instead of the Ridge mapping. Two pre-declared forms: per word then averaged over the speech (`knn3`, `knn5`), or nearest words to the whole-speech mean vector (`sknn3`, `sknn5`).

| word scores | standalone mean / V / A | in best model mean / V / A |
|---|---|---|
| FT-3 (regression) | 0.278 / 0.396 / 0.161 | **0.368 / 0.455 / 0.282** |
| knn5 (per word) | 0.286 / 0.374 / 0.197 | 0.366 / 0.443 / 0.290 |
| knn3 (per word) | 0.251 / 0.357 / 0.145 | 0.358 / 0.439 / 0.278 |
| sknn3 (speech vector) | 0.089 / 0.193 / −0.014 | 0.345 / 0.435 / 0.255 |
| sknn5 (speech vector) | 0.096 / 0.190 / 0.002 | 0.342 / 0.429 / 0.256 |

- **k = 5 beats k = 3:** more neighbours smooth out look-alike matches ("brexit" → "inflectionless").
- **The speech-vector form is nearly useless:** the mean vector is dominated by common words.
- **Per-word knn5 roughly ties the regression** (valence −0.012, arousal +0.008).

## word2vec instead of fastText (2026-11-28)

`experiments/w2v_eval.py`: gensim Word2Vec trained on the same corpora with the same settings (skip-gram, 100 dims, window 5, min_count 5, 5 epochs), the same Ridge mapping to NRC v2.1, and the same best model with `w2v` in place of `ft3`.
- word2vec has no word pieces, so words seen < 5 times get no vector and are skipped (the median speech still has 100% of its tokens covered).
- The mapping is fitted on lexicon words with a vector (en 19,531; fr 7,894). Held-out r: en V 0.58 / A 0.35; fr V 0.50 / A 0.41.

| word vectors | standalone mean / V / A | in best model mean / V / A |
|---|---|---|
| fastText | 0.278 / 0.396 / 0.161 | 0.368 / 0.455 / 0.282 |
| **word2vec** | **0.386 / 0.427 / 0.345** | **0.389 / 0.464 / 0.314** |

- **word2vec is clearly better, standalone and inside the best model.** The biggest change is arousal, especially us_congress (standalone 0.06 → 0.32).
- A likely reason: fastText builds every vector partly from letter pieces, which mixes spelling similarity into meaning ("shameful" near "blameful"). Rare and unseen words also get noisy piece-based scores. word2vec vectors are purely about context, and it simply skips rare words.
- **Caveat:** arousal against the LLM is an unreliable guide (fastText-only scored 0.16 offline but 0.37 on the leaderboard). Only a submission says how much of this is real.
- Probe files: `runs/fasttext/submissions/submission_w2v_best.csv` (best model with word2vec) and `submission_w2v_alone.csv`.

## Short texts: evidence weighting + short-exclamation flag (2026-11-28)

`experiments/short_text_eval.py`. Base = leaderboard best (N-flip + word2vec + 4 types, 0.44 / 0.41). Pre-declared:
- **S1 evidence weighting:** every lexicon-based input (NRC, ctx and word2vec scores) is shrunk toward its training mean by n/(n+5), with n = NRC-matched words (word count for word2vec). Form features and speech types are untouched.
- **S2:** a flag for ≤ 6 words containing "!" (7.9% of test speeches) → arousal +1.
- **S3:** both.

| candidate | mean | valence | arousal | V 1–5 words | V 151+ words | A 1–5 words | A 151+ words |
|---|---|---|---|---|---|---|---|
| base (word2vec best) | 0.389 | 0.464 | 0.314 | 0.583 | 0.513 | 0.230 | 0.275 |
| S1 evidence weighting | 0.404 | 0.489 | 0.318 | 0.618 | 0.575 | 0.220 | 0.290 |
| S2 short-exclamation flag | 0.397 | 0.464 | 0.329 | 0.583 | 0.513 | 0.278 | 0.278 |
| **S3 = S1 + S2** | **0.411** | **0.489** | **0.332** | 0.618 | 0.575 | 0.280 | 0.293 |

- **S1's biggest valence gain is on *long* speeches** (151+ words: 0.513 → 0.575), not only short ones. Short texts had extreme lexicon values that inflated each feature's spread, which shrank everyone else's signal after standardisation. Damping them gives long speeches back their weight. That also means the gain isn't just the LLM's "keep short reactions moderate" bias.
- **S2 lifts arousal on short texts** (1–5 words: 0.230 → 0.278).
- **Still to check on the leaderboard:** the other session's whole-score shrinkage gained offline and lost on the leaderboard. S1 differs (lexicon inputs only, form features keep full weight), but only a submission settles it.
- Probe file: `runs/fasttext/submissions/submission_w2v_short_s3.csv` (also `_s1`, `_s2`).

**Disagreement CSV:** `runs/disagreements_w2v_best.csv` (git-ignored: it contains test text and LLM labels). The 500 distinct texts with the largest rank gap between the leaderboard-best model and the LLM, for each of: valence too high, valence too low, arousal too high, arousal too low. Columns: raw text, our and LLM scores, rank gaps, LLM rationales, and the S3 predictions for comparison.

## Phrase tokens + continued word2vec training (2026-11-28)

`experiments/w2v_phrases_eval.py`. Load the existing word2vec models, add phrase tokens to the vocabulary (`build_vocab(update=True)`), and train 3 more epochs on a phrased copy of the training corpus. Continued training is quick: 1–2 minutes per language.
- **shifter phrases:** a negation/stance word joined to the next content word ("not good" → `not_good`, "contre le racisme" → `contre_racisme`); pairs seen ≥ 5 times. That's 8,283 English and 5,861 French phrases.
- **generic phrases:** gensim `Phrases` (min_count 20, threshold 10): 9,732 English, 7,817 French; mostly names and collocations.

**At word level, the shifter phrases behave as hoped:** `not_good` V 0.43 vs `good` 0.72; `pas_bon` 0.38 vs `bon` 0.62; `pas_acceptable` 0.33. That's moved toward neutral/negative, though not fully reversed.

| word scores | standalone mean / V / A | in S3 (current best) mean / V / A |
|---|---|---|
| word2vec (current) | **0.386** / 0.427 / **0.345** | **0.411** / 0.489 / **0.332** |
| + shifter phrases (continued) | 0.368 / 0.432 / 0.304 | 0.408 / 0.490 / 0.326 |
| + generic phrases (continued) | 0.349 / 0.419 / 0.280 | 0.408 / 0.492 / 0.323 |

**Verdict: no gain; not adopted.**
- Inside S3, valence is flat (+0.001 to +0.003). Negation is already handled by the N-flip correction, and a joined phrase moves a speech's average only slightly.
- Arousal drops a little, and standalone scores get worse. The extra training epochs shift every vector, not just the new phrases.

## Neighbour context (2026-11-28)

`experiments/neighbour_eval.py`. Rows are stored in debate order (93% of consecutive train ids, 89% of test ids, share date and source), and interjections sit between the parts of the speech they interrupt. Feature: the mean of the current best model's (S3) own predictions over the rows at id ±1, ±2 in the same sitting. That's computed within each split, with no labels; 95–97% of rows have a neighbour.

- **Context does carry signal:** the LLM's own labels correlate with their neighbours' at valence 0.20 and arousal 0.30. Our S3 scores correlate with their neighbours' at 0.14 and 0.29.

| candidate | mean | valence | arousal | V 1–5 words | A 1–5 words |
|---|---|---|---|---|---|
| **S3 (current best)** | **0.411** | **0.489** | **0.332** | 0.618 | 0.280 |
| N1 + neighbour V and A | 0.407 | 0.487 | 0.328 | 0.610 | 0.280 |
| N2 + neighbour A only | 0.408 | 0.489 | 0.328 | 0.618 | 0.280 |
| N3 + neighbour A, neighbour V for > 6 words | 0.407 | 0.487 | 0.328 | 0.611 | 0.280 |

**Verdict: no gain; not adopted.**
- All three variants are slightly worse, short texts included.
- The context a speech shares with its neighbours (topic, a heated stretch of debate) seems to be already captured by its own words and type flags. A neighbour's score mostly adds the neighbour's own noise.

## Distant supervision from recorded reactions (2026-11-28)

`experiments/reaction_eval.py`. Rows are in debate order, so a reaction row (approval: très bien / bravo / applause; protest: c'est faux / mais non / uproar; or any ≤ 6-word exclamation) is attached to the > 6-word speech it answers (up to 3 rows back, same sitting, training rows only).
- **Labels:** valence = approval (1) vs protest (0); arousal = drew a short exclamation (1) or not (0).
- **Learner:** logistic regression on the translation-based provided features (nrc, ctx, en, GloVe), so it can score English speeches too.

**Labels:**
- valence: 10,191 speeches (63% approval), 90% French;
- arousal: 756,344 speeches, 4% positive.

**How predictable reactions are,** on held-out sittings (AUC: 0.5 = random, 1 = perfect):

| | overall | assemblee | senat | uk_commons | us_congress |
|---|---|---|---|---|---|
| valence (approval vs protest) | 0.605 | 0.524 | 0.544 | 0.472 | 0.536 |
| arousal (drew an exclamation) | 0.784 | 0.595 | 0.561 | 0.498 | — |

- **Within each source, reactions are close to unpredictable from the speech's features.** The overall AUCs come mostly from differences *between* sources: French chambers interject, English ones barely do.
- **Whether a speech draws applause or protest depends mostly on who is speaking** (government vs opposition), not on its tone. So reactions are a weak stand-in for valence.

| candidate | mean | valence | arousal | A us_congress |
|---|---|---|---|---|
| S3 (current best) | 0.411 | **0.489** | 0.332 | 0.233 |
| S3 + react_V | 0.408 | 0.485 | 0.332 | 0.233 |
| **S3 + react_A** | **0.419** | 0.489 | **0.349** | 0.288 |
| S3 + react_V + react_A | 0.417 | 0.485 | 0.349 | 0.288 |
| reaction model alone | 0.051 | −0.039 | 0.141 | 0.316 |

**Verdict:**
- **The valence reaction model hurts; not adopted.**
- **The arousal reaction feature gains +0.017 offline,** all in us_congress (French arousal drops). Since the model mainly learned source differences, and LLM arousal is a weak guide, treat this as unconfirmed. Probe file: `runs/fasttext/submissions/submission_reaction_s3_plus_react_a.csv`.
- **Overall:** the recorded reactions don't give a usable speech-level training signal for tone.

## GloVe → VAD with the organisers' NRC averages as teacher (provided features only, 2026-11-28)

`experiments/glove_teacher_eval.py`. Prompted by the organisers' hint that about 0.6 is reachable from the provided features alone. Idea: if the target is a length-weighted mean of chunk scores from a scorer that's linear in GloVe vectors, the target is roughly linear in the provided `glove_mean_*`. Ridge regression from the 50 GloVe columns to the speech's NRC average (valence negation-corrected; arousal plain), fitted on 757,892 training speeches with ≥ 3 NRC matches.

- **How well GloVe reproduces the NRC averages,** on held-out training speeches: valence r = 0.69 (R² 0.48), arousal r = 0.59 (R² 0.34).
- **Its natural scale is very narrow:** valence mean 0.56, sd 0.036; arousal mean 0.46, sd 0.033.

| candidate | V CCC | V Pearson | A CCC | A Pearson |
|---|---|---|---|---|
| G1 GloVe projection, natural scale | 0.092 | 0.277 | 0.023 | 0.113 |
| G2 GloVe projection, usual scale | 0.278 | 0.285 | 0.111 | 0.174 |
| **S3 (current best)** | **0.489** | **0.503** | **0.332** | **0.562** |
| G3 S3 + GloVe projection | 0.482 | 0.497 | 0.325 | 0.549 |

**Verdict: no gain.**
- The GloVe projection mostly re-creates the NRC lexicon averages, and those rank poorly (on the leaderboard, `nrc_A_mean` alone scored 0.13 arousal).
- So the organisers' 0.6 isn't explained by a label-free GloVe → NRC mapping. A learned weighting of the 214 provided features is the most plausible route to 0.6, and learning weights needs speech-level labels.

## Gradient boosting without labels: co-training on confident pseudo-labels (2026-11-28)

`experiments/cotrain_gbm_eval.py`. Per target, a *lexicon view* (NRC features, word2vec score) and a *form view* (speech types, cue words, punctuation, short-exclamation flag) are scored by the fixed formula.
- **Pseudo-labels** (training speeches only): positive if both views put a speech in their top 20%, negative if both put it in their bottom 20%.
- **Views agree only weakly:** rank correlation 0.26 for valence, 0.17 for arousal.
- **Confident labels:** valence 48k positive / 16k negative (7% of speeches); arousal 50k / 67k (13%).
- **LightGBM inputs:** B1 = all 214 provided columns; B2 = 189 provided columns, with every column used to build the labels removed.

The pseudo-labels are trivially separable (held-out AUC 1.000 even for B2). Confident extremes are far apart, so the trees mostly learn where the extremes lie, not the ordering in the middle.

| candidate | mean | V CCC | V Pearson | A CCC | A Pearson |
|---|---|---|---|---|---|
| B1 alone (provided features only) | 0.358 | 0.421 | 0.433 | 0.295 | 0.515 |
| **B2 alone (provided features only)** | 0.385 | 0.448 | 0.458 | 0.322 | 0.559 |
| **S3 (current best)** | **0.411** | **0.489** | 0.503 | 0.332 | 0.562 |
| S3 + B1 | 0.406 | 0.485 | 0.499 | 0.326 | 0.553 |
| S3 + B2 | 0.409 | 0.484 | 0.499 | 0.334 | 0.566 |

- **B2 is the strongest model so far that uses only the organisers' features at prediction time:** valence 0.448 vs N-flip's 0.382 against the LLM. So a *learned* weighting of the provided columns clearly beats hand-set ±1 weights, which is consistent with the organisers' 0.6 hint.
- **But it adds nothing on top of S3:** it learned what S3's own views already know. Not adopted for S3.
- Probe file if you want to check the provided-features-only potential on the leaderboard: `runs/fasttext/submissions/submission_cotrain_b2_alone.csv`. Expect valence around 0.41 (the LLM has overstated valence gains by roughly half), so below S3.

## Non-linear word mappings and emotional-word weighting (2026-11-28)

`experiments/w2v_weighting_eval.py`.
- **(4) Mapping from word2vec vector to NRC score:** Ridge vs LightGBM vs MLP. Label-free selection rule: best correlation on 20% held-out NRC words.
- **(3) Speech score:** weighted mean of word scores with weight = |score − 0.5| (W1) or its square (W2), vs the plain mean.

**Held-out NRC word correlation:**

| | en valence | en arousal | fr valence | fr arousal |
|---|---|---|---|---|
| Ridge (current) | 0.582 | 0.354 | 0.505 | 0.409 |
| **LightGBM** | **0.643** | **0.397** | **0.554** | **0.451** |
| MLP | 0.526 | 0.269 | 0.362 | 0.247 |

**Speech level** (CCC vs LLM; "best" = LightGBM, chosen by the rule above):

| mapping | weighting | standalone V / A | in S3 mean / V / A |
|---|---|---|---|
| **Ridge** | **plain (current)** | 0.428 / 0.346 | **0.411 / 0.490 / 0.332** |
| Ridge | W1 | 0.401 / 0.354 | 0.410 / 0.488 / 0.332 |
| Ridge | W2 | 0.393 / 0.344 | 0.407 / 0.485 / 0.329 |
| LightGBM | plain | 0.409 / 0.183 | 0.388 / 0.474 / 0.302 |
| LightGBM | W1 | 0.459 / 0.192 | 0.389 / 0.475 / 0.304 |
| LightGBM | W2 | 0.456 / 0.193 | 0.390 / 0.474 / 0.305 |

**Verdict: neither helps; current Ridge + plain mean stays.**
- **Better word-level accuracy didn't carry over to speeches.** LightGBM predicts lexicon words better but makes S3 worse (especially arousal, 0.332 → 0.302). Most tokens in a speech aren't lexicon words. On those, trees extrapolate erratically, while Ridge's smooth linear map degrades gracefully.
- **Emotional-word weighting changes nothing inside S3.** On its own it trades a little valence for a little arousal.
- **Lesson:** judge word-score changes at speech level. Held-out lexicon accuracy alone is a misleading yardstick.

## VADER-style contrast rule (2026-11-28)

`experiments/contrast_eval.py`. Within each sentence, words before the last contrast word (but / however / yet / nevertheless / nonetheless; mais / cependant / pourtant / toutefois / néanmoins) count 0.5×, words after it 1.5× (VADER's weights, untuned), in the word2vec speech average. 21% of test speeches contain one (uk_commons 33%, French 14–17%).

| inside S3 | mean | V CCC | A CCC | V CCC on contrast speeches |
|---|---|---|---|---|
| plain (current) | 0.411 | 0.489 | 0.332 | 0.472 |
| C1 contrast valence | 0.411 | 0.490 | 0.332 | 0.474 |
| C2 contrast valence + arousal | 0.411 | 0.490 | 0.332 | 0.474 |

**Verdict: no meaningful effect** (+0.002 valence on the speeches that contain a contrast word). Most such speeches have many sentences, and re-weighting the words around one contrast barely moves the speech's average or its rank. VADER's gains were on short social-media posts. Not adopted.

## Fixing the systematic failures: confrontation and stance (2026-11-28)

`experiments/confront_stance_eval.py`, targeting the top failure sources from `failure_tags.py`:
- **F1 confront flag:** second person (vous/votre/vos | you/your) + "?" or "!" + ≤ 30 words → valence −1, arousal +1. Covers 1.7% of test, almost all French: Hansard and the Congressional Record address members in the third person ("the hon. Gentleman"), so English has 0.1–0.3%.
- **F2 second-person density:** the organisers' `en_pronoun_you_density` → valence −1, arousal +1.
- **F3 stance flip:** in the word2vec average, negative words within 3 tokens after a stance word (contre, lutter, combattre… | against, condemn, fight, prevent…) are flipped around neutral.

| candidate | mean | V CCC | A CCC | V on confront rows | V on stance rows |
|---|---|---|---|---|---|
| S3 (current best) | 0.411 | 0.489 | 0.332 | 0.261 | 0.447 |
| F1 confront flag | 0.416 | 0.497 | 0.334 | 0.341 | 0.448 |
| F2 second-person density | 0.420 | 0.502 | 0.338 | 0.322 | 0.454 |
| F3 stance flip | 0.411 | 0.490 | 0.332 | 0.261 | 0.450 |
| F1 + F3 | 0.416 | 0.497 | 0.334 | 0.341 | 0.450 |
| **F1 + F2 + F3** | **0.423** | **0.508** | **0.339** | 0.360 | 0.457 |

- **Second-person address is a real, cheap signal:** F1 + F2 lift valence by +0.019 overall, and by +0.10 on the confrontational rows themselves.
- **The stance flip does almost nothing** (+0.003 on the 6.7% of speeches with a stance word): the same "word-level re-weighting barely moves long speeches" lesson as the contrast rule.
- **On the leaderboard,** expect about half the offline valence gain (around +0.01), given the LLM's usual overstatement.
- Probe file: `runs/fasttext/submissions/submission_s3_f1_f2_f3.csv`.

## Reliability weighting (classical test theory), 2026-11-28

`experiments/reliability_eval.py`. Each S3 feature, signed and standardised as in S3, is weighted by its correlation with the mean of the other features of its target (item-rest r), using training speeches only. R1 = max(r, 0); R2 = max(r, 0)/(1 − r²). The weights are perfectly stable across split halves (r = 1.000).

| candidate | mean | V CCC | A CCC |
|---|---|---|---|
| **S3 equal ±1 (current best)** | **0.411** | **0.489** | **0.332** |
| R1 reliability | 0.364 | 0.456 | 0.272 |
| R2 reliability/(1 − r²) | 0.348 | 0.438 | 0.258 |

**Verdict: clearly worse. The reason is the useful finding.**
- **Item-rest correlation rewards redundancy, not usefulness.** The six NRC/ctx lexicon features are computed from the same matched words, so they agree with each other and get about 80% of the valence weight. nrc_V_mean_neg alone reaches r = 0.88.
- **The independent signals look unreliable and get pushed to near zero:** speech types (0.04–0.17), cue words (0.08–0.22), questions (r = −0.21, dropped). Yet those are what carried the leaderboard gains.
- **Implication:** equal ±1 weights work *because* they give independent kinds of evidence a fair vote. The direction worth testing is the opposite of reliability weighting: **equal weight per evidence group** (scheme 2), which gives the redundant lexicon cluster *less* say.

## Equal weight per evidence group (scheme 2), 2026-11-28

`experiments/group_balance_eval.py`. Same S3 features and signs, but each evidence *group* gets equal total weight (split equally inside the group) instead of each *feature* getting ±1.

| scheme | valence weight shares | arousal weight shares |
|---|---|---|
| S3 (per feature) | lexicon 38%, word2vec 8%, cue words 31%, types 23% | lexicon 33%, word2vec 7%, cue 20%, form 27%, types 13% |
| SB1 (per group) | 25% each | 20% each |
| SB2 (word2vec merged into lexicon) | lexicon 28%, w2v 6%, cue 33%, types 33% | lexicon 21%, w2v 4%, cue 25%, form 25%, types 25% |

| candidate | mean | V CCC | V Pearson | A CCC | A Pearson |
|---|---|---|---|---|---|
| S3 (current best) | 0.411 | 0.489 | 0.503 | 0.332 | 0.562 |
| **SB1 equal per group** | **0.458** | **0.535** | **0.549** | **0.382** | **0.646** |
| SB2 word2vec in lexicon | 0.433 | 0.503 | 0.516 | 0.363 | 0.617 |

- **SB1 is the largest offline gain since the speech types** (+0.047 mean), on both targets and in every source.
- **Most of it comes from giving word2vec its own vote:** 25% of valence weight and 20% of arousal, up from 8% and 7%. SB2, which folds word2vec back into the lexicon group, keeps only about half the gain.
- **Caveats:**
  - The LLM proxy has overstated recent valence gains.
  - Probe A (fastText arousal at 50%) hurt on the leaderboard. SB1 is a milder, principled rebalance (20%), not a single-feature push.
  - Only a submission can confirm it.
- Probe file: `runs/fasttext/submissions/submission_s3_sb1.csv`.

## Transfer from EmoBank (human-rated sentences), 2026-11-28

`experiments/emobank_eval.py`. EmoBank: 10,062 English sentences rated 1–5 for valence/arousal/dominance by humans (CC-BY-SA 4.0), stored outside the repo in `~/Desktop/hackathon/emobank/`. **Rules caveat:** external labelled data isn't among the allowed inputs the user listed, so confirm with the organisers before submitting a model that uses it.

- **(a) Explainable Ridge** on features recomputed with the organisers' definitions (NRC v2.1 statistics, ctx_*, punctuation densities, log length) plus our word2vec scores. The parliament side uses the organisers' columns; each domain is standardised with its own statistics.
  - EmoBank test: V r = 0.51, A r = 0.35.
  - Largest weights: V: nrc_V_mean +, w2v_V +; A: exclamation density +, nrc_A_mean +.
- **(b) Two-layer CNN** on our frozen English word2vec vectors: conv(64, k3) → conv(64, k3) → max-pool → 2 outputs; early-stopped on EmoBank dev. EmoBank test: V r = 0.56, A r = 0.35.
  - English only: French speeches get a neutral value.
  - A first run had a bug (texts with no known word gave −1e4 after max-pooling, so training diverged). It's fixed.

| candidate (CCC vs LLM) | mean | V | A | V English | A English |
|---|---|---|---|---|---|
| EmoBank Ridge alone | 0.417 | 0.465 | 0.369 | 0.423 | 0.232 |
| EmoBank CNN alone (English only) | 0.286 | 0.322 | 0.251 | 0.480 | 0.444 |
| SB1 (no EmoBank) | 0.458 | 0.535 | 0.382 | 0.519 | 0.270 |
| SB1 + EmoBank Ridge group | 0.459 | 0.526 | 0.391 | 0.502 | 0.260 |
| **SB1 + EmoBank CNN group** | **0.469** | **0.536** | **0.402** | **0.561** | **0.373** |

- **The CNN transfers real valence signal to English speeches.** Its correlation with the LLM is the same with or without speech length removed (0.49 vs 0.485).
- **English arousal improves most** (SB1 0.270 → 0.373), but part of it is length. CNN arousal correlates 0.59 with log length (max-pooling over longer texts gives higher outputs), the same length habit as the LLM (0.73). After removing length from both, CNN vs LLM is still r = 0.41.
- **The explainable Ridge adds nothing on top of SB1.**
- Probe file: `runs/fasttext/submissions/submission_sb1_plus_emobank_cnn_group.csv` (and `submission_s3_sb1.csv` without EmoBank).

## EmoBank in the provided format + interpretable supervised models (2026-11-29)

**`experiments/emobank_format.py`** converts EmoBank into the same format as `x_train_final.csv`: the same 218 columns in the same order, plus `valence` and `arousal` = (rating − 1)/4 in 0–1, and `split`. Output: `~/Desktop/hackathon/emobank/emobank_formatted.csv`, outside the repo.
- **164 of 214 features recomputed** from the organisers' published formulas. GloVe is left blank: it needs pretrained vectors.
- **Approximated:** the organisers' cue word lists aren't published, so ~43 list-based features use our own lists.
- **Fidelity check** against the organisers' own values on 600 English training speeches: median r = 0.95; 99 of 152 features above 0.9; the 11 below 0.5 are all list-based.
- **EmoBank labels on 0–1:** valence mean 0.49 (sd 0.09), arousal 0.51 (sd 0.07): centred near 0.5 with a narrow spread.

**`experiments/emobank_nn.py`:** models on the 99 high-fidelity features (r ≥ 0.9). Interpretation = permutation importance on EmoBank test plus effect direction; for the additive KAN, its learned per-feature curves.

| model | parameters | EmoBank test V r | A r | transfer: Pearson vs LLM, V / A |
|---|---|---|---|---|
| Ridge | — | 0.486 | 0.357 | 0.359 / 0.421 |
| **MLP 99 → 198 → 198 → 2** | 59.6k | **0.549** | **0.385** | **0.386** / 0.366 |
| KAN 99 → 198 → 2 | 180.6k | 0.549 | 0.336 | 0.371 / 0.420 |
| additive KAN 99 → 2 | 1.8k | 0.513 | 0.358 | 0.373 / 0.370 |

**Do the learned weights make sense?**

**Valence: yes.** All four models agree on direction, and the features are emotional ones:
- `nrc_V_min` (+): *the most negative word* drives valence, which is negativity bias. Additive KAN curve: steep below average, flat above it.
- `nrc_V_mean` (+).
- `nrc_V_max` (+): only *above* average, a threshold effect. A strongly positive word lifts the sentence; a mildly positive one doesn't.
- Negation scope (−); negative high-arousal words (anger/fear, −); extreme negative words (−).
- A few genre artefacts too (punctuation share, non-ASCII characters).

**Arousal: mostly no.** The top features are writing style, reflecting EmoBank's genres (news vs fiction vs blogs), not emotion:
- period density (−), commas (−), quotation marks (−), punctuation share (+), non-ASCII (+);
- length features, where Ridge splits weight between near-duplicate length columns.

Only `nrc_A_max` (+, the most arousing word) is clearly emotional.

**Non-linearity:** helps valence (MLP and wide KAN 0.549 vs Ridge 0.486). The additive KAN keeps most of that (0.513) while staying fully readable.

**Transfer is weaker than our label-free models.** Pearson vs LLM is 0.36–0.39 for valence, against 0.50–0.55 for S3/SB1. The features measure EmoBank-style emotion, and the arousal model learned genre style that parliament doesn't share.

**Scale note:** on EmoBank's own human-rated scale the predictions centre at about 0.50 with spread about 0.05. That's a principled, label-free output scale (from human ratings, not the leaderboard or the LLM), and it resembles the "average about 0.5, narrow spread" family that fitted the leaderboard's arousal probes.

### Update: with GloVe and with all features (2026-11-29)

- **GloVe recomputed:** GloVe 6B 50d (`glove-wiki-gigaword-50.gz`, 69 MB, stored outside the repo in `~/Desktop/hackathon/glove/`) with lowercase letter tokens reproduces the organisers' `glove_mean_*` **exactly for 99.7% of English training speeches**. EmoBank now has all 214 features.
- **KAN corrected** to two hidden layers wider than the input (d → 2d → 2d → 2, densely connected), matching the MLP.

**EmoBank test Pearson (valence / arousal):**

| model | hifi set (149 features incl. 50 GloVe) | all 213 features |
|---|---|---|
| Ridge | 0.540 / 0.403 | 0.553 / 0.473 |
| **MLP d → 2d → 2d → 2** | **0.616** / 0.444 | **0.624 / 0.487** |
| KAN d → 2d → 2d → 2 | 0.613 / 0.410 | 0.604 / 0.462 |
| additive KAN | 0.563 / 0.365 | 0.559 / 0.465 |

**Transfer: Pearson vs LLM labels on the 372,812 test speeches (valence / arousal):**

| model | hifi set | all features |
|---|---|---|
| Ridge | 0.385 / 0.449 | 0.407 / 0.563 |
| MLP | 0.392 / 0.457 | 0.417 / **0.588** |
| KAN | 0.425 / 0.564 | **0.456** / 0.558 |
| additive KAN | 0.404 / 0.496 | 0.370 / 0.577 |
| *for reference: SB1 (label-free)* | *0.549 / 0.646* | |
| *for reference: S3 (label-free)* | *0.503 / 0.562* | |

**What the models learned** (the direction agrees across all 4 models for nearly every top feature):
- **Valence:** `nrc_V_min` (+, the most negative word: negativity bias), `nrc_V_mean` (+), negation scope (−), and **several GloVe dimensions with consistent signs** (24, 25, 31, 37 +; 02, 28 −). That's a valence direction in GloVe space. GloVe adds +0.07 valence in EmoBank (0.549 → 0.616).
- **Arousal, all features:** now mostly expressive cues. Exclamation density / presence / position (+), arousal of the negative words (`ctx_arousal_mean_negative` +), the most arousing words (`nrc_A_q90` +), title-case words (−, names and news-style text are calmer).
- **Arousal, hifi set:** still leans on writing style (full stops −, quotes −, commas −) and length. Ridge's length weights split across near-duplicate columns, and length extrapolates badly from EmoBank's short sentences to long speeches.

**Verdict:** GloVe and the full feature set clearly improve the EmoBank models, and their learned structure is interpretable. Transferred, arousal reaches S3's level (Pearson 0.56–0.59) but stays below SB1 (0.646), and valence stays below both. The 'all' set's cue-list features are approximations on the EmoBank side only.

## Distilling SB1 into a word2vec + MLP student (2026-11-29)

`experiments/distill_eval.py`. The teacher is SB1, a fixed formula (equal weight per evidence group: lexicon, word2vec scores, cue words, form, speech types; plus negation correction, evidence weighting and the procedural rule).
- **Student input:** each speech's mean word2vec vector (100-d). One student per language, since the vector spaces are separate.
- **Students:** mlp1 (100 → 200 → 2) and mlp2 (100 → 200 → 200 → 2), trained to reproduce SB1's standardised scores on training speeches.
- **Training note:** both hit the 40-epoch cap while still improving slightly, so longer training would raise fidelity a bit.

**Fidelity to the teacher on test speeches:** mlp1 r = 0.90 (V) / 0.93 (A); mlp2 r = 0.93 / 0.94.

| candidate (CCC vs LLM) | mean | V | A | V Pearson | A Pearson |
|---|---|---|---|---|---|
| SB1 teacher | 0.458 | 0.535 | 0.382 | 0.549 | 0.646 |
| student mlp1 (text only) | 0.456 | 0.527 | 0.385 | 0.536 | 0.649 |
| **teacher + student mlp1** | **0.466** | 0.543 | **0.389** | 0.552 | **0.656** |
| student mlp2 (text only) | 0.457 | 0.535 | 0.379 | 0.544 | 0.642 |
| teacher + student mlp2 | 0.465 | **0.546** | 0.385 | **0.555** | 0.652 |

- **A text-only student matches SB1** (0.457 vs 0.458) from nothing but the speech's mean word2vec vector. So almost everything the handcrafted features say is recoverable from word embeddings, and this student is **the live-demo model**: it scores any typed sentence at SB1's level. Weights: `runs/distill/student_mlp{1,2}_{en,fr}.pt`.
- **Averaging teacher and student adds a little** (+0.008 mean against the LLM). The student smooths some of the teacher's feature-specific noise, as two-view theory predicts. It's small, and the LLM has overstated small valence gains before.
- Probe files: `runs/fasttext/submissions/submission_distill_teacher_plus_student_mlp1.csv` (and `_student_mlp1.csv` for the text-only model).

## VoxPopuli: vocal arousal as a training signal (pilot, 2026-11-29)

`experiments/voxpopuli_eval.py`. VoxPopuli (European Parliament audio + transcripts, CC0): en/fr validation + one train shard each (about 9.6 GB, outside the repo in `~/Desktop/hackathon/voxpopuli/`).
- **Data:** 11,738 segments from 750 speakers (≥ 3 segments each, known speaker ID).
- **Acoustics (numpy):** loudness mean/sd/p90, pitch median/sd (autocorrelation), spectral centroid, speaking rate, each z-scored within speaker. **Vocal arousal** = their equal-weight mean.
- **Text model:** transcript mean word2vec vector → MLP (100 → 200 → 200 → 1), one per language.

**Findings:**
- **The acoustic cues don't agree well within speakers:** level cues (loudness p90 +0.34, mean +0.18, pitch median +0.09) go one way; variability cues (loudness sd −0.23, pitch sd −0.22, rate −0.15) go the other. So the equal-weight index is noisy.
- **Weak but correct-direction relation to transcript cues:** segments with "!" score +0.16 SD, with "?" +0.09 SD (n = 87 and 480).
- **Text predicts vocal arousal only weakly:** held-out-speaker r = 0.21 (en), 0.22 (fr).
- **On competition test speeches** the predicted vocal arousal correlates 0.34 with the LLM's arousal (fr 0.39, en 0.26).

| candidate (vs LLM) | mean | A CCC | A Pearson | A English | A French |
|---|---|---|---|---|---|
| SB1 | 0.458 | 0.382 | 0.646 | 0.270 | 0.502 |
| SB1 + vocal-arousal group | 0.461 | 0.386 | 0.655 | 0.266 | 0.505 |

**Verdict (pilot): a real but weak signal, +0.004 arousal, and no help for English.** Likely limits:
- the crude acoustic index (cues pull in opposite directions; loudness depends on microphone and session, not only the speaker);
- short segments;
- only about 12k training segments.

Possible next steps:
- a vocal-effort index from the coherent level cues only (loudness, pitch level), normalised per session as well as per speaker;
- many more shards (VoxPopuli has 30 English and 13 French training shards).

Expected gains stay small, because text → voice r is about 0.2.
