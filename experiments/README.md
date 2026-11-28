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
