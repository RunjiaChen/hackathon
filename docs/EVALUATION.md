# Evaluation

## Short answer: yes, the evaluator is "two CSVs in, one score out"

```python
from vapred import Scorer
report = Scorer().score("runs/p0_ridge/oof.csv", "data/train_truth.csv")
print(report.score)       # one number in [0, 1], higher is better
print(report.summary())   # the same number plus breakdowns
```
```bash
python scripts/score.py runs/p0_ridge/oof.csv data/train_truth.csv
```

`Scorer` joins the two files on `id` and computes the metrics. That is the whole evaluator.

Folds are **not** part of scoring. They belong to *making* a prediction file worth scoring. A model's predictions on rows it was trained on are worthless as a score: TF-IDF + Ridge can nearly memorise its training set. So the pipeline has two separate pieces:

| piece | what it does | where |
|---|---|---|
| `Scorer` | file of predictions + file of truth → score and breakdowns | `vapred/evaluation.py` |
| `make_folds` + `cross_validate` | produce predictions for every training row from a model that never saw that row | same file, used by `scripts/run_cv.py` |

## What the score is

**Headline score = mean normalised CCC of valence and arousal; higher is better.** This is the competition metric (confirmed by the organisers, 2026-11-28).

CCC is Lin's concordance correlation coefficient:

  CCC = 2·cov(y, p) / (var(y) + var(p) + (mean(y) − mean(p))²)

It's computed over the whole file, with population variances. It ranges over [−1, 1]. The competition's mapping to 0–1 isn't documented; `Scorer` uses **|CCC|** by default (set `NORMALISATION` in `vapred/evaluation.py` to `"shift"` for (CCC + 1) / 2 or `"clip"` for max(CCC, 0)). All three rank positively correlated predictions the same. They differ for a constant prediction, which scores 0 under abs/clip and 0.5 under shift, and for anti-correlated predictions, which |CCC| rewards as if they were correct. **Check the sign of `ccc` in the report, not just the score.**

**What CCC rewards (this matters a lot):**
- CCC = Pearson correlation × a penalty for **mean shift** and **spread mismatch**. CCC equals Pearson only when the predictions have the same mean and standard deviation as the target.
- So a model that ranks speeches well but predicts everything near 0.5 scores badly. On `eval_data/` (English): raw `nrc_V_mean` has Pearson +0.24 against the LLM but CCC only +0.09, because its sd is 0.046 vs the LLM's 0.167. Rescaled to the LLM's mean and sd, the CCC becomes +0.24.
- Regression fitted by least squares *shrinks* predictions toward the mean (sd = ρ·sd_target), which gives CCC = 2ρ²/(1+ρ²) instead of ρ. **Always rescale predictions to the target's mean and sd**; it's free CCC.
- Without labels, the target's mean and sd are unknown. See `docs/BRIEF.md` for ways to estimate them.

Per target, the report gives:

| metric | why it's there |
|---|---|
| CCC (and `ccc_norm`) | the headline |
| Pearson | the CCC you'd get with perfect mean and sd; the gap between Pearson and CCC is what calibration can win back |
| bias | mean of (prediction − truth); a shift CCC punishes |
| sd_ratio | sd(prediction) / sd(truth); 1 is ideal for CCC, below 1 means predictions are too timid |
| RMSE, MAE, R² | error-based views, kept for reference |

The report also breaks the error down by:
- **source** (assemblee, senat, uk_commons, us_congress): French and English behave differently, and the overall number can hide a model that's good on one language and bad on the other.
- **length bucket** (1–5, 6–15, 16–50, 51–150, 151+ words): the LLM's arousal rises with length, and short interjections are a special case.

These need `source` and `n_words` columns in the truth file. `scripts/prepare_data.py` writes them; with a bare id/valence/arousal file you just get the overall numbers.

Predictions are clipped to [0, 1] before scoring, since the targets can't leave that range.

**Duplicates need no special handling.** Scoring is one row per id, so a text appearing 8,185 times counts 8,185 times, exactly as on the leaderboard.

## The folds

Every training row gets a fold number 0–4, stored in `data/train.parquet` and `data/train_truth.csv`. It's made once, with a fixed seed, so **every model is evaluated on exactly the same splits**. That's what makes scores comparable and stacking possible.

**Rule: identical texts always share a fold.** Measured on 2026-11-28: **0% of test texts appear in the training set**, not even "Très bien !", which is 8,185 test rows; training only has "Très bien." and variants. The organisers clearly split train and test by text. Grouped folds reproduce that. A plain random split would put copies of "Quel est l'avis du Gouvernement ?" (21,190 training rows) on both sides and reward memorisation, which can't help on the real test set.

Within each source, distinct texts are shuffled and dealt round-robin, so each fold has the same source mix. A fold holds about 174k rows. Fold sizes differ slightly because one text with 21k copies has to land in a single fold.

**How folds are used:**
- `run_cv.py <name>`: 5 fits, each leaving one fold out. The left-out predictions stitch into `oof.csv`, one prediction per training row from a model that never saw it. That's the honest score, and the input for stacking.
- `run_cv.py <name> --folds 0`: one fit, scored on fold 0 only (~174k rows). With that many rows, the noise in the score is well under ±0.001, so one fold is enough to compare models while iterating. Run all 5 only for models you'll stack or report.
- `run_cv.py <name> --sample 100000`: same, on ~100k rows, for quick iteration.

## The three numbers that matter, and which file gives each

| question | prediction file | truth file | when |
|---|---|---|---|
| How well does my model copy the LLM on unseen text? | `runs/<name>/oof.csv` | `data/train_truth.csv` | every experiment; **choose models by this** |
| How well does the LLM itself do on the real task? | `out/submission_llm.csv` | leaderboard | once |
| How well does my model do on the real task? | `runs/<name>/submission.csv` | leaderboard | rarely: the leaderboard is the only real truth, but don't tune against it |

`data/test_llm_truth.csv` (the LLM's labels for the test set) can also be used as a truth file. `fit_predict.py` prints that comparison automatically. It's a sanity check that the CV estimate carries over to the test texts, and the final model-vs-LLM comparison. **Never pick models or settings by it.** Once you do, it stops being an honest estimate and becomes a second training set.

## Things the score can't tell you

- **The ceiling is the LLM, not the truth.** A perfect CV score means a perfect copy of the LLM, including its mistakes, such as its length–arousal habit. Only the leaderboard measures against the real targets.
- **The hidden target is a "chunks weighted mean".** The real labels were probably averaged over chunks of each speech; the LLM rated each speech whole. If the leaderboard shows your model is good on short texts and off on long ones, this is the likely reason.
- **The test set has heavy duplicates that training doesn't have.** "Très bien !" alone is 2.2% of test rows and "Défavorable." 0.5%. One prediction for "Très bien !" moves 2.2% of the leaderboard score. Worth eyeballing what your model says for the 20 most frequent test texts.
