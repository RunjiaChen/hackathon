# vapred: valence and arousal of parliamentary speeches

Predicts valence and arousal for French and English parliamentary speeches with a non-LLM model. There are no training labels; the LLM labels may be used **for evaluation only**.

Current scope: **Phase 0A**, the provided features combined by a fixed formula, with no learning from labels. One model serves both languages.

## Code

```
vapred/model.py      Model (interface), FormulaModel and NegationFormulaModel (Phase 0A)
vapred/evaluator.py  Evaluator: y_true vs y_pred -> mean CCC + diagnostics
tests/               python -m pytest -q
eval_data/           100 English + 100 French training rows with LLM labels (evaluation only)
docs/AGENT_PROMPT.md brief for a fresh agent
```

`docs/BRIEF.md`, `STRATEGY.md`, `DESIGN.md` and `EVALUATION.md` describe the earlier, supervised pipeline. They're kept for their data facts, but their code references are out of date.

### Model

```python
class Model:
    requires: list[str]                 # columns it reads
    def train(self, X) -> Model         # optional; never sees labels
    def predict(self, X) -> np.ndarray  # (n, 2): valence, arousal, each in [0, 1]
```

`FormulaModel(weights, center=(0.5, 0.5), spread=(0.15, 0.15))`:
1. **Standardise** each feature with its training mean and sd, clipped to ±3 sd.
2. **Weighted sum** with hand-set signed weights, one dictionary per target (`DEFAULT_WEIGHTS` in `model.py`).
3. **Output scale:** the sum's percentile among training rows, passed through the normal curve → `center + spread · z`, clipped to [0, 1].

`train(X)` only measures feature means/sds and the distribution of the sum, so pass it the training features. `contributions(X, target)` shows each feature's share of a prediction (for the demo and sign checks). `save` / `load` write JSON.

**About `center` and `spread`:** they set the output's mean and sd, which CCC punishes if wrong. The LLM labels' statistics may not be used, so they're fixed assumptions: neutral = 0.5 (the lexicon's midpoint), sd = 0.15. Change them only on evidence that doesn't come from the LLM labels, such as the leaderboard.

### Evaluator

```python
report = Evaluator().evaluate(y_true, y_pred, groups=source)   # arrays (n, 2), same row order
report.score    # mean CCC over valence and arousal
print(report)   # per target: ccc, pearson, bias, sd_ratio; one row per group
```

Rows of `y_true` and `y_pred` must be in the same order: join by `id` before calling.

## Usage

```python
import pandas as pd
from vapred import FormulaModel, Evaluator

RAW = "../drive-download-20261127T202534Z-1-001/x_train_final.csv"
model = FormulaModel()
X = pd.concat(pd.read_csv(RAW, usecols=model.requires + ["source"], chunksize=200_000))  # ~70 MB, streamed
model.train(X)

ev = pd.concat([pd.read_csv(f"eval_data/train_labeled_{l}.csv") for l in ("en", "fr")])
print(Evaluator().evaluate(ev[["llm_valence", "llm_arousal"]].to_numpy(), model.predict(ev), groups=ev["source"]))
```

## First results (2026-11-28)

Trained on all 869,896 training rows; scored against the LLM labels of the 200 `eval_data` rows. With 200 rows each CCC is roughly ±0.1 noisy, so L1 and L2 are not distinguishable.

| candidate | mean CCC | valence CCC | arousal CCC | arousal Pearson | arousal bias |
|---|---|---|---|---|---|
| 0A-L0 `nrc_V_mean` / `nrc_A_mean` only | 0.195 | 0.281 | 0.108 | 0.174 | +0.18 |
| 0A-L1 default features, weights ±1 | **0.306** | 0.326 | 0.286 | 0.462 | +0.19 |
| 0A-L2 default hand weights | 0.290 | 0.319 | 0.260 | 0.432 | +0.19 |

- Combining features roughly doubles arousal ordering (Pearson 0.17 → 0.46) over the lexicon mean alone.
- **Arousal loses most of its CCC to the mean** (bias +0.19): the formula centres arousal at 0.5, while the LLM's labels average ~0.31. That gap can't be closed from the LLM labels under the rules. Whether the *real* target is centred lower is for the leaderboard to say.
- uk_commons is the weakest source on both targets.

## Negation-aware model (2026-11-28)

`NegationFormulaModel(negation="flip" | "neutral")` is `FormulaModel` with ±1 weights (L1), except that the three lexicon valence features are corrected for negated words. It uses the organisers' `ctx_negation_scope_*` columns: h = share of lexicon-matched words within 4 words after a negation word, and v̄ₙ = their mean valence. Each negated word's valence is re-scored as v → 0.5 − λ(v − 0.5), which changes the speech's mean exactly by −(1 + λ)·h·(v̄ₙ − 0.5):
- **flip** (λ = 1): "not good" counts like "bad";
- **neutral** (λ = 0): "not good" counts as neutral.

The shares of clearly positive and clearly negative words are moved accordingly. Arousal is identical to L1. No labels are used, and both languages are covered: French speeches were translated before these columns were computed.

Trained on `x_train`, predicted on `x_test` (372,812 rows), scored against the LLM's test labels (`vapred/eval_data/submission_llm.csv`):

| model | mean CCC | valence CCC | arousal CCC |
|---|---|---|---|
| L1 (no negation) | 0.287 | 0.342 | 0.231 |
| **N-flip** | **0.306** | **0.382** | 0.231 |
| N-neutral | 0.298 | 0.364 | 0.231 |

- **Flip beats neutral**, and both beat no negation handling.
- The gain is concentrated where negation is common: on test speeches where at least 10% of lexicon words are negated (45,614 rows), valence CCC rises from **0.03 to 0.26**. Speeches without negation are unchanged (0.380 vs 0.379).
- **By source:**
  - French gains most: assemblee 0.332 → 0.391, senat 0.334 → 0.390.
  - English gains less: uk_commons 0.324 → 0.344, us_congress 0.308 → 0.319.
- For valence, the LLM labels tracked the leaderboard closely (L1: 0.342 offline, 0.33 on the leaderboard), so a leaderboard valence of about 0.37 is a reasonable expectation for N-flip. Arousal should stay at L1's 0.32.
