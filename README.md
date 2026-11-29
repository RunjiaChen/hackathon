# vapred: valence and arousal of parliamentary speeches

Predicts per-speech **valence** (negative 0 … positive 1) and **arousal** (calm 0 … heated 1) for French (`assemblee`, `senat`) and English (`uk_commons`, `us_congress`) parliamentary speeches. The model uses no training labels: it combines the organisers' provided features, text patterns, and word scores from self-trained word2vec vectors mapped to the NRC VAD lexicon.

## Run

```bash
pip install -r requirements.txt
python -I scripts/infer.py vapred/data/x_test_final.csv --output predictions.csv
```

`scripts/infer.py <input.csv>` trains the best model on the training CSV and writes predictions for `<input.csv>`, which must be in the provided format, in the submission format (`id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`).
- Training rows are read with `pd.read_csv(train, nrows=num_row, usecols=...)`; `--num-row` defaults to all rows.
- With all rows the output reproduces the best leaderboard submission exactly (valence 0.44, arousal 0.44), in about 3 minutes.
- The training CSV is sorted by source, so a small `--num-row` gives a one-chamber model (the script warns).

Options: `--train` (default `vapred/data/x_train_final.csv`), `--num-row`, `--input-num-row`, `--output`, `--w2v` (default `runs/w2v`), `--nrc` (default `~/Desktop/hackathon/nrc_vad`).

### Files needed (not in git)
| what | default location |
|---|---|
| organisers' CSVs (`x_train_final.csv`, `x_test_final.csv`) | `vapred/data/` |
| word2vec checkpoints `w2v_en.model`, `w2v_fr.model` (gensim, trained on training speeches only) | `runs/w2v/` |
| NRC VAD lexicon: v2.1 (English) and v1 (French translations), from saifmohammad.com | `~/Desktop/hackathon/nrc_vad/v2.1/…`, `…/v1/…` |

To retrain the word2vec vectors instead of using the checkpoints: `WordEmbedding.train_vectors(train["clean_text"], train["source"], load_nrc(nrc_dir))`. A fresh training run gives slightly different vectors, so predictions won't match the checkpoints bit for bit.

## Model classes

All share the `Model` interface: `train(X) -> self` (never sees labels) and `predict(X) -> (n, 2)` in [0, 1]. `X` is a DataFrame in the provided format; each model's `featurize(X)` adds the text features it needs from `clean_text`.

| type | class | what it is |
|---|---|---|
| 1 handcrafted | `HandcraftedModel` | evidence-weighted formula over provided columns (negation-corrected NRC, ctx, cue words, punctuation) plus speech types (tribute, approval, protest, procedural) and a short-exclamation flag; procedural lines get valence 0.5 |
| 2 embedding | `EmbeddingModel(WordEmbedding)` | word2vec vectors per language, mapped to NRC word ratings by Ridge; speech score = mean word score |
| 3 ensemble | `EnsembleModel([HandcraftedModel(), EmbeddingModel(...)], weighting="feature")` | **the best model** (used by `infer.py`): one formula over all features, each weighted ±1. `weighting="group"` gives each evidence group equal weight instead |
| 4 distilled | `DistilledModel(teacher, WordEmbedding)` | per-language MLP on the mean word2vec vector, trained to reproduce a teacher; text-only, so `predict_text([...])` works in a live demo |

Every formula model standardises each input with its training mean/sd, takes the weighted average, converts it to a percentile among training speeches, and maps that to centre 0.5, spread 0.15.

```python
from vapred import WordEmbedding, HandcraftedModel, EmbeddingModel, EnsembleModel, DistilledModel
emb = WordEmbedding.load("runs/w2v", "~/Desktop/hackathon/nrc_vad")
best = EnsembleModel([HandcraftedModel(), EmbeddingModel(emb)]).train(X_train)
pred = best.predict(X_test)
demo = DistilledModel(best, emb).train(X_train)
demo.predict_text(["C'est scandaleux !"], source="assemblee")
```

## Code

```
scripts/infer.py        run the best model on a file
vapred/model.py         Model interface; FormulaModel, NegationFormulaModel, EvidenceFormulaModel; build_weights
vapred/handcrafted.py   HandcraftedModel and its evidence groups
vapred/embedding.py     WordEmbedding (word2vec + NRC mapping), EmbeddingModel
vapred/ensemble.py      EnsembleModel
vapred/distilled.py     DistilledModel
vapred/text_features.py speech-type patterns, short-exclamation flag
vapred/lexicon.py       NRC loading, tokenizer
vapred/evaluator.py     CCC (the competition metric) with per-group diagnostics
```

The research history (experiments, documentation, tests) is on the `runjia` branch.
