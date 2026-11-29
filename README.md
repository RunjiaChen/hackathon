# vapred: valence and arousal of parliamentary speeches

Predicts per-speech **valence** (negative 0 … positive 1) and **arousal** (calm 0 … heated 1) for French (`assemblee`, `senat`) and English (`uk_commons`, `us_congress`) parliamentary speeches. The model uses no training labels: it combines the organisers' provided features, text patterns, and word scores from self-trained word2vec vectors mapped to the NRC VAD lexicon.

## Run

```bash
pip install -r requirements.txt
python -I scripts/infer.py vapred/data/x_test_final.csv --output predictions.csv
python -I scripts/infer.py vapred/data/x_test_final.csv --num-row 10000 --labels eval_data/y_test.csv   # with CCC
```

**`scripts/infer.py <input.csv>` only does inference.** It loads the fitted best model from `runs/best_model.pkl` and predicts.
- The input is read with `pd.read_csv(input, nrows=num_row, usecols=...)`; `--num-row` defaults to all rows.
- Output is in the submission format: `id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`.
- `--labels` optionally prints CCC against a labels file (id + the two target columns).
- Speed: all 372,812 test speeches in about 1 minute. The output is identical to the best leaderboard submission (valence 0.44, arousal 0.44).

**`scripts/fit.py` is run once, to create `runs/best_model.pkl`** (41 MB, about 2 minutes). It reads the training CSV with `pd.read_csv(train, nrows=num_row, usecols=...)` (default: all rows), measures the formula's statistics (no labels are used), and pickles the whole fitted model: statistics, word2vec vectors and word-score tables. So inference needs neither the NRC lexicon nor the word2vec folder.

### Files (not in git)
| what | location | needed by |
|---|---|---|
| fitted best model | `runs/best_model.pkl` | `infer.py` |
| evaluation labels: the first 10,000 test rows (ids 869896–879895, all `assemblee`), LLM labels in submission format | `eval_data/y_test.csv` | `infer.py --labels` |
| organisers' CSVs (`x_train_final.csv`, `x_test_final.csv`) | `vapred/data/` | both |
| word2vec checkpoints `w2v_en.model`, `w2v_fr.model` (trained on training speeches only) | `runs/w2v/` | `fit.py` |
| NRC VAD lexicon: v2.1 (English) and v1 (French translations), from saifmohammad.com | `~/Desktop/hackathon/nrc_vad/` | `fit.py` |

To retrain the word2vec vectors: `WordEmbedding.train_vectors(train["clean_text"], train["source"], load_nrc(nrc_dir))`. A fresh run gives slightly different vectors.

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
