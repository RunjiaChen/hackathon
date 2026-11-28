# vapred: valence and arousal of parliamentary speeches

Predicts valence and arousal for French and English parliamentary speeches with a non-LLM model. There are no training labels. The LLM labels may be used **for evaluation only**, not for training (see `docs/STRATEGY.md`).

- `docs/DESIGN.md`: requirements, building blocks, model ladder, NRC lexicon notes
- `docs/AGENT_PROMPT.md`: self-contained brief to start a fresh agent on the unsupervised approach
- `docs/BRIEF.md`: **one-page summary**: goals, constraints, data, CCC metric, exploration paths
- `docs/STRATEGY.md`: LLM labels are evaluation-only, so what "training" means here, the Kaggle precedent, the first two leaderboard probes
- `docs/EVALUATION.md`: how scoring, folds and metrics work, and what the score can't tell you
- `eval_data/`: 100 English + 100 French training rows with LLM labels, for inspection
- `../LABELING_NOTES.md`: how the LLM labels were produced

## Layout

```
vapred/            the library
  columns.py       target names, feature families (by column prefix)
  data.py          load prepared parquet (optionally a sample)
  features.py      FeatureSet: ProvidedFeatures, OneHot, TfidfText, FeatureUnion
  models.py        Model: MeanModel, RidgeModel, MLPModel, LGBM
  predictor.py     Predictor (features + model), GroupedPredictor, to_submission
  ensemble.py      MeanEnsemble, StackingEnsemble, cv_combiner
  evaluation.py    Scorer, make_folds, cross_validate
  registry.py      named experiments (p0_*, p1_*)
scripts/
  prepare_data.py  raw CSVs + LLM labels -> data/*.parquet, truth CSVs, folds (run once, on the cluster)
  run_cv.py        cross-validate one experiment -> runs/<name>/oof.csv, runs/leaderboard.csv
  stack.py         score a stack of experiments from their OOF files
  fit_predict.py   fit on all training rows, write runs/<name>/submission.csv + model.joblib
  score.py         score any prediction CSV against any truth CSV
tests/             synthetic-data tests: python -m pytest -q
```

## Workflow

Everything below runs on the cluster (`ssh telecom`, code in `~/hackathon/vapred-repo` or wherever you copy it). Don't run the data steps on the Mac: the training CSV is 2 GB.

**1. One-off setup.** Add the modelling packages from a CPU job; downloads stay off GPU nodes:
```bash
sbatch -p CPU -c 2 --mem=8G -t 30 --wrap "cd ~/hackathon && uv pip install --python .venv/bin/python scikit-learn lightgbm joblib pytest"
```

**2. Prepare the data once**, after the test labelling finishes:
```bash
srun -p CPU -c 4 --mem=48G -t 60 ~/hackathon/.venv/bin/python scripts/prepare_data.py \
  --x-train ~/hackathon/data/x_train_final.csv --labels ~/hackathon/out/labels_train.csv \
  --x-test ~/hackathon/data/x_test_final.csv --test-labels ~/hackathon/out/labels_test.csv --out-dir data
```

**3. Climb the ladder:** quick single-fold runs first.
```bash
python scripts/run_cv.py p0_mean --folds 0
python scripts/run_cv.py p0_ridge --folds 0
python scripts/run_cv.py p0_lgbm --folds 0
python scripts/run_cv.py p1_tfidf_word_ridge --folds 0
column -s, -t runs/leaderboard.csv
```

**4. Full 5-fold runs for the finalists, then stack:**
```bash
python scripts/run_cv.py p0_lgbm
python scripts/run_cv.py p1_tfidf_word_ridge
python scripts/stack.py p0_lgbm p1_tfidf_word_ridge
```

**5. Fit on everything and write a submission:**
```bash
python scripts/fit_predict.py p1_tfidf_word_ridge
```

**Adding a model or feature:**
- Subclass `FeatureSet` or `Model`: implement `fit` and `transform` (or `predict`).
- Add one line to `vapred/registry.py`.
- Run `run_cv.py` with the new name.

## Live demo

```python
from vapred import Predictor
p = Predictor.load("runs/p1_tfidf_word_ridge/model.joblib")
p.predict_texts(["C'est scandaleux !", "I thank my hon. Friend for her kind words."],
                source=["assemblee", "uk_commons"])
```

Only text-only predictors (Phase 1) can score new text. Phase 0 predictors need the organisers' precomputed features, which don't exist for a new sentence, and `predict_texts` says so.
