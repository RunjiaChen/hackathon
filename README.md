# GloVe valence and arousal evaluation

This pipeline trains a small NumPy MLP on the supplied 50-dimensional
`glove_mean_00` to `glove_mean_49` features. Supervision comes from
`llm_valence` and `llm_arousal` in the labeled English and French files.
It reports validation and held-out Concordance Correlation Coefficient (CCC),
fits a final model on all labeled rows, then writes predictions in the
`y_test_zero.csv` submission template's ID order and target columns.

## Run

Install the dependencies and put the labeled files, test features, and
submission template in the current directory:

```bash
pip install -r requirements.txt
python ccc_glove_pipeline.py
```

By default, the script reads `train_labeled_en.csv`, `train_labeled_fr.csv`,
`x_test_final.csv`, and `y_test_zero.csv`. Results are written to
`output/glove_ccc_multilingual/`.

To train from one language only:

```bash
python ccc_glove_pipeline.py --labels train_labeled_en.csv --output output/glove_ccc_english
```

The held-out scores are estimates from the small labeled sample. The test
submission has no ground-truth labels, so its CCC cannot be computed locally.
The script reports standard CCC in `[-1, 1]` and also includes a linear
`[0, 1]` rescaling for convenient display. Confirm the leaderboard's metric
definition before interpreting the rescaled value as its score.
