"""Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import DEFAULT_WEIGHTS, Evaluator, FormulaModel, Model, ccc  # noqa: E402

EVAL = ROOT / "eval_data"


@pytest.fixture(scope="module")
def sample():
    return pd.concat([pd.read_csv(EVAL / f"train_labeled_{l}.csv") for l in ("en", "fr")],
                     ignore_index=True)


# ---------------------------------------------------------------------------------- evaluator
def test_ccc_basics():
    rng = np.random.default_rng(0)
    y = rng.random(2000)
    assert ccc(y, y) == pytest.approx(1.0)
    assert ccc(y, 2 * y.mean() - y) == pytest.approx(-1.0)       # inverted, same mean and sd
    assert ccc(y, np.full_like(y, 0.5)) == 0.0                   # constant
    assert ccc(y, y + 0.3) < 0.7                                  # shift is penalised
    assert ccc(y, 0.5 + 0.3 * (y - 0.5)) < 0.7                    # shrinkage is penalised
    p = rng.random(2000)                                          # matches the textbook formula
    expected = 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)
    assert ccc(y, p) == pytest.approx(expected)


def test_evaluator_report_and_groups():
    y = np.array([[0.1, 0.2], [0.5, 0.4], [0.9, 0.8], [0.3, 0.6]])
    r = Evaluator().evaluate(y, y, groups=["a", "a", "b", "b"])
    assert r.score == pytest.approx(1.0)
    assert list(r.table.index) == ["all", "a", "b"]
    assert r.table.loc["all", "valence_sd_ratio"] == pytest.approx(1.0)
    assert "score (mean CCC)" in str(r)


def test_evaluator_rejects_bad_input():
    y = np.zeros((3, 2))
    with pytest.raises(ValueError):
        Evaluator().evaluate(y, np.zeros((3, 1)))
    with pytest.raises(ValueError):
        Evaluator().evaluate(y, np.array([[0, 0], [np.nan, 0], [0, 0]]))


# -------------------------------------------------------------------------------------- model
def test_base_model_interface():
    m = Model()
    assert m.train(pd.DataFrame()) is m
    with pytest.raises(NotImplementedError):
        m.predict(pd.DataFrame())


def test_formula_columns_exist(sample):
    missing = [c for c in FormulaModel().requires if c not in sample.columns]
    assert not missing


def test_formula_output_range_and_scale(sample):
    m = FormulaModel().train(sample)
    p = m.predict(sample)
    assert p.shape == (len(sample), 2)
    assert np.all((p >= 0) & (p <= 1))
    # on its own training rows the output follows the chosen centre and spread (approximately)
    assert p.mean(axis=0) == pytest.approx([0.5, 0.5], abs=0.03)
    assert p.std(axis=0) == pytest.approx([0.15, 0.15], abs=0.03)


def test_formula_signs(sample):
    """Raising a positive-weight feature raises the score; raising a negative one lowers it."""
    m = FormulaModel().train(sample)
    row = sample.iloc[[0]].copy()
    base = m.predict(row)[0]
    up = row.copy()
    up["nrc_V_fraction_above_060"] += 0.3
    assert m.predict(up)[0, 0] > base[0]
    down = row.copy()
    down["nrc_V_fraction_below_040"] += 0.3
    assert m.predict(down)[0, 0] < base[0]
    loud = row.copy()
    loud["nrc_A_fraction_above_060"] += 0.3
    assert m.predict(loud)[0, 1] > base[1]


def test_formula_needs_train_and_columns(sample):
    with pytest.raises(RuntimeError):
        FormulaModel().predict(sample)
    with pytest.raises(KeyError):
        FormulaModel().train(sample.drop(columns=["nrc_V_mean"]))


def test_formula_single_feature_level0(sample):
    m = FormulaModel({"valence": {"nrc_V_mean": 1}, "arousal": {"nrc_A_mean": 1}}).train(sample)
    p = m.predict(sample)
    # a single feature through the rank transform keeps its order exactly
    from scipy.stats import spearmanr
    assert spearmanr(p[:, 0], sample["nrc_V_mean"]).statistic > 0.99


def test_ties_get_middle_percentile():
    X = pd.DataFrame({"a": [0.0] * 50 + list(np.linspace(1, 2, 50)), "b": np.linspace(0, 1, 100)})
    m = FormulaModel({"valence": {"a": 1}, "arousal": {"b": 1}}).train(X)
    p = m.predict(X)
    assert p[0, 0] == pytest.approx(0.5 + 0.15 * __import__("scipy").stats.norm.ppf(0.25), abs=0.02)


def test_save_load_roundtrip(sample, tmp_path):
    m = FormulaModel().train(sample)
    m.save(tmp_path / "m.json")
    np.testing.assert_allclose(FormulaModel.load(tmp_path / "m.json").predict(sample), m.predict(sample))


def test_contributions(sample):
    m = FormulaModel().train(sample)
    c = m.contributions(sample.iloc[:3], "valence")
    assert list(c.columns) == list(DEFAULT_WEIGHTS["valence"])
