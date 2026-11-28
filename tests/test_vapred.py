"""Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import (DEFAULT_WEIGHTS, Evaluator, FormulaModel, Model,  # noqa: E402
                    NegationFormulaModel, ccc, negation_weights)

TRAIN = ROOT / "vapred" / "data" / "x_train_final.csv"     # git-ignored; tests skip without it


@pytest.fixture(scope="module")
def sample():
    if not TRAIN.exists():
        pytest.skip(f"{TRAIN} not present")
    return pd.read_csv(TRAIN, nrows=5000)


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


# ----------------------------------------------------------------------------------- negation
def _neg_row(**kw):
    base = {"nrc_V_mean": 0.6, "nrc_V_fraction_above_060": 0.3, "nrc_V_fraction_below_040": 0.1,
            "ctx_negation_scope_hit_fraction": 0.2, "ctx_negation_scope_valence_mean": 0.8,
            "ctx_negation_scope_positive_fraction": 0.15, "ctx_negation_scope_negative_fraction": 0.02}
    base.update(kw)
    return pd.DataFrame([base])


def test_negation_derive_formula():
    X = _neg_row()
    f = NegationFormulaModel(negation="flip").derive(X).iloc[0]
    n = NegationFormulaModel(negation="neutral").derive(X).iloc[0]
    # flip: mean moves by -2·h·(v̄n-0.5) = -2·0.2·0.3 = -0.12; neutral: half of that
    assert f["nrc_V_mean_neg"] == pytest.approx(0.48)
    assert n["nrc_V_mean_neg"] == pytest.approx(0.54)
    assert f["nrc_V_fraction_above_060_neg"] == pytest.approx(0.3 - 0.15 + 0.02)
    assert f["nrc_V_fraction_below_040_neg"] == pytest.approx(0.1 - 0.02 + 0.15)
    assert n["nrc_V_fraction_above_060_neg"] == pytest.approx(0.15)
    assert n["nrc_V_fraction_below_040_neg"] == pytest.approx(0.08)


def test_negation_no_scope_changes_nothing():
    X = _neg_row(ctx_negation_scope_hit_fraction=0.0, ctx_negation_scope_valence_mean=0.5,
                 ctx_negation_scope_positive_fraction=0.0, ctx_negation_scope_negative_fraction=0.0)
    d = NegationFormulaModel().derive(X).iloc[0]
    assert d["nrc_V_mean_neg"] == pytest.approx(0.6)
    assert d["nrc_V_fraction_above_060_neg"] == pytest.approx(0.3)


def test_negation_model_arousal_matches_l1(sample):
    l1 = FormulaModel({t: {f: float(np.sign(w)) for f, w in ws.items()}
                       for t, ws in DEFAULT_WEIGHTS.items()}).train(sample)
    neg = NegationFormulaModel().train(sample)
    np.testing.assert_allclose(neg.predict(sample)[:, 1], l1.predict(sample)[:, 1])
    assert "nrc_V_mean_neg" in neg.features and "nrc_V_mean_neg" not in neg.requires
    assert set(negation_weights()["arousal"]) == set(DEFAULT_WEIGHTS["arousal"])


def test_negated_positive_lowers_valence(sample):
    m = NegationFormulaModel().train(sample)
    row = sample.iloc[[0]].copy()
    more = row.copy()
    more["ctx_negation_scope_hit_fraction"] += 0.2
    more["ctx_negation_scope_valence_mean"] = 0.85
    more["ctx_negation_scope_positive_fraction"] += 0.2
    assert m.predict(more)[0, 0] < m.predict(row)[0, 0]


def test_negation_save_load(sample, tmp_path):
    m = NegationFormulaModel(negation="neutral").train(sample)
    m.save(tmp_path / "n.json")
    m2 = NegationFormulaModel.load(tmp_path / "n.json")
    assert m2.negation == "neutral"
    np.testing.assert_allclose(m2.predict(sample), m.predict(sample))


# ------------------------------------------------------------------------- evidence shrinkage
def test_evidence_shrinkage_pulls_thin_evidence_to_average(sample):
    plain = NegationFormulaModel().train(sample)
    shrunk = NegationFormulaModel(evidence_k=5.0).train(sample)
    assert "nrc_hit_count_log" in shrunk.requires and "nrc_hit_count_log" not in plain.requires
    n = np.expm1(sample["nrc_hit_count_log"])
    thin = (n <= 2).to_numpy()
    if thin.sum() < 20:
        pytest.skip("too few thin-evidence rows in the sample")
    # rows resting on <= 2 matched words end up closer to the centre than without shrinkage
    d_plain = np.abs(plain.predict(sample)[thin, 0] - 0.5).mean()
    d_shrunk = np.abs(shrunk.predict(sample)[thin, 0] - 0.5).mean()
    assert d_shrunk < d_plain


def test_evidence_shrinkage_save_load(sample, tmp_path):
    m = NegationFormulaModel(evidence_k=5.0).train(sample)
    m.save(tmp_path / "s.json")
    m2 = NegationFormulaModel.load(tmp_path / "s.json")
    assert m2.evidence_k == 5.0
    np.testing.assert_allclose(m2.predict(sample), m.predict(sample))
