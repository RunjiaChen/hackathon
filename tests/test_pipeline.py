"""Tests on a small synthetic dataset shaped like the real one. Run: python -m pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vapred import (LGBM, FeatureUnion, GroupedPredictor, MeanEnsemble, MeanModel,  # noqa: E402
                    OneHot, Predictor, ProvidedFeatures, RidgeModel, Scorer, StackingEnsemble,
                    TfidfText, cross_validate, cv_combiner, family_columns, make_folds)
from vapred.columns import language  # noqa: E402

SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
WORDS = {"good": 0.8, "great": 0.9, "bad": 0.2, "awful": 0.1, "the": 0.5, "bill": 0.5,
         "outrage": 0.15, "thanks": 0.75}


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    vocab = list(WORDS)
    dups = ["Très bien !"] * 40 + ["Hear, hear!"] * 25 + ["Défavorable."] * 20   # ~6% duplicates
    texts = [" ".join(rng.choice(vocab, size=rng.integers(1, 12))) + rng.choice(["", " !"])
             for _ in range(n - len(dups))] + dups
    rng.shuffle(texts)
    df = pd.DataFrame({"id": np.arange(n), "clean_text": texts, "date": "2000-01-01",
                       "source": rng.choice(SOURCES, size=n)})
    v = np.array([np.mean([WORDS.get(w, 0.6) for w in t.split()]) for t in texts])
    df["log_n_words"] = np.log1p(df["clean_text"].str.split().str.len())
    df["exclamation_density"] = df["clean_text"].str.count("!") / 10
    df["nrc_V_mean"] = v + rng.normal(0, 0.05, n)
    df["nrc_A_mean"] = rng.random(n)
    df["ctx_extreme_negative_fraction"] = (v < 0.3).astype(float)
    df["en_thanks_density"] = df["clean_text"].str.count("thanks") / 10
    df["native_applause_cue"] = 0.0
    for j in range(3):
        df[f"glove_mean_{j:02d}"] = rng.normal(size=n)
    df.loc[::50, "nrc_A_mean"] = np.nan                    # missing values happen
    df["valence"] = np.clip(v + rng.normal(0, 0.03, n), 0, 1)
    df["arousal"] = np.clip(0.2 + 0.5 * df["exclamation_density"] * 10 + rng.normal(0, 0.03, n), 0, 1)
    df["lang"] = df["source"].map(language)
    df["n_words"] = df["clean_text"].str.split().str.len()
    df["fold"] = make_folds(df, k=5, seed=0)
    return df


@pytest.fixture(scope="module")
def df():
    return synthetic()


def ridge_all():
    return Predictor(FeatureUnion([ProvidedFeatures(), OneHot("source")]), RidgeModel(1.0), "ridge")


# ----------------------------------------------------------------------------------- columns
def test_family_columns(df):
    assert family_columns(df.columns, ["nrc"]) == ["nrc_V_mean", "nrc_A_mean"]
    surface = family_columns(df.columns, ["surface"])
    assert surface == ["log_n_words", "exclamation_density"]       # meta/derived columns excluded
    with pytest.raises(ValueError):
        family_columns(df.columns, ["tfidf"])


# ----------------------------------------------------------------------------------- scorer
def test_scorer_perfect_and_long_names(df):
    truth = df[["id", "valence", "arousal", "source", "n_words"]]
    pred = df[["id", "valence", "arousal"]].rename(columns={
        "valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"})
    r = Scorer().score(pred, truth)
    assert r.score == pytest.approx(1.0)
    assert set(r.by_group) == {"source", "length"}
    assert r.by_group["source"]["n"].sum() == len(df)


def test_scorer_known_value_and_missing():
    truth = pd.DataFrame({"id": [1, 2, 3, 4], "valence": [0.0, 1.0, 0.5, 0.5],
                          "arousal": [0.5] * 4})
    pred = pd.DataFrame({"id": [1, 2, 3], "valence": [0.1, 0.9, 0.5], "arousal": [0.5, 0.5, 0.8]})
    r = Scorer().score(pred, truth)
    assert r.n == 3 and r.n_missing == 1
    assert r.overall["valence"]["rmse"] == pytest.approx(np.sqrt((0.01 + 0.01 + 0) / 3))
    y, p = np.array([0.0, 1.0, 0.5]), np.array([0.1, 0.9, 0.5])
    expected_v = 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)
    assert r.overall["valence"]["ccc"] == pytest.approx(expected_v)
    assert r.overall["arousal"]["ccc"] == pytest.approx(0.0)      # truth constant -> cov 0
    assert r.score == pytest.approx((abs(expected_v) + 0.0) / 2)        # default normalisation: |CCC|
    from vapred.evaluation import ccc_norm
    assert ccc_norm(y, p, 'shift') == pytest.approx((expected_v + 1) / 2)
    inv = 2 * p.mean() - p                                            # same mean and sd, inverted order
    assert ccc_norm(y, inv, 'abs') == pytest.approx(abs(expected_v)) and ccc_norm(y, inv, 'clip') == 0.0


def test_ccc_penalises_shift_and_scale():
    from vapred.evaluation import ccc
    rng = np.random.default_rng(0)
    y = rng.random(1000)
    assert ccc(y, y) == pytest.approx(1.0)
    assert ccc(y, y + 0.3) < 0.7                    # same correlation, shifted
    assert ccc(y, 0.5 + 0.3 * (y - 0.5)) < 0.7      # same correlation, shrunk toward the mean
    assert ccc(y, np.full_like(y, 0.5)) == 0.0


def test_scorer_rejects_bad_predictions():
    truth = pd.DataFrame({"id": [1, 2], "valence": [0.1, 0.2], "arousal": [0.1, 0.2]})
    with pytest.raises(ValueError, match="duplicate"):
        Scorer().score(pd.DataFrame({"id": [1, 1], "valence": [0, 0], "arousal": [0, 0]}), truth)
    with pytest.raises(ValueError, match="NaN"):
        Scorer().score(pd.DataFrame({"id": [1, 2], "valence": [0, np.nan], "arousal": [0, 0]}), truth)


def test_scorer_reads_csv_files(df, tmp_path):
    df[["id", "valence", "arousal"]].to_csv(tmp_path / "p.csv", index=False)
    df[["id", "valence", "arousal"]].to_csv(tmp_path / "t.csv", index=False)
    assert Scorer().score(tmp_path / "p.csv", tmp_path / "t.csv").score == pytest.approx(1)


# ------------------------------------------------------------------------------------ folds
def test_folds_keep_identical_texts_together(df):
    assert df.groupby("clean_text")["fold"].nunique().max() == 1
    assert set(df["fold"]) == set(range(5))
    pd.testing.assert_series_equal(make_folds(df), df["fold"])     # deterministic


# ------------------------------------------------------------------------------- predictors
def test_predictor_beats_mean_and_clips(df):
    mean = cross_validate(lambda: Predictor(OneHot(), MeanModel()), df, verbose=False)
    ridge = cross_validate(ridge_all, df, verbose=False)
    truth = df[["id", "valence", "arousal"]]
    s_mean, s_ridge = Scorer().score(mean, truth).score, Scorer().score(ridge, truth).score
    assert s_mean < 0.05 and s_ridge > 0.6
    assert len(ridge) == len(df) and ridge["id"].is_unique
    assert ridge[["valence", "arousal"]].min().min() >= 0
    assert ridge[["valence", "arousal"]].max().max() <= 1


def test_grouped_tfidf_lgbm_run(df):
    for factory in [
        lambda: GroupedPredictor(FeatureUnion([ProvidedFeatures(), OneHot()]), RidgeModel(), by="lang"),
        lambda: Predictor(FeatureUnion([TfidfText("word", (1, 2), min_df=1), OneHot()]), RidgeModel()),
        lambda: Predictor(ProvidedFeatures(standardise=False), LGBM(n_estimators=30, num_leaves=7)),
    ]:
        oof = cross_validate(factory, df, folds=[0], verbose=False)
        assert len(oof) == (df["fold"] == 0).sum()


def test_text_only_predictor_demo(df):
    p = Predictor(FeatureUnion([TfidfText("word", (1, 1), min_df=1), OneHot()]), RidgeModel(0.1)).fit(df)
    out = p.predict_texts(["great great thanks", "awful outrage"], source="uk_commons")
    assert out.loc[0, "valence"] > out.loc[1, "valence"]
    with pytest.raises(RuntimeError, match="precomputed"):
        ridge_all().fit(df).predict_texts(["hello"])


def test_save_load_roundtrip(df, tmp_path):
    p = ridge_all().fit(df)
    p.save(tmp_path / "m.joblib")
    q = Predictor.load(tmp_path / "m.joblib")
    np.testing.assert_allclose(p.predict_array(df), q.predict_array(df))


# -------------------------------------------------------------------------------- ensembles
def test_mean_and_stacking_ensembles(df):
    tfidf = lambda: Predictor(FeatureUnion([TfidfText("word", (1, 1), min_df=1), OneHot()]), RidgeModel())
    truth = df[["id", "valence", "arousal", "fold"]]
    oofs = [cross_validate(f, df, verbose=False) for f in (ridge_all, tfidf)]
    singles = [Scorer().score(o, truth).score for o in oofs]
    stacked = Scorer().score(cv_combiner(oofs, truth), truth).score
    assert stacked >= max(singles) - 0.01

    ens = StackingEnsemble([ridge_all(), tfidf()]).fit_combiner(oofs, truth).fit(df)
    assert ens.predict(df).shape == (len(df), 3)
    assert ens.weights().shape == (4, 2)
    avg = MeanEnsemble([ridge_all(), tfidf()]).fit(df).predict_array(df)
    assert avg.shape == (len(df), 2)


# ----------------------------------------------------------------------------- scripts e2e
def test_scripts_end_to_end(df, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    df.to_parquet(data / "train.parquet", index=False)
    df.drop(columns=["valence", "arousal", "fold"]).to_parquet(data / "test.parquet", index=False)
    df[["id", "valence", "arousal", "source", "n_words", "fold"]].to_csv(data / "train_truth.csv", index=False)
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=tmp_path, check=True,
                                    capture_output=True, text=True).stdout
    s = ROOT / "scripts"
    for name in ["p0_mean", "p0_ridge"]:
        run(s / "run_cv.py", name, "--data", "data/train.parquet")
    assert "stack" in run(s / "stack.py", "p0_mean", "p0_ridge", "--truth", "data/train_truth.csv")
    run(s / "fit_predict.py", "p0_ridge", "--train", "data/train.parquet", "--test", "data/test.parquet")
    sub = pd.read_csv(tmp_path / "runs/p0_ridge/submission.csv")
    assert list(sub.columns) == ["id", "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
    assert "score" in run(s / "score.py", "runs/p0_ridge/oof.csv", "data/train_truth.csv")
    lb = pd.read_csv(tmp_path / "runs/leaderboard.csv")
    assert len(lb) == 3
