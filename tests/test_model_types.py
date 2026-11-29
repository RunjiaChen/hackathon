"""Tests for the four model types. Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vapred import (DistilledModel, EmbeddingModel, EnsembleModel, HandcraftedModel, Model,  # noqa: E402
                    WordEmbedding, build_weights, speech_types)

TRAIN = ROOT / "vapred" / "data" / "x_train_final.csv"


@pytest.fixture(scope="module")
def real():
    if not TRAIN.exists():
        pytest.skip(f"{TRAIN} not present")
    return pd.read_csv(TRAIN, nrows=5000)


@pytest.fixture(scope="module")
def tiny():
    """Synthetic bilingual corpus with a toy lexicon, enough to train word2vec in seconds."""
    rng = np.random.default_rng(0)
    en = ["good", "great", "bad", "awful", "bill", "house", "minister", "thanks", "shame", "the"]
    fr = ["bon", "excellent", "mauvais", "terrible", "loi", "assemblée", "ministre", "merci", "honte", "le"]
    rows = []
    for i in range(1200):
        src = ["uk_commons", "us_congress", "assemblee", "senat"][i % 4]
        vocab = en if src in ("uk_commons", "us_congress") else fr
        rows.append((i, src, " ".join(rng.choice(vocab, size=rng.integers(3, 12)))))
    df = pd.DataFrame(rows, columns=["id", "source", "clean_text"])
    lex = {"en": pd.DataFrame({"V": [0.8, 0.9, 0.2, 0.1, 0.5, 0.5, 0.5, 0.8, 0.15, 0.5],
                               "A": [0.5, 0.6, 0.5, 0.7, 0.3, 0.3, 0.4, 0.4, 0.7, 0.3]}, index=en),
           "fr": pd.DataFrame({"V": [0.8, 0.9, 0.2, 0.1, 0.5, 0.5, 0.5, 0.8, 0.15, 0.5],
                               "A": [0.5, 0.6, 0.5, 0.7, 0.3, 0.3, 0.4, 0.4, 0.7, 0.3]}, index=fr)}
    emb = WordEmbedding.train_vectors(df["clean_text"], df["source"], lex, vector_size=16, min_count=1,
                                      epochs=10, workers=1)
    return df, emb


# ------------------------------------------------------------------------------ text features
def test_speech_types_patterns():
    texts = pd.Series(["Très bien !", "C'est faux !", "La parole est à M. Dupont.", "I yield back the balance.",
                       "I rise to pay tribute to a great public servant.", "Non, très bien !"])
    src = pd.Series(["assemblee", "senat", "assemblee", "us_congress", "us_congress", "assemblee"])
    T = speech_types(texts, src)
    assert T["type_approval"].tolist() == [1, 0, 0, 0, 0, 1]
    assert T["type_protest"].tolist() == [0, 1, 0, 0, 0, 0]          # approval wins over protest
    assert T["type_procedural"].tolist() == [0, 0, 1, 1, 0, 0]
    assert T["type_tribute"].tolist() == [0, 0, 0, 0, 1, 0]


def test_build_weights_feature_vs_group():
    groups = {"valence": {"a": {"x": 1, "y": -1}, "b": {"z": 1}}, "arousal": {"a": {"x": 1}}}
    assert build_weights(groups, "feature") == {"valence": {"x": 1.0, "y": -1.0, "z": 1.0}, "arousal": {"x": 1.0}}
    g = build_weights(groups, "group")
    assert g["valence"] == {"x": 0.5, "y": -0.5, "z": 1.0}
    with pytest.raises(ValueError):
        build_weights(groups, "other")


# ------------------------------------------------------------------------------ type 1
def test_handcrafted_model(real):
    m = HandcraftedModel().train(real)
    assert isinstance(m, Model)
    p = m.predict(real)
    assert p.shape == (len(real), 2) and np.all((p >= 0) & (p <= 1))
    proc = speech_types(real["clean_text"], real["source"])["type_procedural"].to_numpy() == 1
    assert proc.any() and np.all(p[proc, 0] == 0.5)                 # procedural rule
    assert "w2v_V" not in m.weights()["valence"]                     # handcrafted only


def test_handcrafted_group_weights_sum_to_one_per_group():
    m = HandcraftedModel(weighting="group")
    w = m.weights()
    for t, gs in m.groups.items():
        for g, fs in gs.items():
            assert sum(abs(w[t][f]) for f in fs) == pytest.approx(1.0)


# ------------------------------------------------------------------------------ type 2
def test_embedding_scores_and_model(tiny):
    df, emb = tiny
    assert emb.word_score("good", "en")[0] > emb.word_score("awful", "en")[0]
    S = emb.scores(df["clean_text"], df["source"])
    assert S.shape == (len(df), 2)
    m = EmbeddingModel(emb).train(df)
    p = m.predict(df)
    assert p.shape == (len(df), 2) and np.all((p >= 0) & (p <= 1))
    pos = m.predict(pd.DataFrame({"clean_text": ["good great thanks"], "source": ["uk_commons"]}))
    neg = m.predict(pd.DataFrame({"clean_text": ["awful bad shame"], "source": ["uk_commons"]}))
    assert pos[0, 0] > neg[0, 0]


# ------------------------------------------------------------------------------ type 3
def test_ensemble_groups_and_weights(tiny):
    _, emb = tiny
    ens = EnsembleModel([HandcraftedModel(), EmbeddingModel(emb)], weighting="feature")
    assert ens.weights()["valence"]["w2v_V"] == 1.0
    assert set(ens.groups["valence"]) == {"lexicon", "cue words", "speech types", "word2vec"}
    g = EnsembleModel([HandcraftedModel(), EmbeddingModel(emb)], weighting="group").weights()
    assert g["valence"]["w2v_V"] == 1.0 and g["valence"]["nrc_V_mean_neg"] == pytest.approx(0.2)


def test_ensemble_trains_on_real_rows(real, tiny):
    _, emb = tiny                         # toy vectors: only checks the plumbing on real columns
    ens = EnsembleModel([HandcraftedModel(), EmbeddingModel(emb)]).train(real)
    p = ens.predict(real)
    assert p.shape == (len(real), 2) and np.all((p >= 0) & (p <= 1))


# ------------------------------------------------------------------------------ type 4
def test_distilled_model(tiny, tmp_path):
    df, emb = tiny
    teacher = EmbeddingModel(emb).train(df)
    st = DistilledModel(teacher, emb, hidden=(32,), max_epochs=40, batch_size=64).train(df)
    p = st.predict(df)
    assert p.shape == (len(df), 2) and np.all((p >= 0) & (p <= 1))
    assert np.corrcoef(p[:, 0], teacher.predict(df)[:, 0])[0, 1] > 0.5        # learns the teacher
    one = st.predict_text(["good great thanks", "awful bad shame"], source="uk_commons")
    assert one[0, 0] > one[1, 0]
    st.save(tmp_path / "student.pkl")
    np.testing.assert_allclose(DistilledModel.load(tmp_path / "student.pkl").predict(df), p)
