"""Transfer from EmoBank (human-rated sentences) to the parliamentary speeches.

Usage: python -I experiments/emobank_eval.py <emobank.csv> <data_dir> <nrc_vad_dir> <ft_dir> <w2v_dir> <llm_submission.csv>

EmoBank: 10,062 English sentences rated by humans for valence/arousal/dominance (1-5), CC-BY-SA 4.0.
(a) Explainable model: Ridge per target on features recomputed on EmoBank with the organisers' definitions
    (NRC v2.1 statistics, ctx_* features, punctuation densities, log word count) plus our word2vec scores.
    On the parliament side the organisers' own columns are used for the same features. Each domain is
    standardised with its own statistics.
(b) Two-layer CNN on our (frozen) English word2vec vectors -> V, A. English text only.
Both transferred to the speeches, evaluated standalone and added to SB1 (equal weight per evidence group).
LLM labels: evaluation only.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel  # noqa: E402
from ft_score import TOKEN, load_lexicons  # noqa: E402
from w2v_eval import mapping  # noqa: E402
from short_text_eval import EvidenceModel  # noqa: E402
from group_balance_eval import balanced  # noqa: E402

PUNCT_TOK = re.compile(r"\w+|[^\w\s]")
NEGATION = {"not", "no", "never", "none", "nothing", "neither", "nor", "without", "cannot", "t"}
FEATS = ["nrc_V_mean", "nrc_V_std", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040", "nrc_V_mean_abs_neutral",
         "nrc_A_mean", "nrc_A_std", "nrc_A_fraction_above_060", "nrc_A_fraction_below_040", "nrc_A_mean_abs_neutral",
         "nrc_D_mean", "nrc_hit_count_log", "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction",
         "ctx_high_arousal_fraction", "ctx_lexical_emotional_magnitude_mean", "ctx_negation_scope_hit_fraction",
         "ctx_negation_scope_valence_mean", "exclamation_density", "question_density", "ellipsis_density",
         "log_n_words", "w2v_V", "w2v_A"]
SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
EN = ("uk_commons", "us_congress")


def nrc_v21(nrc: Path) -> dict:
    v2 = pd.read_csv(nrc / "v2.1/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt", sep="\t",
                     keep_default_na=False)
    v2 = v2.set_index(v2["term"].str.lower())[["valence", "arousal", "dominance"]].add(1).div(2)
    return {w: tuple(r) for w, r in zip(v2.index, v2.to_numpy()) if w.isalpha()}


def recompute(text: str, lex: dict, w2v: dict) -> list:
    """Organisers' feature definitions, recomputed on one text."""
    toks_all = PUNCT_TOK.findall(text)
    n_tok = max(len(toks_all), 1)
    words = TOKEN.findall(text.lower())
    neg_mark = set()
    for i, w in enumerate(words):
        if w in NEGATION:
            neg_mark.update(range(i + 1, i + 5))
    hits = [(i, lex[w]) for i, w in enumerate(words) if w in lex]
    if hits:
        H = np.array([h for _, h in hits])
        V, A, Dm = H[:, 0], H[:, 1], H[:, 2]
        negV = [h[0] for i, h in hits if i in neg_mark]
        f = [V.mean(), V.std(), (V > 0.6).mean(), (V < 0.4).mean(), np.abs(V - 0.5).mean(),
             A.mean(), A.std(), (A > 0.6).mean(), (A < 0.4).mean(), np.abs(A - 0.5).mean(),
             Dm.mean(), np.log1p(len(hits)), (V > 0.7).mean(), (V < 0.3).mean(), (A > 0.6).mean(),
             np.sqrt((V - 0.5) ** 2 + (A - 0.5) ** 2).mean(), len(negV) / len(hits),
             float(np.mean(negV)) if negV else 0.5]
    else:
        f = [0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0.5]
    f += [100 * sum(t == "!" for t in toks_all) / n_tok, 100 * sum(t == "?" for t in toks_all) / n_tok,
          100 * sum(t in ("...", "..", "…") for t in toks_all) / n_tok, np.log1p(len(words))]
    sc = [w2v[w] for w in words if w in w2v]
    f += [np.mean([s[0] for s in sc]) if sc else 0.5, np.mean([s[1] for s in sc]) if sc else 0.5]
    return f


class CNN(nn.Module):
    def __init__(self, emb: np.ndarray):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=True, padding_idx=0)
        self.c1 = nn.Conv1d(emb.shape[1], 64, 3, padding=1)
        self.c2 = nn.Conv1d(64, 64, 3, padding=1)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(64, 2)

    def forward(self, x):
        h = self.emb(x).transpose(1, 2)
        h = torch.relu(self.c2(torch.relu(self.c1(h))))
        pad = x == 0
        h = h.masked_fill(pad.unsqueeze(1), -1e4).max(dim=2).values
        h = torch.where((~pad).any(dim=1, keepdim=True), h, torch.zeros_like(h))   # empty text -> neutral, not -1e4
        return self.out(self.drop(h))


def encode(texts, vocab, maxlen=400):
    out = np.zeros((len(texts), maxlen), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab[w] for w in TOKEN.findall(str(t).lower()) if w in vocab][:maxlen]
        out[i, :len(ids)] = ids
    return out


def predict(model, X, dev, bs=512):
    model.eval()
    res = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = torch.tensor(X[s:s + bs]).to(dev)
            if (xb != 0).sum() == 0:
                res.append(np.zeros((len(xb), 2), np.float32))
                continue
            res.append(model(xb).cpu().numpy())
    return np.concatenate(res)


def main():
    emo_path, data, nrc, ftdir, w2vdir, llm_path = map(Path, sys.argv[1:7])
    t0 = time.time()
    emo = pd.read_csv(emo_path).dropna(subset=["text"])
    lex = nrc_v21(nrc)
    lexicons = load_lexicons(nrc)
    wv_en = Word2Vec.load(str(w2vdir / "w2v_en.model")).wv
    w2v_tab = mapping(wv_en, lexicons["en"], "en")
    E = pd.DataFrame([recompute(t, lex, w2v_tab) for t in emo["text"]], columns=FEATS, index=emo.index)
    print(f"EmoBank features recomputed ({time.time() - t0:.0f}s); word2vec coverage of EmoBank tokens: "
          f"{np.mean([w in wv_en.key_to_index for t in emo.text for w in TOKEN.findall(t.lower())]):.1%}")
    tr, dv, ts = (emo.split == "train").to_numpy(), (emo.split == "dev").to_numpy(), (emo.split == "test").to_numpy()
    Ez = (E - E[tr].mean()) / E[tr].std().replace(0, 1)

    # ---- (a) explainable Ridge
    ridge = {}
    print("\n(a) Ridge on recomputed features, EmoBank test Pearson:")
    for t in ("V", "A"):
        m = RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(Ez[tr | dv], emo.loc[tr | dv, t])
        r = np.corrcoef(m.predict(Ez[ts]), emo.loc[ts, t])[0, 1]
        coef = pd.Series(m.coef_, index=FEATS)
        print(f"  {t}: r = {r:.3f}; largest weights: " + ", ".join(f"{k} {v:+.3f}" for k, v in coef.reindex(coef.abs().sort_values(ascending=False).index)[:6].items()))
        ridge[t] = m

    # ---- (b) two-layer CNN
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    vocab = {w: i + 1 for i, w in enumerate(wv_en.index_to_key)}
    emb = np.vstack([np.zeros((1, wv_en.vector_size), np.float32), wv_en.vectors.astype(np.float32)])
    Xe = encode(emo["text"], vocab, maxlen=128)
    Y = emo[["V", "A"]].to_numpy(np.float32)
    mu, sd = Y[tr].mean(0), Y[tr].std(0)
    Yz = (Y - mu) / sd
    torch.manual_seed(0)
    cnn = CNN(emb).to(dev)
    opt = torch.optim.Adam([p for p in cnn.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    idx = np.where(tr)[0]
    for epoch in range(40):
        cnn.train()
        np.random.default_rng(epoch).shuffle(idx)
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64]
            loss = ((cnn(torch.tensor(Xe[b]).to(dev)) - torch.tensor(Yz[b]).to(dev)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        dl = float(((predict(cnn, Xe[dv], dev) - Yz[dv]) ** 2).mean())
        if dl < best - 1e-4:
            best, best_state, bad = dl, {k: v.clone() for k, v in cnn.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    cnn.load_state_dict(best_state)
    pt = predict(cnn, Xe[ts], dev)
    print(f"\n(b) two-layer CNN: stopped after {epoch + 1} epochs; EmoBank test Pearson V = "
          f"{np.corrcoef(pt[:, 0], Yz[ts, 0])[0, 1]:.3f}, A = {np.corrcoef(pt[:, 1], Yz[ts, 1])[0, 1]:.3f}")

    # ---- transfer to the speeches
    P = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                   for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text", "exclamation_present"] +
                                        [c for c in FEATS if not c.startswith("w2v")], chunksize=100_000)],
                  ignore_index=True)
    P = P.merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
    ptr = P["split"] == "train"
    Pz = (P[FEATS] - P.loc[ptr, FEATS].mean()) / P.loc[ptr, FEATS].std().replace(0, 1)
    for t in ("V", "A"):
        P[f"emoR_{t}"] = ridge[t].predict(Pz[FEATS]).astype("float32")
    en = P["source"].isin(EN).to_numpy()
    cnn_out = np.zeros((len(P), 2), np.float32)
    Xp = encode(P.loc[en, "clean_text"].fillna(""), vocab, maxlen=400)
    cnn_out[en] = predict(cnn, Xp, dev)
    P["emoC_V"], P["emoC_A"] = cnn_out[:, 0], cnn_out[:, 1]
    for c in ("emoC_V", "emoC_A"):                         # French rows: neutral (training mean of English rows)
        P.loc[~en, c] = P.loc[en & ptr.to_numpy(), c].mean()
    print(f"transfer done ({time.time() - t0:.0f}s)")

    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(P[["id", "split", "w2v_V", "w2v_A", "emoR_V", "emoR_A", "emoC_V", "emoC_A", "nrc_hit_count_log",
                   "exclamation_present"]], on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    trD, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1
    en_te = te["source"].isin(EN).to_numpy()

    def sb1_plus(extra=None):
        w = balanced(False)
        if extra:                        # SB1 groups each sum to 1: a new group = one feature with weight 1
            w["valence"][f"{extra}_V"] = 1.0
            w["arousal"][f"{extra}_A"] = 1.0
        return w

    cands = {
        "EmoBank Ridge alone": ("alone", "emoR"), "EmoBank CNN alone (English only)": ("alone", "emoC"),
        "SB1 (no EmoBank)": ("sb1", None), "SB1 + EmoBank Ridge group": ("sb1", "emoR"),
        "SB1 + EmoBank CNN group": ("sb1", "emoC")}
    rows = []
    for name, (kind, f) in cands.items():
        if kind == "alone":
            p = FormulaModel({"valence": {f"{f}_V": 1.0}, "arousal": {f"{f}_A": 1.0}}).train(trD).predict(te)
        else:
            p = EvidenceModel(sb1_plus(f)).train(trD).predict(te)
            p[proc, 0] = 0.5
        r = Evaluator().evaluate(y, p)
        re_ = Evaluator().evaluate(y[en_te], p[en_te])
        rows.append({"candidate": name, "mean": r.score, "V CCC": r.table.loc["all", "valence_ccc"],
                     "A CCC": r.table.loc["all", "arousal_ccc"], "V CCC English": re_.table.loc["all", "valence_ccc"],
                     "A CCC English": re_.table.loc["all", "arousal_ccc"],
                     "V pearson English": re_.table.loc["all", "valence_pearson"],
                     "A pearson English": re_.table.loc["all", "arousal_pearson"]})
        slug = name.split("(")[0].strip().lower().replace(" ", "_").replace("+", "plus")
        pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                      "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(ftdir / f"submissions/submission_{slug}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(w2vdir / "emobank_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS vs LLM test labels\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
