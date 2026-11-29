"""Distil SB1 (label-free teacher) into a word2vec + MLP student.

Usage: python -I experiments/distill_eval.py <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv> <out_dir>

Teacher: SB1 = equal weight per evidence group (lexicon, word2vec scores, cue words, form, speech types) with
negation correction, evidence weighting and the procedural rule; a fixed formula, no labels.
Student input: the speech's mean word2vec vector (100-d; English and French have separate vector spaces, so
one student per language). Pre-declared students:
  mlp1  100 -> 200 -> 2
  mlp2  100 -> 200 -> 200 -> 2
trained (MSE) to reproduce the teacher's standardised valence/arousal on TRAINING speeches, early stopping on
held-out sittings. Evaluated: fidelity to the teacher on test, student alone, and teacher + student average,
vs LLM test labels (evaluation only). The student is text-only, so it can score typed sentences (demo).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator, FormulaModel  # noqa: E402
from ft_score import LANG, TOKEN  # noqa: E402
from short_text_eval import EvidenceModel  # noqa: E402
from group_balance_eval import balanced  # noqa: E402

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")
torch.manual_seed(0)


def mean_vectors(data, w2vdir):
    wv = {l: Word2Vec.load(str(w2vdir / f"w2v_{l}.model")).wv for l in ("en", "fr")}
    ids, splits, langs, M = [], [], [], []
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
            for i, s, t in zip(c["id"], c["source"], c["clean_text"].fillna("")):
                l = LANG[s]
                v = [wv[l].key_to_index[w] for w in TOKEN.findall(t.lower()) if w in wv[l].key_to_index]
                M.append(wv[l].vectors[v].mean(axis=0) if v else np.zeros(wv[l].vector_size, np.float32))
                ids.append(i); splits.append(split); langs.append(l)
    return pd.DataFrame({"id": ids, "split": splits, "lang": langs}), np.vstack(M).astype(np.float32)


def make(kind, d=100):
    if kind == "mlp1":
        return nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(0.1), nn.Linear(2 * d, 2))
    return nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(0.1), nn.Linear(2 * d, 2 * d), nn.SiLU(),
                         nn.Dropout(0.1), nn.Linear(2 * d, 2))


def train_student(kind, X, Y, held, max_epochs=40, patience=4):
    net = make(kind, X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, Yt = torch.tensor(X[~held]), torch.tensor(Y[~held])
    Xh, Yh = torch.tensor(X[held]), torch.tensor(Y[held])
    best, state, bad = 1e9, None, 0
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 2048):
            b = perm[s:s + 2048]
            loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            hl = ((net(Xh) - Yh) ** 2).mean().item()
        if hl < best - 1e-5:
            best, state, bad = hl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return net, ep + 1, best


def main():
    data, ftdir, w2vdir, llm_path, out = map(Path, sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta, M = mean_vectors(data, w2vdir)
    print(f"mean word2vec vectors: {M.shape} ({time.time() - t0:.0f}s)")

    # ---- teacher: SB1
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                                            chunksize=200_000)], ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"]).merge(extra, on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    D = meta.reset_index().merge(D, on=["id", "split"], validate="1:1").sort_values("index").reset_index(drop=True)
    assert (D["id"].to_numpy() == meta["id"].to_numpy()).all()
    tr, te = (D.split == "train").to_numpy(), (D.split == "test").to_numpy()
    sb1 = EvidenceModel(balanced(False)).train(D[tr])
    teacher = sb1.predict(D)
    teacher[D["type_procedural"].to_numpy() == 1, 0] = 0.5
    ref = pd.read_csv(ftdir / "submissions/submission_s3_sb1.csv").set_index("id").loc[D.loc[te, "id"]]
    print("teacher reproduces submission_s3_sb1.csv:", np.allclose(ref.to_numpy(), teacher[te], atol=1e-6))
    tz_mu, tz_sd = teacher[tr].mean(0), teacher[tr].std(0)
    Tz = ((teacher - tz_mu) / tz_sd).astype(np.float32)

    # ---- students, one per language
    sitting = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                         for c in pd.read_csv(data / f, usecols=["id", "date", "source"], chunksize=200_000)])
    D = D.merge(sitting[["id", "split", "date"]], on=["id", "split"], how="left")
    rng = np.random.default_rng(0)
    key = (D["date"].astype(str) + D["source"]).to_numpy()
    u = np.unique(key[tr])
    held_all = np.isin(key, rng.choice(u, size=len(u) // 10, replace=False)) & tr
    preds = {}
    for kind in ("mlp1", "mlp2"):
        P = np.zeros((len(D), 2), np.float32)
        for l in ("en", "fr"):
            m = (D["lang"] == l).to_numpy()
            idx_tr = np.where(m & tr)[0]
            net, ep, hl = train_student(kind, M[idx_tr], Tz[idx_tr], held_all[idx_tr])
            net.eval()
            with torch.no_grad():
                P[m] = net(torch.tensor(M[m])).numpy()
            torch.save(net.state_dict(), out / f"student_{kind}_{l}.pt")
            print(f"[{kind}/{l}] stopped at epoch {ep}; held-out MSE (teacher z units) {hl:.3f}")
        preds[kind] = P

    y = pd.read_csv(llm_path).set_index("id").loc[D.loc[te, "id"]][
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    rows = []
    Dtr, Dte = D[tr].reset_index(drop=True), D[te].reset_index(drop=True)

    def scaled(P_tr, P_te):
        Xtr = Dtr.assign(sV=P_tr[:, 0], sA=P_tr[:, 1])
        Xte = Dte.assign(sV=P_te[:, 0], sA=P_te[:, 1])
        return FormulaModel({"valence": {"sV": 1.0}, "arousal": {"sA": 1.0}}).train(Xtr).predict(Xte)

    cands = {"SB1 teacher": teacher[te]}
    for kind, P in preds.items():
        print(f"[{kind}] fidelity to teacher on test: r valence {np.corrcoef(P[te, 0], Tz[te, 0])[0, 1]:.3f}, "
              f"arousal {np.corrcoef(P[te, 1], Tz[te, 1])[0, 1]:.3f}")
        cands[f"student {kind}"] = scaled(P[tr], P[te])
        avg_tr, avg_te = (P[tr] + Tz[tr]) / 2, (P[te] + Tz[te]) / 2
        cands[f"teacher + student {kind}"] = scaled(avg_tr, avg_te)
    for name, p in cands.items():
        r = Evaluator().evaluate(y, p, groups=Dte["source"].to_numpy())
        t = r.table
        rows.append({"candidate": name, "mean": r.score, "V CCC": t.loc["all", "valence_ccc"],
                     "V pearson": t.loc["all", "valence_pearson"], "A CCC": t.loc["all", "arousal_ccc"],
                     "A pearson": t.loc["all", "arousal_pearson"],
                     **{f"V {s}": t.loc[s, "valence_ccc"] for s in SOURCES}})
        if name != "SB1 teacher":
            pd.DataFrame({"id": Dte["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                ftdir / f"submissions/submission_distill_{name.replace(' + ', '_plus_').replace(' ', '_')}.csv", index=False)
    res = pd.DataFrame(rows).set_index("candidate")
    res.to_csv(out / "distill_results.csv")
    pd.set_option("display.width", 240)
    print("\nRESULTS vs LLM test labels\n" + res.round(3).to_string())


if __name__ == "__main__":
    main()
