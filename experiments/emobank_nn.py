"""Supervised, interpretable models on EmoBank in the provided format; read off what they learned; transfer.

Usage: python -I experiments/emobank_nn.py <emobank_formatted.csv> <data_dir> <llm_submission.csv> <out_dir> <glove.gz> [hifi|all]

Inputs (feature set argument):
  hifi  recomputed features whose values agree with the organisers' at r >= 0.9 on 600 English training
        speeches (includes the 50 GloVe dimensions, which match exactly)
  all   all 214 provided feature columns (approximated cue-word lists included)
Zero-variance columns dropped; standardised on the EmoBank train split. Targets: valence, arousal in 0-1.
Models (pre-declared):
  ridge        linear reference
  mlp_wide     d -> 2d -> 2d -> 2 (two hidden layers wider than the input), SiLU, dropout, weight decay
  kan_wide     KAN d -> 2d -> 2d -> 2 (two hidden layers wider than the input; every edge a learned 1-D
               function: Gaussian-RBF basis + SiLU base; densely connected)
  kan_additive KAN d -> 2: prediction = sum of one learned curve per feature (a GAM), directly readable
Interpretation: permutation importance on EmoBank test (drop in Pearson when a feature is shuffled) and
direction (mean change in prediction when the feature moves +1 sd); additive-KAN curve shapes.
Transfer: apply to the speeches with the organisers' columns (each domain standardised with its own stats);
CCC / Pearson vs LLM test labels. LLM labels: evaluation only.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator  # noqa: E402
from emobank_format import features as recompute, nrc_v21, load_glove, glove_means  # noqa: E402

torch.manual_seed(0)
DEV = torch.device("cpu")


class KANLayer(nn.Module):
    def __init__(self, d_in, d_out, k=8, lo=-3.0, hi=3.0):
        super().__init__()
        self.register_buffer("c", torch.linspace(lo, hi, k))
        self.h = (hi - lo) / (k - 1)
        self.spline = nn.Linear(d_in * k, d_out, bias=False)
        self.base = nn.Linear(d_in, d_out)
        nn.init.normal_(self.spline.weight, std=0.1 / np.sqrt(d_in * k))

    def basis(self, x):
        return torch.exp(-((x.unsqueeze(-1) - self.c) / self.h) ** 2)          # (B, d_in, k)

    def forward(self, x):
        return self.spline(self.basis(x).flatten(1)) + self.base(nn.functional.silu(x))


class KAN(nn.Module):
    def __init__(self, dims):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate(zip(dims, dims[1:])):
            if i > 0:
                layers.append(nn.LayerNorm(a))
            layers.append(KANLayer(a, b))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.clamp(-3, 3))


def mlp(d):
    return nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(0.2), nn.Linear(2 * d, 2 * d), nn.SiLU(),
                         nn.Dropout(0.2), nn.Linear(2 * d, 2))


def fit(model, Xtr, Ytr, Xdv, Ydv, wd=1e-4, lr=1e-3, max_epochs=300, patience=20):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    Xtr, Ytr, Xdv, Ydv = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xtr, Ytr, Xdv, Ydv))
    best, state, bad = 1e9, None, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for s in range(0, len(Xtr), 128):
            b = perm[s:s + 128]
            loss = ((model(Xtr[b]) - Ytr[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            dl = ((model(Xdv) - Ydv) ** 2).mean().item()
        if dl < best - 1e-5:
            best, state, bad = dl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model, ep + 1


def torch_predict(model):
    def f(X):
        model.eval()
        with torch.no_grad():
            return model(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy()
    return f


def importance(pred, X, Y, names, rng):
    base = pred(X)
    r0 = [np.corrcoef(base[:, j], Y[:, j])[0, 1] for j in range(2)]
    imp, direction = np.zeros((len(names), 2)), np.zeros((len(names), 2))
    for i in range(len(names)):
        Xp = X.copy()
        Xp[:, i] = rng.permutation(Xp[:, i])
        p = pred(Xp)
        imp[i] = [r0[j] - np.corrcoef(p[:, j], Y[:, j])[0, 1] for j in range(2)]
        Xs = X.copy()
        Xs[:, i] += 1.0
        direction[i] = (pred(Xs) - base).mean(axis=0)
    return r0, imp, direction


def main():
    emo_path, data, llm_path, out, glove_path = map(Path, sys.argv[1:6])
    fset = sys.argv[6] if len(sys.argv) > 6 else "hifi"
    out = out / fset
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    E = pd.read_csv(emo_path)
    feat_all = [c for c in E.columns[4:] if c not in ("valence", "arousal", "split") and E[c].notna().all()]

    # fidelity: recomputed vs organisers' values on 600 English training speeches
    rows = []
    for c in pd.read_csv(data / "x_train_final.csv", chunksize=50_000):
        rows.append(c[c.source.isin(["uk_commons", "us_congress"])].head(300))
        if sum(len(r) for r in rows) >= 600:
            break
    S = pd.concat(rows).head(600)
    lex = nrc_v21(Path.home() / "Desktop/hackathon/nrc_vad")
    R = pd.DataFrame([recompute(t, lex) for t in S.clean_text.fillna("")])
    vec = load_glove(glove_path)
    R = pd.concat([R, pd.DataFrame(np.vstack([glove_means(t, vec) for t in S.clean_text.fillna("")]),
                                   columns=[f"glove_mean_{i:02d}" for i in range(50)])], axis=1)
    fid = {c: np.corrcoef(R[c], S[c])[0, 1] for c in feat_all if R[c].std() > 0 and S[c].std() > 0}
    keep = (lambda c: fid.get(c, 0) >= 0.9) if fset == "hifi" else (lambda c: True)
    feats = [c for c in feat_all if keep(c) and E.loc[E.split == "train", c].std() > 0]
    print(f"feature set '{fset}': {len(feats)} of {len(feat_all)} recomputed features used "
          f"(GloVe dims included: {sum(c.startswith('glove') for c in feats)})")

    tr, dv, ts = [(E.split == s).to_numpy() for s in ("train", "dev", "test")]
    mu, sd = E.loc[tr, feats].mean(), E.loc[tr, feats].std().replace(0, 1)
    X = ((E[feats] - mu) / sd).clip(-5, 5).to_numpy(np.float32)
    Y = E[["valence", "arousal"]].to_numpy(np.float32)
    ym, ys = Y[tr].mean(0), Y[tr].std(0)
    Yz = (Y - ym) / ys

    models = {}
    rid = [RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(X[tr | dv], Yz[tr | dv, j]) for j in range(2)]
    models["ridge"] = lambda A: np.column_stack([m.predict(A) for m in rid])
    d = len(feats)
    for name, net, wd in (("mlp_wide", mlp(d), 1e-3), ("kan_wide", KAN([d, 2 * d, 2 * d, 2]), 1e-4),
                          ("kan_additive", KAN([d, 2]), 1e-4)):
        net, ep = fit(net, X[tr], Yz[tr], X[dv], Yz[dv], wd=wd)
        models[name] = torch_predict(net)
        if name == "kan_additive":
            kan_add = net
        print(f"{name}: {sum(p.numel() for p in net.parameters()):,} parameters, stopped at epoch {ep}")

    rng = np.random.default_rng(0)
    perf, tables = {}, {}
    for name, pred in models.items():
        r0, imp, direc = importance(pred, X[ts], Yz[ts], feats, rng)
        perf[name] = r0
        tables[name] = pd.DataFrame({"V importance": imp[:, 0], "V direction": direc[:, 0],
                                     "A importance": imp[:, 1], "A direction": direc[:, 1]}, index=feats)
    print("\nEmoBank TEST Pearson (in-domain):")
    for n, r in perf.items():
        print(f"  {n:13s} valence {r[0]:.3f}  arousal {r[1]:.3f}")

    pd.set_option("display.width", 220)
    for t, col in (("valence", "V"), ("arousal", "A")):
        agg = pd.concat({n: tab[f"{col} importance"] for n, tab in tables.items()}, axis=1)
        sign = pd.concat({n: np.sign(tab[f"{col} direction"]) for n, tab in tables.items()}, axis=1)
        top = agg.mean(axis=1).sort_values(ascending=False).head(12).index
        show = agg.loc[top].round(3)
        show["direction (+/-) by model: ridge mlp kanW kanA"] = [
            " ".join("+" if s > 0 else "-" for s in sign.loc[f]) for f in top]
        print(f"\n=== {t}: top features by mean permutation importance (drop in test Pearson)\n" + show.to_string())
    # additive KAN curve shapes for its most important features
    print("\nadditive KAN: learned curve per feature (prediction change in SDs of the target, from -2 to +2 SD of the feature)")
    grid = np.linspace(-2, 2, 9, dtype=np.float32)
    for t, j in (("valence", 0), ("arousal", 1)):
        top = tables["kan_additive"][f"{'V' if j == 0 else 'A'} importance"].sort_values(ascending=False).head(6).index
        for f in top:
            Xg = np.zeros((len(grid), d), np.float32)
            Xg[:, feats.index(f)] = grid
            curve = models["kan_additive"](Xg)[:, j]
            curve -= curve[4]
            shape = "rising" if np.all(np.diff(curve) >= -0.02) else "falling" if np.all(np.diff(curve) <= 0.02) else "non-monotone"
            print(f"  [{t}] {f:42s} {shape:12s} " + " ".join(f"{v:+.2f}" for v in curve))
    for n, tab in tables.items():
        tab.to_csv(out / f"emobank_{n}_importance.csv")

    # ---- transfer to the speeches (organisers' columns, per-domain standardisation)
    P = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                   for c in pd.read_csv(data / f, usecols=["id", "source"] + feats, chunksize=200_000)], ignore_index=True)
    ptr = (P.split == "train").to_numpy()
    Xp = ((P[feats] - P.loc[ptr, feats].mean()) / P.loc[ptr, feats].std().replace(0, 1)).clip(-5, 5).to_numpy(np.float32)
    te = (P.split == "test").to_numpy()
    llm = pd.read_csv(llm_path).set_index("id").loc[P.loc[te, "id"]]
    y = llm[["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    print("\nTRANSFER to the test speeches (vs LLM labels):")
    for name, pred in models.items():
        p_z = pred(Xp[te])
        p_nat = np.clip(p_z * ys + ym, 0, 1)                      # on EmoBank's human 0-1 scale
        r = Evaluator().evaluate(y, p_nat, groups=P.loc[te, "source"].to_numpy())
        tt = r.table
        print(f"  {name:13s} Pearson V {tt.loc['all', 'valence_pearson']:.3f} A {tt.loc['all', 'arousal_pearson']:.3f} | "
              f"CCC on EmoBank's own scale V {tt.loc['all', 'valence_ccc']:.3f} A {tt.loc['all', 'arousal_ccc']:.3f} | "
              f"predicted mean V {p_nat[:, 0].mean():.3f} sd {p_nat[:, 0].std():.3f}, A {p_nat[:, 1].mean():.3f} sd {p_nat[:, 1].std():.3f}")
        pd.DataFrame({"id": P.loc[te, "id"].to_numpy(), "valence_chunks_weighted_mean": p_nat[:, 0],
                      "arousal_chunks_weighted_mean": p_nat[:, 1]}).to_csv(out / f"submission_emobank_{name}.csv", index=False)
        ptrain = pred(Xp[ptr])
        pd.DataFrame({"id": P.loc[ptr, "id"].to_numpy(), f"{name}_V": ptrain[:, 0], f"{name}_A": ptrain[:, 1]}).to_parquet(
            out / f"emobank_{name}_train_scores.parquet", index=False)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
