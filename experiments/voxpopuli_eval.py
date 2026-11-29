"""VoxPopuli (European Parliament audio + transcripts, CC0): vocal arousal as a speech-level training signal.

Usage: python -I experiments/voxpopuli_eval.py <voxpopuli_dir> <data_dir> <ft_dir> <w2v_dir> <llm_submission.csv> <out_dir>

1. Vocal arousal per segment, label-free (numpy; audio decoded with ffmpeg). Per 25 ms frame / 10 ms hop:
   loudness (RMS dB) mean, sd, 90th percentile; pitch (autocorrelation F0 on voiced frames) median and sd in
   semitones; spectral centroid (vocal effort); speaking rate (transcript words / second).
   Every feature is z-scored WITHIN SPEAKER (speaker_id), so voice type / habitual loudness does not count.
   vocal_arousal = equal-weight mean of the z-scores.
2. Sanity: correlation of vocal arousal with transcript cues.
3. Text -> vocal arousal: mean word2vec vector of the transcript (our EN / FR models) -> MLP 100->200->200->1,
   one per language; held-out speakers for early stopping.
4. Applied to every competition speech; added as its own group in SB1's arousal. LLM labels: evaluation only.
"""
import io
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from vapred import Evaluator  # noqa: E402
from ft_score import TOKEN  # noqa: E402
from short_text_eval import EvidenceModel  # noqa: E402
from group_balance_eval import balanced  # noqa: E402

SR = 16000
torch.manual_seed(0)


def read_riff(b: bytes):
    """Minimal WAV reader: PCM int16/int32 (format 1) or IEEE float32 (format 3). None if unsupported."""
    import struct
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            fmt = (tag, ch, rate, bits)
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    if fmt is None or data is None:
        return None
    tag, ch, rate, bits = fmt
    if tag == 3 and bits == 32:
        x = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif tag == 1 and bits == 16:
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    elif tag == 1 and bits == 32:
        x = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2 ** 31
    else:
        return None
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(1)
    if rate != SR:
        n = int(len(x) * SR / rate)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def decode(b: bytes) -> np.ndarray:
    if b[:4] == b"RIFF":
        x = read_riff(b)
        if x is not None:
            return x
    p = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                       input=b, capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768


def acoustic(x: np.ndarray) -> dict | None:
    if len(x) < SR:                                     # < 1 s
        return None
    fl, hop = 400, 160
    n = 1 + (len(x) - fl) // hop
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    F = x[idx] * np.hanning(fl)
    rms = np.sqrt((F ** 2).mean(1) + 1e-10)
    db = 20 * np.log10(rms)
    voiced = db > np.percentile(db, 30)                 # louder 70% of frames
    spec = np.abs(np.fft.rfft(F, axis=1))
    freqs = np.fft.rfftfreq(fl, 1 / SR)
    centroid = (spec * freqs).sum(1) / (spec.sum(1) + 1e-10)
    # F0 by autocorrelation on voiced frames, 75-400 Hz
    lo, hi = SR // 400, SR // 75
    f0 = []
    for fr in F[voiced][::2]:
        ac = np.correlate(fr, fr, "full")[fl - 1:]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        k = int(np.argmax(seg))
        if seg[k] / ac[0] > 0.4:                         # clearly periodic
            f0.append(SR / (lo + k))
    if len(f0) < 10:
        return None
    st = 12 * np.log2(np.array(f0) / 100.0)             # semitones re 100 Hz
    return {"loud_mean": db[voiced].mean(), "loud_sd": db[voiced].std(), "loud_p90": np.percentile(db, 90),
            "f0_median": np.median(st), "f0_sd": st.std(), "centroid": np.median(centroid[voiced]),
            "dur": len(x) / SR}


def load_segments(vdir: Path, max_per_file=None):
    rows = []
    for f in sorted(vdir.glob("*.parquet")):
        lang = f.name[:2]
        pf = pq.ParquetFile(f)
        for b in range(pf.num_row_groups):
            t = pf.read_row_group(b).to_pandas()
            for _, r in t.iterrows():
                a = r["audio"]
                feats = acoustic(decode(a["bytes"] if isinstance(a, dict) else a))
                if feats is None:
                    continue
                text = r.get("raw_text") or r.get("normalized_text") or ""
                rows.append({"lang": lang, "file": f.name, "speaker": r.get("speaker_id"), "text": text, **feats})
            if max_per_file and sum(x["file"] == f.name for x in rows) >= max_per_file:
                break
        print(f"  {f.name}: {sum(x['file'] == f.name for x in rows):,} segments", flush=True)
    return pd.DataFrame(rows)


def main():
    vdir, data, ftdir, w2vdir, llm_path, out = map(Path, sys.argv[1:7])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cache = out / "voxpopuli_acoustic.parquet"
    if cache.exists():
        S = pd.read_parquet(cache)
    else:
        S = load_segments(vdir)
        S.to_parquet(cache, index=False)
    S["n_words"] = S["text"].str.split().str.len()
    S["rate"] = S["n_words"] / S["dur"]
    S["speaker"] = S["speaker"].replace({"None": np.nan, "": np.nan})   # unknown speakers cannot be normalised
    print(f"segments decoded: {len(S):,}; with a known speaker: {S.speaker.notna().sum():,}")
    S = S[(S["n_words"] >= 3) & S["speaker"].notna()].reset_index(drop=True)
    print(f"segments with audio features: {len(S):,} ({S.lang.value_counts().to_dict()}); "
          f"{S.speaker.nunique():,} speakers ({time.time() - t0:.0f}s)")

    ac = ["loud_mean", "loud_sd", "loud_p90", "f0_median", "f0_sd", "centroid", "rate"]
    g = S.groupby("speaker")[ac]
    Z = ((S[ac] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0)
    multi = S.groupby("speaker")["speaker"].transform("size") >= 3      # need several segments per speaker
    S["vocal_arousal"] = Z.mean(axis=1)
    S = S[multi].reset_index(drop=True)
    Zs = Z[multi].reset_index(drop=True)
    print(f"segments from speakers with >= 3 segments: {len(S):,}")
    print("internal consistency (correlation of each acoustic cue with the rest): " + ", ".join(
        f"{c} {np.corrcoef(Zs[c], Zs.drop(columns=c).mean(1))[0, 1]:+.2f}" for c in ac))

    # sanity vs transcript cues
    cues = {"exclamation '!'": S.text.str.contains("!"), "question '?'": S.text.str.contains(r"\?"),
            "intensifiers (very/extremely/très/absolument)": S.text.str.lower().str.contains(
                r"\b(very|extremely|absolutely|totally|très|absolument|totalement|vraiment)\b")}
    print("vocal arousal by transcript cue (mean z, cue present vs absent):")
    for k, m in cues.items():
        if m.sum() > 20:
            print(f"  {k:48s} {S.loc[m, 'vocal_arousal'].mean():+.3f} vs {S.loc[~m, 'vocal_arousal'].mean():+.3f} (n={int(m.sum())})")

    # ---- text -> vocal arousal (mean word2vec vector), per language
    wv = {l: Word2Vec.load(str(w2vdir / f"w2v_{l}.model")).wv for l in ("en", "fr")}

    def meanvec(t, l):
        v = [wv[l].key_to_index[w] for w in TOKEN.findall(str(t).lower()) if w in wv[l].key_to_index]
        return wv[l].vectors[v].mean(0) if v else np.zeros(100, np.float32)

    nets = {}
    for l in ("en", "fr"):
        d = S[S.lang == l].reset_index(drop=True)
        X = np.vstack([meanvec(t, l) for t in d.text]).astype(np.float32)
        y = ((d.vocal_arousal - d.vocal_arousal.mean()) / d.vocal_arousal.std()).to_numpy(np.float32)[:, None]
        spk = d.speaker.unique()
        held = d.speaker.isin(np.random.default_rng(0).choice(spk, size=len(spk) // 5, replace=False)).to_numpy()
        net = nn.Sequential(nn.Linear(100, 200), nn.SiLU(), nn.Dropout(0.2), nn.Linear(200, 200), nn.SiLU(),
                            nn.Dropout(0.2), nn.Linear(200, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        Xt, yt, Xh, yh = map(torch.tensor, (X[~held], y[~held], X[held], y[held]))
        best, state, bad = 1e9, None, 0
        for ep in range(200):
            net.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), 256):
                b = perm[s:s + 256]
                loss = ((net(Xt[b]) - yt[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                hl = ((net(Xh) - yh) ** 2).mean().item()
            if hl < best - 1e-4:
                best, state, bad = hl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 10:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            ph = net(Xh).numpy()[:, 0]
        print(f"[{l}] text -> vocal arousal on held-out speakers: r = {np.corrcoef(ph, y[held, 0])[0, 1]:.3f} "
              f"({len(d):,} segments, {int(held.sum()):,} held out)")
        nets[l] = net
        torch.save(net.state_dict(), out / f"vocal_from_text_{l}.pt")

    # ---- apply to competition speeches and add to SB1 arousal
    LANG = {"uk_commons": "en", "us_congress": "en", "assemblee": "fr", "senat": "fr"}
    ids, splits, vals = [], [], []
    for split, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        for c in pd.read_csv(data / f, usecols=["id", "source", "clean_text"], chunksize=100_000):
            for l in ("en", "fr"):
                m = c["source"].map(LANG) == l
                if not m.any():
                    continue
                X = np.vstack([meanvec(t, l) for t in c.loc[m, "clean_text"].fillna("")]).astype(np.float32)
                with torch.no_grad():
                    p = nets[l](torch.tensor(X)).numpy()[:, 0]
                ids += list(c.loc[m, "id"]); splits += [split] * int(m.sum()); vals += list(p)
    V = pd.DataFrame({"id": ids, "split": splits, "vocal_A": np.array(vals, np.float32)})
    V.to_parquet(out / "vocal_arousal_scores.parquet", index=False)

    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    extra = pd.concat([c.assign(split=s) for s, f in (("train", "x_train_final.csv"), ("test", "x_test_final.csv"))
                       for c in pd.read_csv(data / f, usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                                            chunksize=200_000)], ignore_index=True)
    D = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
         .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"])
         .merge(extra, on=["id", "split"]).merge(V, on=["id", "split"]))
    D["short_exclaim"] = ((D["n_words"] <= 6) & (D["exclamation_present"] > 0)).astype("float32")
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
    y = te[["id"]].merge(pd.read_csv(llm_path), on="id", validate="1:1")[
        ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_numpy()
    proc = te["type_procedural"].to_numpy() == 1
    en = te["source"].isin(["uk_commons", "us_congress"]).to_numpy()
    rows = []
    for name, add in (("SB1", False), ("SB1 + vocal-arousal group", True)):
        w = balanced(False)
        if add:
            w["arousal"]["vocal_A"] = 1.0                 # one more group with an equal share
        p = EvidenceModel(w).train(tr).predict(te)
        p[proc, 0] = 0.5
        r, re_ = Evaluator().evaluate(y, p), Evaluator().evaluate(y[en], p[en])
        rows.append({"candidate": name, "mean": r.score, "A CCC": r.table.loc["all", "arousal_ccc"],
                     "A pearson": r.table.loc["all", "arousal_pearson"], "A CCC English": re_.table.loc["all", "arousal_ccc"],
                     "A CCC French": Evaluator().evaluate(y[~en], p[~en]).table.loc["all", "arousal_ccc"],
                     "V CCC": r.table.loc["all", "valence_ccc"]})
        if add:
            pd.DataFrame({"id": te["id"], "valence_chunks_weighted_mean": p[:, 0],
                          "arousal_chunks_weighted_mean": p[:, 1]}).to_csv(
                ftdir / "submissions/submission_sb1_plus_vocal_arousal.csv", index=False)
    te_v = te["vocal_A"].to_numpy()
    print(f"\nvocal-arousal prediction vs LLM arousal on test speeches: Pearson {np.corrcoef(te_v, y[:, 1])[0, 1]:.3f} "
          f"(English {np.corrcoef(te_v[en], y[en, 1])[0, 1]:.3f}, French {np.corrcoef(te_v[~en], y[~en, 1])[0, 1]:.3f})")
    pd.set_option("display.width", 220)
    print("\nRESULTS vs LLM test labels (arousal vs LLM is a weak guide)\n" + pd.DataFrame(rows).set_index("candidate").round(3).to_string())
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
