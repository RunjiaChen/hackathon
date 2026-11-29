"""Apply the best model (S3) to the Italian speeches; write a sample of predictions.

Usage: python -I experiments/italia_predict.py <x_Italia.csv> <nrc_vad_dir> <ft_dir> <w2v_dir> <out.csv> [n=1000]

S3 = N-flip formula on the organisers' columns + word2vec word scores + speech types + short-text handling,
standardised with the TRAINING speeches' statistics (as for the test set). For Italian:
  - organisers' columns: present in x_Italia.csv (same 214 features)
  - word2vec scores: a word2vec trained on the Italian speeches themselves (unlabelled text, same settings as
    en/fr), mapped to NRC VAD v2.1 through NRC's Italian translations (joined via their English word)
  - speech types: Italian equivalents of the French/English patterns (pre-declared below)
There are no labels for Italian, so the predictions cannot be evaluated here.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from ft_score import TOKEN, WORD_ONLY, load_lexicons  # noqa: E402
from w2v_eval import mapping  # noqa: E402
from short_text_eval import EvidenceModel, best_weights  # noqa: E402

I = re.IGNORECASE
IT_TYPES = {
    "type_tribute": (re.compile(r"\b(omaggio|congratul\w*|condoglianze|cordoglio|commemora\w*|anniversario)", I), None),
    "type_approval": (re.compile(r"\b(bene|bravo|brava|bravi|esatto|giusto|perfetto|ottimo)\b", I), 6),
    "type_protest": (re.compile(r"\b(no|vergogna|falso|scandal\w*|buffon\w*|bugiard\w*|basta|ridicolo)\b", I), 6),
    "type_procedural": (re.compile(r"(ha facolt[aà]|chiedo di parlare|parere (contrario|favorevole)|pongo in votazione"
                                   r"|la seduta [eè]|[eè] approvat|non [eè] approvat|si intende ritirat|passiamo alla votazione)", I), 40),
}


def italian_lexicon(nrc: Path, en_v21: pd.DataFrame) -> pd.DataFrame:
    it = pd.read_csv(nrc / "v1/NRC-VAD-Lexicon/OneFilePerLanguage/Italian-NRC-VAD-Lexicon.txt", sep="\t",
                     keep_default_na=False)
    it = it.rename(columns={"English Word": "en", "Italian Word": "it"})[["en", "it"]]
    it["en"], it["it"] = it["en"].str.lower(), it["it"].str.lower().str.strip()
    it = it[it["it"].str.match(WORD_ONLY)].merge(en_v21, left_on="en", right_index=True)
    return it.groupby("it")[["V", "A"]].mean()


def main():
    src, nrc, ftdir, w2vdir, out = map(Path, sys.argv[1:6])
    n_sample = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
    corpus = w2vdir / "corpus_it.txt"
    model_path = w2vdir / "w2v_it.model"
    rng = np.random.default_rng(0)

    # pass 1: Italian corpus for word2vec + random sample keys
    keys, total = [], 0
    with open(corpus, "w", encoding="utf-8") as g:
        for c in pd.read_csv(src, usecols=["clean_text"], chunksize=100_000):
            for t in c["clean_text"].fillna(""):
                toks = TOKEN.findall(t.lower())
                if toks:
                    g.write(" ".join(toks) + "\n")
            keys.append(rng.random(len(c)))
            total += len(c)
    keys = np.concatenate(keys)
    pick = set(np.argsort(keys)[:n_sample])
    print(f"Italian speeches: {total:,}; sampling {n_sample}", flush=True)

    if model_path.exists():
        w2v = Word2Vec.load(str(model_path))
    else:
        w2v = Word2Vec(corpus_file=str(corpus), vector_size=100, window=5, min_count=5, epochs=5, sg=1,
                       workers=10, seed=0)
        w2v.save(str(model_path))
    corpus.unlink()
    print(f"Italian word2vec vocabulary: {len(w2v.wv.key_to_index):,}", flush=True)
    lex = load_lexicons(nrc)
    lex_it = italian_lexicon(nrc, lex["en"])
    print(f"Italian lexicon words (NRC translations joined to v2.1): {len(lex_it):,}", flush=True)
    table = mapping(w2v.wv, lex_it, "it")

    # pass 2: the sampled rows, all columns
    rows, offset = [], 0
    for c in pd.read_csv(src, chunksize=100_000):
        idx = [i for i in range(len(c)) if offset + i in pick]
        rows.append(c.iloc[idx])
        offset += len(c)
    S = pd.concat(rows, ignore_index=True)
    texts = S["clean_text"].fillna("")
    S["n_words"] = texts.str.split().str.len()
    for col, (pat, max_w) in IT_TYPES.items():
        hit = texts.map(lambda t, p=pat: bool(p.search(t)))
        if max_w:
            hit &= S["n_words"] <= max_w
        S[col] = hit.astype("float32")
    S.loc[S["type_approval"] == 1, "type_protest"] = 0.0
    sc = [[table[w] for w in TOKEN.findall(t.lower()) if w in table] for t in texts]
    S["w2v_V"] = [np.mean([x[0] for x in s]) if s else 0.5 for s in sc]
    S["w2v_A"] = [np.mean([x[1] for x in s]) if s else 0.5 for s in sc]
    S["short_exclaim"] = ((S["n_words"] <= 6) & (S["exclamation_present"] > 0)).astype("float32")

    # S3, trained (feature statistics only) on the training speeches, exactly as for the test set
    T1 = pd.read_parquet(ftdir / "speech_types.parquet")
    T1.loc[T1["type_approval"] == 1, "type_protest"] = 0.0
    tr = (pd.read_parquet(ftdir / "features.parquet").merge(T1, on=["id", "split"])
          .merge(pd.read_parquet(w2vdir / "w2v_features.parquet"), on=["id", "split"]))
    tr = tr[tr.split == "train"]
    extra = pd.concat([c for c in pd.read_csv(ROOT / "vapred/data/x_train_final.csv",
                                              usecols=["id", "nrc_hit_count_log", "exclamation_present"],
                                              chunksize=200_000)])
    tr = tr.merge(extra, on="id")
    tr["short_exclaim"] = ((tr["n_words"] <= 6) & (tr["exclamation_present"] > 0)).astype("float32")
    model = EvidenceModel(best_weights(True)).train(tr)
    p = model.predict(S)
    p[S["type_procedural"].to_numpy() == 1, 0] = 0.5

    res = pd.DataFrame({"original_text": texts, "valence": p[:, 0].round(4), "arousal": p[:, 1].round(4)})
    res.to_csv(out, index=False)
    print(f"wrote {out}: {len(res)} rows")
    print("type flags in sample: " + ", ".join(f"{c[5:]} {S[c].mean():.1%}" for c in IT_TYPES))
    print(f"word2vec coverage (share of sample speeches with >=1 scored word): {np.mean([len(s) > 0 for s in sc]):.1%}")
    print(res[["valence", "arousal"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
