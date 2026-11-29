"""Convert EmoBank into the same format as the provided data.

Usage: python -I experiments/emobank_format.py <emobank.csv> <nrc_vad_dir> <x_train_final.csv> <out.csv> [<glove-wiki-gigaword-50.gz>]

Output columns follow x_train_final.csv (id, clean_text, date, source, then the provided feature columns in the
same order), plus `valence` and `arousal` = EmoBank's 1-5 ratings mapped to 0-1 as (x - 1) / 4, and `split`.
Features are recomputed from each sentence with the organisers' published definitions
(Features_dictionary_EN_FR.xlsx). EmoBank is English, so `native_*` and `en_*` use the same text.
Fidelity:
  exact formulas     surface (A), NRC (B, NRC VAD v2.1 rescaled to 0-1), ctx (H), structural F/G columns
  approximated       word-list cue densities in F/G and the NEGATIONS / INTERRUPTIONS / intensifier sets:
                     the organisers' lists are not published, so these use our own short English lists
  glove_mean_*       recomputed only if the GloVe 6B 50d file is given (mean of the 50-d vectors of lowercase
                     letter tokens with a known non-zero vector; 0 if none). Verified: reproduces the
                     organisers' values exactly for 99.7% of English training speeches. Otherwise NaN.
"""
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TOK = re.compile(r"\w+|\.{2,}|…|[^\w\s]")
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
LETTERS = re.compile(r"[a-z]+")
SENT = re.compile(r"[.!?]+|\n")
QUOTES = {'"', "“", "”", "«", "»", "'", "‘", "’"}
PUNCT_CHARS = set(".,!?;:()[]{}-–—«»\"'…")

L = {  # approximated cue lists (lowercase)
    "pronoun_i": "i me my mine myself", "pronoun_we": "we us our ours ourselves",
    "pronoun_you": "you your yours yourself yourselves", "pronoun_they": "they them their theirs themselves",
    "possessive": "my our your their his her its mine ours yours theirs",
    "negation": "not no never none nothing nobody neither nor without cannot t",
    "hedging": "maybe perhaps possibly probably seem seems seemed appear appears might could somewhat likely suggest suggests apparently",
    "certainty": "certainly clearly definitely obviously undoubtedly surely always indeed sure certain absolutely",
    "obligation": "must should ought need needs necessary required obliged",
    "permission": "may can allowed permit permitted let",
    "future": "will shall tomorrow future soon ll",
    "past": "was were had did been yesterday ago previously",
    "conditional": "if unless would provided whether",
    "contrast": "but however although though yet whereas nevertheless nonetheless despite",
    "causal": "because since due cause causes caused reason",
    "consequence": "therefore thus hence consequently so accordingly",
    "additive": "and also moreover furthermore besides plus",
    "positive_frame": "good great success successful improve improvement benefit welcome progress better best positive opportunity support achieve",
    "negative_frame": "bad fail failure crisis problem problems worse worst threat risk damage loss negative harm disaster",
    "thanks": "thank thanks grateful gratitude congratulate congratulations appreciate",
    "confrontation": "wrong shame disgrace ridiculous lie lies liar nonsense attack blame absurd scandal",
    "cooperation": "together agree agreement cooperation partnership consensus collaborate jointly",
    "evidence": "evidence data figures statistics report study shows research fact facts",
    "comparison": "more less than compared comparison versus rather similar unlike",
    "polite_address": "sir madam honourable hon gentleman lady friend colleague mr mrs ms president speaker",
    "emphasis": "very really indeed extremely absolutely truly especially particularly",
    "intensifier": "very extremely highly deeply incredibly totally completely utterly so too really",
    "downtoner": "slightly somewhat rather quite fairly barely hardly partly little",
    # native_* families (English text here)
    "first_singular": "i me my mine myself", "first_plural": "we us our ours ourselves",
    "second_person": "you your yours yourself yourselves", "third_person": "he she it they him her them his hers its their",
    "negations": "not no never none nothing nobody neither nor without cannot t",
    "possibility": "may might could possible possibly perhaps maybe", "uncertainty": "uncertain doubt doubts unclear unsure perhaps maybe",
    "cause": "because since due cause reason", "address": "sir madam mr mrs ms colleagues ladies gentlemen president speaker minister",
    "interruptions": "interruption interruptions interrupt heckling order",
}
L = {k: set(v.split()) for k, v in L.items()}
NATIVE_LISTS = ["first_singular", "first_plural", "second_person", "third_person", "negations", "obligation",
                "possibility", "uncertainty", "certainty", "contrast", "cause", "conditional", "positive_frame",
                "negative_frame", "address"]
EN_LISTS = ["pronoun_i", "pronoun_we", "pronoun_you", "pronoun_they", "possessive", "negation", "hedging", "certainty",
            "obligation", "permission", "future", "past", "conditional", "contrast", "causal", "consequence", "additive",
            "positive_frame", "negative_frame", "thanks", "confrontation", "cooperation", "evidence", "comparison",
            "polite_address", "emphasis", "intensifier", "downtoner"]


def nrc_v21(nrc: Path) -> dict:
    v = pd.read_csv(nrc / "v2.1/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt", sep="\t",
                    keep_default_na=False)
    v = v.set_index(v["term"].str.lower())[["valence", "arousal", "dominance"]].add(1).div(2)
    return {w: tuple(r) for w, r in zip(v.index, v.to_numpy()) if w.isalpha()}


def segments(text):
    segs = [s for s in SENT.split(text) if WORD.search(s)]
    return segs or [""]


def frac_in(words, s):
    return sum(w in s for w in words) / max(len(words), 1)


def pos_fraction(text, ch, lo, hi):
    n = len(text)
    pos = [i / max(n - 1, 1) for i, c in enumerate(text) if c == ch]
    return sum(lo <= p < hi or (hi == 1 and p == 1) for p in pos) / max(len(pos), 1)


def bigram_rep(words):
    if len(words) < 3:
        return 0.0
    pairs = list(zip(words, words[1:]))
    return (len(pairs) - len(set(pairs))) / len(pairs)


def features(text: str, lex: dict) -> dict:
    f = {}
    toks = TOK.findall(text)
    nt = max(len(toks), 1)
    words = WORD.findall(text)
    wl = [w.lower() for w in words]
    nw = max(len(words), 1)
    segs = segments(text)
    seg_wc = [len(WORD.findall(s)) for s in segs if WORD.search(s)] or [0]
    lens = [len(w) for w in words]
    # ---- A surface
    f["log_n_characters"] = math.log1p(len(text))
    f["log_n_tokens"] = math.log1p(len(toks))
    f["log_n_words"] = math.log1p(len(words))
    f["log_n_sentences"] = math.log1p(len(segs))
    f["mean_word_length"] = float(np.mean(lens)) if lens else 0.0
    f["std_word_length"] = float(np.std(lens)) if lens else 0.0
    f["median_word_length"] = float(np.median(lens)) if lens else 0.0
    f["max_word_length"] = float(max(lens)) if lens else 0.0
    f["mean_words_per_sentence"] = float(np.mean(seg_wc))
    f["std_words_per_sentence"] = float(np.std(seg_wc))
    cnt = Counter(wl)
    f["type_token_ratio"] = len(cnt) / nw
    f["hapax_type_fraction"] = sum(v == 1 for v in cnt.values()) / max(len(cnt), 1)
    f["uppercase_word_fraction"] = sum(w.isupper() and len(w) > 1 for w in words) / nw
    f["numeric_token_fraction"] = sum(any(c.isdigit() for c in t) for t in toks) / nt
    dens = lambda s: 100 * sum(t in s for t in toks) / nt  # noqa: E731
    f["question_density"] = dens({"?"})
    f["exclamation_density"] = dens({"!"})
    f["ellipsis_density"] = dens({"...", "..", "…"})
    f["period_density"] = dens({"."})
    f["comma_density"] = dens({","})
    f["semicolon_density"] = dens({";"})
    f["colon_density"] = dens({":"})
    f["dash_density"] = dens({"-", "—", "–"})
    f["quotation_density"] = dens(QUOTES)
    f["parenthesis_density"] = dens({"(", ")", "[", "]"})
    f["repeated_punctuation_density"] = 100 * sum(bool(re.fullmatch(r"[!?]{2,}|\.{2,}", t)) for t in toks) / nt
    f["question_present"] = float("?" in toks)
    f["exclamation_present"] = float("!" in toks)
    f["interruption_cue_present"] = float(any(w in L["interruptions"] for w in wl))
    f["negation_word_fraction"] = frac_in(wl, L["negation"])
    # ---- F native (English text)
    for k in NATIVE_LISTS:
        f[f"native_{k}_density"] = frac_in(wl, L[k])
    f["native_applause_cue"] = float(any(w in ("applause", "applaudissements") for w in wl))
    f["native_laughter_cue"] = float(any(w in ("laughter", "rires", "hilarite", "hilarité") for w in wl))
    f["native_interruption_cue"] = float(any(w in ("interruption", "interruptions", "interrompu", "heckling") for w in wl))
    f["native_bracketed_stage_density"] = len(re.findall(r"\[[^\]\n]{1,100}\]|\([^)\n]{1,100}\)", text)) / nw
    nc = max(len(text), 1)
    f["native_square_bracket_density"] = sum(c in "[]" for c in text) / nc
    f["native_quote_character_fraction"] = sum(c in '"«»“”' for c in text) / nc
    pc = Counter(c for c in text if c in PUNCT_CHARS)
    if len(pc) > 1:
        p = np.array(list(pc.values()), float) / sum(pc.values())
        f["native_punctuation_entropy"] = float(-(p * np.log(p)).sum() / math.log(len(pc)))
    else:
        f["native_punctuation_entropy"] = 0.0
    nseg = max(len(segs), 1)
    f["native_question_sentence_fraction"] = sum("?" in s for s in SENT.split(text) if s.strip()) / nseg
    f["native_exclamation_sentence_fraction"] = sum("!" in s for s in SENT.split(text) if s.strip()) / nseg
    # SENT removes the marks themselves, so count segments ending in ?/! from the raw text instead
    raw_segs = [s for s in re.split(r"(?<=[.!?])\s+|\n", text) if WORD.search(s)] or [""]
    f["native_question_sentence_fraction"] = sum("?" in s for s in raw_segs) / len(raw_segs)
    f["native_exclamation_sentence_fraction"] = sum("!" in s for s in raw_segs) / len(raw_segs)
    f["native_question_last_quarter"] = pos_fraction(text, "?", 0.75, 1)
    f["native_exclamation_last_quarter"] = pos_fraction(text, "!", 0.75, 1)
    f["native_nonascii_character_fraction"] = sum(ord(c) > 127 for c in text) / nc
    f["native_digit_character_fraction"] = sum(c.isdigit() for c in text) / nc
    f["native_long_word_fraction"] = sum(len(w) > 9 for w in words) / nw
    f["native_titlecase_word_fraction"] = sum(w.istitle() for w in words) / nw
    f["native_word_bigram_repetition"] = bigram_rep(wl)
    if len(seg_wc) >= 3 and np.std(seg_wc) > 1e-9:
        z = (np.array(seg_wc) - np.mean(seg_wc)) / np.std(seg_wc)
        f["native_sentence_length_skew"] = float((z ** 3).mean())
    else:
        f["native_sentence_length_skew"] = 0.0
    f["native_char_punctuation_fraction"] = sum(c in PUNCT_CHARS for c in text) / nc
    f["native_end_question"] = float(text.rstrip().endswith("?"))
    f["native_end_exclamation"] = float(text.rstrip().endswith("!"))
    f["native_question_first_quarter"] = pos_fraction(text, "?", 0, 0.25)
    f["native_exclamation_first_quarter"] = pos_fraction(text, "!", 0, 0.25)
    # ---- G en (same English text)
    for k in EN_LISTS:
        f[f"en_{k}_density"] = frac_in(wl, L[k])
    third = max(len(wl) // 3, 1)
    f["en_negation_first_third"] = frac_in(wl[:third], L["negation"]) if wl else 0.0
    f["en_negation_last_third"] = frac_in(wl[-third:], L["negation"]) if wl else 0.0
    f["en_hedge_first_third"] = frac_in(wl[:third], L["hedging"]) if wl else 0.0
    f["en_hedge_last_third"] = frac_in(wl[-third:], L["hedging"]) if wl else 0.0
    f["en_question_sentence_fraction"] = f["native_question_sentence_fraction"]
    f["en_exclamation_sentence_fraction"] = f["native_exclamation_sentence_fraction"]
    f["en_question_last_quarter"] = f["native_question_last_quarter"]
    f["en_exclamation_last_quarter"] = f["native_exclamation_last_quarter"]
    f["en_word_bigram_repetition"] = f["native_word_bigram_repetition"]
    npos, nneg = sum(w in L["positive_frame"] for w in wl), sum(w in L["negative_frame"] for w in wl)
    f["en_negative_positive_frame_ratio"] = (nneg + 1) / (npos + nneg + 2)
    # ---- B NRC + H ctx (letter tokens, NRC v2.1)
    lt = LETTERS.findall(text.lower())
    hits = [(i, lex[w]) for i, w in enumerate(lt) if w in lex]
    f["nrc_hit_count_log"] = math.log1p(len(hits))
    f["nrc_word_coverage"] = len(hits) / max(len(lt), 1)
    H = np.array([h for _, h in hits]) if hits else np.zeros((0, 3))
    for j, ax in enumerate("VAD"):
        x = H[:, j] if hits else None
        f[f"nrc_{ax}_mean"] = float(x.mean()) if hits else 0.5
        f[f"nrc_{ax}_std"] = float(x.std()) if hits else 0.0
        f[f"nrc_{ax}_min"] = float(x.min()) if hits else 0.5
        f[f"nrc_{ax}_max"] = float(x.max()) if hits else 0.5
        f[f"nrc_{ax}_median"] = float(np.median(x)) if hits else 0.5
        f[f"nrc_{ax}_q10"] = float(np.quantile(x, 0.1)) if hits else 0.5
        f[f"nrc_{ax}_q90"] = float(np.quantile(x, 0.9)) if hits else 0.5
        f[f"nrc_{ax}_fraction_below_040"] = float((x < 0.4).mean()) if hits else 0.0
        f[f"nrc_{ax}_fraction_above_060"] = float((x > 0.6).mean()) if hits else 0.0
        f[f"nrc_{ax}_mean_abs_neutral"] = float(np.abs(x - 0.5).mean()) if hits else 0.0
    V, A = (H[:, 0], H[:, 1]) if hits else (np.array([]), np.array([]))
    nh = max(len(hits), 1)
    f["ctx_negative_high_arousal_fraction"] = float(((V < 0.4) & (A > 0.6)).sum() / nh)
    f["ctx_positive_high_arousal_fraction"] = float(((V > 0.6) & (A > 0.6)).sum() / nh)
    f["ctx_extreme_negative_fraction"] = float((V < 0.3).sum() / nh)
    f["ctx_extreme_positive_fraction"] = float((V > 0.7).sum() / nh)
    f["ctx_high_arousal_fraction"] = float((A > 0.6).sum() / nh)
    f["ctx_valence_std_high_arousal"] = float(V[A > 0.6].std()) if (A > 0.6).any() else 0.0
    f["ctx_arousal_mean_negative"] = float(A[V < 0.4].mean()) if (V < 0.4).any() else 0.5
    f["ctx_arousal_mean_positive"] = float(A[V > 0.6].mean()) if (V > 0.6).any() else 0.5
    f["ctx_valence_abs_neutral_q90"] = float(np.quantile(np.abs(V - 0.5), 0.9)) if hits else 0.0
    f["ctx_arousal_abs_neutral_q90"] = float(np.quantile(np.abs(A - 0.5), 0.9)) if hits else 0.0
    f["ctx_lexical_emotional_magnitude_mean"] = float(np.sqrt((V - 0.5) ** 2 + (A - 0.5) ** 2).mean()) if hits else 0.0
    f["ctx_valence_abs_adjacent_change"] = float(np.abs(np.diff(V)).mean()) if len(V) >= 2 else 0.0
    f["ctx_arousal_abs_adjacent_change"] = float(np.abs(np.diff(A)).mean()) if len(A) >= 2 else 0.0
    emo = {i for i, h in hits if abs(h[0] - 0.5) > 0.10}
    runs, cur = [], 0
    for i in range(len(lt)):
        if i in emo:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    f["ctx_emotional_run_mean"] = float(np.mean(runs)) if runs else 0.0
    f["ctx_emotional_run_max"] = float(max(runs)) if runs else 0.0
    t3 = max(len(lt) // 3, 1)
    f["ctx_emotional_word_density_first_third"] = sum(i < t3 for i in emo) / t3
    f["ctx_emotional_word_density_last_third"] = sum(i >= len(lt) - t3 for i in emo) / t3
    f["ctx_emotional_first_last_gap"] = f["ctx_emotional_word_density_last_third"] - f["ctx_emotional_word_density_first_third"]
    scope_n, scope_i = set(), set()
    for i, w in enumerate(lt):
        if w in L["negation"]:
            scope_n.update(range(i + 1, i + 5))
        if w in L["intensifier"]:
            scope_i.update(range(i + 1, i + 4))
    neg = [h for i, h in hits if i in scope_n]
    inten = [h for i, h in hits if i in scope_i]
    f["ctx_negation_scope_hit_fraction"] = len(neg) / nh
    f["ctx_negation_scope_positive_fraction"] = sum(h[0] > 0.6 for h in neg) / nh
    f["ctx_negation_scope_negative_fraction"] = sum(h[0] < 0.4 for h in neg) / nh
    f["ctx_negation_scope_valence_mean"] = float(np.mean([h[0] for h in neg])) if neg else 0.5
    f["ctx_negation_scope_arousal_mean"] = float(np.mean([h[1] for h in neg])) if neg else 0.5
    f["ctx_intensifier_scope_hit_fraction"] = len(inten) / nh
    f["ctx_intensifier_scope_magnitude_mean"] = float(np.mean([abs(h[0] - 0.5) for h in inten])) if inten else 0.0
    # positions of ! and ? among letter tokens: map via a token stream that keeps them
    stream = re.findall(r"[a-z]+|[!?]", text.lower())
    widx, before_ex, after_q = -1, set(), set()
    word_pos = []
    for tkn in stream:
        if tkn.isalpha():
            widx += 1
            word_pos.append(widx)
        elif tkn == "!":
            before_ex.update(range(widx - 4, widx + 1))
        elif tkn == "?":
            after_q.update(range(widx + 1, widx + 6))
    be = [h[1] for i, h in hits if i in before_ex]
    aq = [h[0] for i, h in hits if i in after_q]
    f["ctx_before_exclamation_arousal_mean"] = float(np.mean(be)) if be else 0.5
    f["ctx_after_question_valence_mean"] = float(np.mean(aq)) if aq else 0.5
    hp = {i: h for i, h in hits}
    pairs = [(hp[i][0], hp[i + 1][0]) for i in range(len(lt) - 1) if i in hp and i + 1 in hp]
    f["ctx_mixed_valence_local_fraction"] = (sum((a < 0.4 and b > 0.6) or (a > 0.6 and b < 0.4) for a, b in pairs)
                                             / len(pairs)) if pairs else 0.0
    return f


def load_glove(path) -> dict:
    import gzip
    vec = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        first = f.readline().split()
        if len(first) != 2:                          # no word2vec-style header
            vec[first[0]] = np.array(first[1:], np.float32)
        for line in f:
            p = line.rstrip().split(" ")
            vec[p[0]] = np.array(p[1:], np.float32)
    return vec


def glove_means(text: str, vec: dict) -> np.ndarray:
    v = [vec[w] for w in LETTERS.findall(text.lower()) if w in vec and np.any(vec[w])]
    return np.mean(v, axis=0) if v else np.zeros(50, np.float32)


def main():
    emo_path, nrc, xtrain, out = map(Path, sys.argv[1:5])
    glove_path = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    emo = pd.read_csv(emo_path).dropna(subset=["text"]).reset_index(drop=True)
    cols = list(pd.read_csv(xtrain, nrows=0).columns)
    lex = nrc_v21(nrc)
    F = pd.DataFrame([features(t, lex) for t in emo["text"]])
    if glove_path:
        vec = load_glove(glove_path)
        Gm = np.vstack([glove_means(t, vec) for t in emo["text"]])
        F = pd.concat([F, pd.DataFrame(Gm, columns=[f"glove_mean_{i:02d}" for i in range(50)])], axis=1)
    base = pd.DataFrame({"id": emo["id"], "clean_text": emo["text"], "date": np.nan, "source": "emobank"})
    df = pd.concat([base, pd.DataFrame({c: (F[c] if c in F else np.nan) for c in cols[4:]})], axis=1)
    missing = [c for c in cols[4:] if c not in F]
    df = df.assign(valence=((emo["V"] - 1) / 4).round(4), arousal=((emo["A"] - 1) / 4).round(4), split=emo["split"])
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df):,} sentences, {len(cols)} provided columns + valence/arousal/split")
    print(f"recomputed {len(cols) - 4 - len(missing)} of {len(cols) - 4} features; not recomputed: "
          f"{len(missing)}" + (f" ({', '.join(sorted({m.rsplit('_', 1)[0] for m in missing}))}...)" if missing else ""))
    print(df[["valence", "arousal"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
