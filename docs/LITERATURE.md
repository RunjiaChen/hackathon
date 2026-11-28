# Literature: scoring valence/arousal with little or no supervision

Compiled 2026-11-28. Every paper below was checked against a source this session, except where marked.

## Why read these
- **Borrow validated choices instead of rediscovering them:** negation and intensifier rules, aggregation, seed-word lexicons.
- **Know what's achievable:** e.g. whether arousal can be read from transcripts at all.
- **Defend the design in the demo:** "this follows method X, which beat Y on parliamentary text".

## A. Emotion in parliamentary speech (most relevant)

| paper | what it does | what it means for us |
|---|---|---|
| Rheault, Beelen, Cochrane & Hirst (2016), *Measuring Emotion in Parliamentary Debates with Automated Textual Analysis*, PLOS ONE. [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5179059/) | Builds a **domain-specific polarity lexicon** for a century of UK Hansard from word embeddings and a handful of positive/negative **seed words**. Embedding-induced lexicons beat general-purpose ones (NRC, SentiWordNet), but are sensitive to the choice of seeds and corpus size | A recipe for a *parliamentary* valence lexicon that rates tone, not topic. Phase 1 candidate (needs raw text + self-trained embeddings) |
| Cochrane, Rheault, Godbout, Whyte, Wong & Borwein (2022), *The Automatic Analysis of Emotion in Political Speech Based on Transcripts*, Political Communication 39(1). [preprint](https://ccochrane.github.io/assets/AutomaticAnalysis-POLCOM-asSubmitted.pdf) | Canadian Question Time videos coded by humans for valence and arousal, compared with text-based measures. **Transcripts capture valence, but not arousal**; embedding-based dictionaries again did best | Explains our weak English arousal: much of arousal is in voice and face, which transcripts drop. Expect a low arousal ceiling from text; don't over-invest in arousal tweaks |

## B. Lexicon-only scoring: when it works

| paper | what it does | what it means for us |
|---|---|---|
| Teodorescu & Mohammad (2023), *Evaluating Emotion Arcs Across Languages*, Findings of EMNLP. [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.271) · [arXiv](https://arxiv.org/abs/2306.02213) | 18 datasets, 9 languages. Lexicon-only methods are **poor per individual text but highly accurate when aggregating hundreds of instances**. **Machine-translated English lexicons** still give usable results in other languages | Per-speech CCC from lexicons will be modest; averaging over chunks or many words helps. Supports using a translated lexicon for French |
| Mohammad (2018), *Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words*, ACL. *(Not re-checked this session.)* | The NRC VAD lexicon: best–worst scaling, reliability per dimension | Know the lexicon's scale (0–1, neutral 0.5) and that arousal/dominance ratings are less reliable than valence |

## C. Learning VAD directions from seeds or a lexicon (little supervision)

| paper | what it does | what it means for us |
|---|---|---|
| Rothe, Ebert & Schütze (2016), *Ultradense Word Embeddings by Orthogonal Transformation* (**Densifier**), NAACL. [ACL Anthology](https://aclanthology.org/N16-1091/) | Learns an **orthogonal** rotation of an embedding space that concentrates lexicon properties (sentiment, concreteness, ...) into a few coordinates, supervised only by a word lexicon. State of the art for lexicon creation at the time | Exactly the "three orthogonal VAD directions" idea, supervised by NRC word scores. Needs word-level vectors (self-trained word2vec/GloVe) |
| An, Kwak & Ahn (2018), *SemAxis*, ACL. [ACL Anthology](https://aclanthology.org/P18-1228) · [arXiv](https://arxiv.org/abs/1806.05521) | An axis = the difference between two pole word sets (antonyms). Lightweight; beats prior methods at domain-specific sentiment lexicons | The simplest way to define V/A axes from a few seed words per pole; easy to explain |
| Hamilton, Clark, Leskovec & Jurafsky (2016), *Inducing Domain-Specific Sentiment Lexicons from Unlabeled Corpora* (**SentProp**), EMNLP. [arXiv](https://arxiv.org/abs/1606.02820) | Label propagation over a word-embedding graph, starting from ~10 positive and ~10 negative seed words, on an unlabeled domain corpus | Domain lexicon induction with almost no supervision; an alternative to Rheault et al.'s method |
| Buechel, Rücker & Hahn (2020), *Learning and Evaluating Emotion Lexicons for 91 Languages* (**MEmoLon**), ACL. [ACL Anthology](https://aclanthology.org/2020.acl-main.112/) · [data](https://zenodo.org/record/3756607) | VAD (and 5 basic emotions) lexicons for 91 languages, from an English lexicon + word translation + target-language embeddings; evaluated on 26 human datasets in 12 languages | A possible **French VAD lexicon**. **Ask the organisers first:** it isn't the NRC lexicon itself |

## D. Rule-based scoring (no training at all)

| paper | what it does | what it means for us |
|---|---|---|
| Hutto & Gilbert (2014), *VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text*, ICWSM. [AAAI](https://ojs.aaai.org/index.php/ICWSM/article/view/14550) · [code](https://github.com/cjhutto/vaderSentiment) | A lexicon plus five general rules for intensity: negation, intensifiers ("boosters"), punctuation emphasis, capitalisation, contrast ("but"). Rule weights were derived empirically. Competitive with supervised methods on social-media text | A template for our formula: its rules are the natural Phase 1 additions to a lexicon score. The code shows the exact rule weights |

## Takeaways for this project
1. **Valence:** lexicon-based scoring is the right family, and it gets much better with a *domain* lexicon (Rheault et al.; Cochrane et al.). Seed-word methods (SemAxis, SentProp, Densifier) are the low-supervision way to build one.
2. **Arousal from transcripts has a low ceiling** (Cochrane et al.). Our English arousal weakness is expected, not a bug.
3. **Aggregate:** lexicon scores are noisy per text but reliable when averaged (Teodorescu & Mohammad). That fits the "chunks weighted mean" target name.
4. **French:** translated lexicons work reasonably well (Teodorescu & Mohammad; MEmoLon). Using one needs organiser approval.
5. **Rules:** VADER's negation, intensifier and contrast rules are the cheapest validated improvements to a lexicon score.

Dropped after checking: Paltoglou & Thelwall (2013), *Seeing Stars of Valence and Arousal in Blog Posts*, is supervised (SVM classifiers), not lexicon-only.
