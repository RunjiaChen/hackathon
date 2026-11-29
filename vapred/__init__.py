"""vapred: valence and arousal of parliamentary speeches, without training labels.

Model types (all share the `Model` interface: train(X) -> self, predict(X) -> (n, 2) in [0, 1]):
  1. HandcraftedModel  formula over provided columns + text features (speech types, short exclamation)
  2. EmbeddingModel    mean word2vec word score (word vectors mapped to NRC human word ratings)
  3. EnsembleModel     one evidence-weighted formula over the members' groups ('feature' = S3, 'group' = SB1)
  4. DistilledModel    MLP on mean word2vec vectors trained to reproduce a teacher (text-only, demo-able)
"""
from .distilled import DistilledModel
from .embedding import EmbeddingModel, WordEmbedding
from .ensemble import EnsembleModel
from .evaluator import Evaluator, Report, ccc
from .handcrafted import HANDCRAFTED_GROUPS, HandcraftedModel
from .lexicon import LANG, load_nrc, tokenize
from .model import (DEFAULT_WEIGHTS, TARGETS, EvidenceFormulaModel, FormulaModel, Model,
                    NegationFormulaModel, build_weights, negation_weights)
from .text_features import add_text_features, speech_types
