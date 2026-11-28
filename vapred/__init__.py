"""vapred: valence and arousal of parliamentary speeches, without training labels."""
from .evaluator import Evaluator, Report, ccc
from .model import (DEFAULT_WEIGHTS, TARGETS, FormulaModel, Model, NegationFormulaModel,
                    negation_weights)
