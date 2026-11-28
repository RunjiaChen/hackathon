"""vapred: predict valence and arousal of parliamentary speeches from LLM pseudo-labels."""
from .columns import SUBMISSION_NAMES, TARGETS, family_columns
from .ensemble import MeanEnsemble, StackingEnsemble, cv_combiner
from .evaluation import Scorer, ScoreReport, cross_validate, make_folds
from .features import FeatureSet, FeatureUnion, OneHot, ProvidedFeatures, TfidfText
from .models import LGBM, LGBMModel, MeanModel, MLPModel, Model, PerTarget, RidgeModel
from .predictor import GroupedPredictor, Predictor, to_submission
