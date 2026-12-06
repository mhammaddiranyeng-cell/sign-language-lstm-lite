"""sign-language-lstm-lite: MediaPipe landmark sequences -> LSTM gesture classifier.

The package root only imports NumPy code, so landmark capture and preprocessing
work on devices without PyTorch. Model code lives in ``signlstm.model``,
``signlstm.train``, ``signlstm.infer`` and ``signlstm.export``.
"""
from .preprocess import FEATURE_DIM, to_features
from .synthetic import LABELS, generate_sequence, make_dataset

__all__ = ["FEATURE_DIM", "LABELS", "generate_sequence", "make_dataset", "to_features"]
__version__ = "0.1.0"
