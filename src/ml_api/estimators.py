"""Custom scikit-learn estimators used in the model pipeline.

They live in the package, not in the training script, because a saved model
is a pickle: loading it imports these classes by their module path, so the
API must be able to import them without the training code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted


class ClippedRegressor(RegressorMixin, BaseEstimator):
    """Wrap a regressor so it never predicts outside the targets it was fit on.

    ``fit`` records the smallest and largest training target; ``predict``
    clips the wrapped model's output to that range. For California Housing it
    stops two kinds of impossible answer:

    * a negative or near-zero house value for an unusual low-income input,
      since a boosted ensemble adds up many corrections and is not bounded
      by the targets it learned from;
    * a value above the dataset's $500,001 cap. Every label at the top is
      exactly the cap, so a prediction above it cannot match any label the
      model is scored against, and clipping it can only lower the error.

    Clipping changes nothing for predictions already inside the range, so
    the model's ordering of block groups and most of its metrics are the
    same as the wrapped model's.
    """

    def __init__(self, estimator: Any) -> None:
        # scikit-learn convention: store constructor arguments unchanged so
        # get_params/clone (used by cross-validation) can rebuild the object.
        self.estimator = estimator

    def fit(self, X: Any, y: Any) -> ClippedRegressor:
        """Fit a clone of ``estimator`` and remember the target range."""
        target = np.asarray(y, dtype=float)
        if target.size == 0:
            raise ValueError("ClippedRegressor needs at least one target value")
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.y_min_ = float(target.min())
        self.y_max_ = float(target.max())
        if hasattr(self.estimator_, "feature_names_in_"):
            self.feature_names_in_ = self.estimator_.feature_names_in_
        self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Return the wrapped model's predictions, clipped to the target range."""
        check_is_fitted(self, "estimator_")
        return np.clip(self.estimator_.predict(X), self.y_min_, self.y_max_)
