"""Abstract base class for regression estimators.

Defines the fit/predict lifecycle for models that output continuous
targets, including input validation and fit-state tracking. Concrete
models implement the _fit/_predict pair with their own algorithm.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ...metrics import r2_score
from ..validation.decorators import validate_data, validate_hyperparams
from .estimator import BaseEstimator

if TYPE_CHECKING:
    from typing import Self

    from ..dtypes import FeatureMatrix, RegressionTarget


class Regressor(ABC, BaseEstimator):
    """Abstract base class for all pyml regressors.

    Subclasses implement _fit and _predict with their model-specific
    logic. The public fit/predict methods handle input validation and
    fit-state tracking automatically.
    """

    @abstractmethod
    def _fit(self, X: FeatureMatrix, y: RegressionTarget, /) -> None:
        """Fit the regressor to training data.

        Subclasses implement the model-specific fitting logic here. Inputs
        are already validated by the time this is called.

        The method must not read or write an attribute that ends in an
        underscore while it runs: it works on local values, and stores the
        fitted attributes together as its last step. ``fit`` records
        ``n_features_in_`` and ``is_fitted_`` only after this method returns,
        so a fit that raises leaves the estimator as it was before the call.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : RegressionTarget
            Continuous target values of shape (n_samples,).
        """

    @validate_hyperparams
    @validate_data(fit=True, y="regressor")
    def fit(self, X: FeatureMatrix, y: RegressionTarget, /) -> Self:
        """Validate inputs, fit the regressor, and mark it as fitted.

        ``n_features_in_`` and ``is_fitted_`` are set only when the fit has
        succeeded. If it raises, the estimator keeps the state it had before
        the call.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : RegressionTarget
            Continuous target values of shape (n_samples,).

        Returns
        -------
        Self
            The fitted estimator instance.

        Raises
        ------
        ValueError
            If X is not 2D, y is not 1D, or X or y contains NaN or infinity.
        TypeError
            If X or y is not of floating-point type.
        ShapeMismatchError
            If X and y have a different number of samples.
        InvalidParameterError
            If a hyper-parameter has an invalid value.
        """
        self._fit(X, y)
        self._set_n_features(X)
        self.is_fitted_ = True
        return self

    @abstractmethod
    def _predict(self, X: FeatureMatrix, /) -> RegressionTarget:
        """Generate predictions for the given input data.

        Subclasses implement the model-specific prediction logic here.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        RegressionTarget
            Predicted continuous values of shape (n_samples,).
        """

    @validate_data()
    def predict(self, X: FeatureMatrix, /) -> RegressionTarget:
        """Validate input and generate predictions.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        RegressionTarget
            Predicted continuous values of shape (n_samples,).

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.
        ValueError
            If X is not 2D or contains NaN or infinity.
        TypeError
            If X is not of floating-point type.
        ShapeMismatchError
            If X's feature count doesn't match the one seen during fit.
        """
        return self._predict(X)

    def score(self, X: FeatureMatrix, y: RegressionTarget, /) -> float:
        r"""Compute the :math:`R^2` score of predictions on the given data.

        Equivalent to calling predict(X) and comparing the result against y
        using r2_score.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).
        y : RegressionTarget
            Ground truth target values corresponding to X.

        Returns
        -------
        float
            :math:`R^2` score. 1.0 indicates a perfect fit; can be negative for
            predictions worse than always predicting the mean.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.
        ValueError
            If X is not 2D or contains NaN or infinity, or if y is not 1D or contains
            NaN or infinity.
        TypeError
            If X or y is not of floating-point type.
        ShapeMismatchError
            If X's feature count doesn't match the one seen during fit, or if X and y
            have different numbers of samples.
        """
        y_pred = self.predict(X)
        return r2_score(y, y_pred)
