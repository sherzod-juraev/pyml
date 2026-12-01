"""Abstract base class for transformer estimators.

Defines the fit/transform(/inverse_transform) lifecycle for models
that reshape or rescale feature data without producing a target
prediction, including input validation and fit-state tracking.
Concrete transformers implement the _fit/_transform/_inverse_transform
trio with their own logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..validation.decorators import validate_data, validate_hyperparams
from .estimator import BaseEstimator

if TYPE_CHECKING:
    from typing import Self

    from ..dtypes import FeatureMatrix


class Transformer(ABC, BaseEstimator):
    """Abstract base class for all pyml transformers.

    Subclasses implement _fit, _transform, and _inverse_transform with
    their model-specific logic. The public fit/transform/inverse_transform
    methods handle input validation and fit-state tracking automatically.
    """

    @abstractmethod
    def _fit(self, X: FeatureMatrix, /) -> None:
        """Fit the transformer to training data.

        Subclasses implement the model-specific fitting logic here (e.g.
        computing statistics needed for transform). Input is already
        validated by the time this is called.

        The method must not read or write an attribute that ends in an
        underscore while it runs: it works on local values, and stores the
        fitted attributes together as its last step. ``fit`` records
        ``n_features_in_`` and ``is_fitted_`` only after this method returns,
        so a fit that raises leaves the estimator as it was before the call.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        """

    @validate_hyperparams
    @validate_data(fit=True)
    def fit(self, X: FeatureMatrix, /) -> Self:
        """Validate input, fit the transformer, and mark it as fitted.

        ``n_features_in_`` and ``is_fitted_`` are set only when the fit has
        succeeded. If it raises, the estimator keeps the state it had before
        the call.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).

        Returns
        -------
        Self
            The fitted estimator instance.

        Raises
        ------
        ValueError
            If X is not 2D or contains NaN or infinity.
        TypeError
            If X is not of floating-point type.
        InvalidParameterError
            If a hyper-parameter has an invalid value.
        """
        self._fit(X)
        self._set_n_features(X)
        self.is_fitted_ = True
        return self

    @abstractmethod
    def _transform(self, X: FeatureMatrix, /) -> FeatureMatrix:
        """Apply the learned transformation to the given data.

        Subclasses implement the model-specific transformation logic here.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        FeatureMatrix
            Transformed data of the same shape as X.
        """

    @validate_data()
    def transform(self, X: FeatureMatrix, /) -> FeatureMatrix:
        """Validate input and apply the learned transformation.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        FeatureMatrix
            Transformed data of the same shape as X.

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
        return self._transform(X)

    @abstractmethod
    def _inverse_transform(self, X: FeatureMatrix, /) -> FeatureMatrix:
        """Reverse the learned transformation for the given data.

        Subclasses implement the model-specific inverse-transformation logic
        here.

        Parameters
        ----------
        X : FeatureMatrix
            Transformed data of shape (n_samples, n_features).

        Returns
        -------
        FeatureMatrix
            Data mapped back to its original scale, of the same shape as X.
        """

    @validate_data(n_features=False)
    def inverse_transform(self, X: FeatureMatrix, /) -> FeatureMatrix:
        """Validate input and reverse the learned transformation.

        .. note::
            The feature count of X is deliberately not checked here. For some
            transformers (e.g. PCA) the transformed data has a different width
            than the original data, so a check against the number of features
            seen during fit would reject valid input. A transformer whose
            inverse needs that check calls ``validate_n_features`` itself inside
            ``_inverse_transform``.

        Parameters
        ----------
        X : FeatureMatrix
            Transformed data of shape (n_samples, n_features).

        Returns
        -------
        FeatureMatrix
            Data mapped back to its original scale, of the same shape as X.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.
        ValueError
            If X is not 2D or contains NaN or infinity.
        TypeError
            If X is not of floating-point type.
        """
        return self._inverse_transform(X)

    def fit_transform(self, X: FeatureMatrix, /) -> FeatureMatrix:
        """Fit the transformer to X, then transform X.

        Equivalent to calling fit(X) followed by transform(X), but provided
        as a single convenience method.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).

        Returns
        -------
        FeatureMatrix
            Transformed data of the same shape as X.
        """
        return self.fit(X).transform(X)
