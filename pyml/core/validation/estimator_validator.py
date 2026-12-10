"""Checks of the state that an estimator keeps from ``fit``.

Each function reads the state of the estimator it gets (``is_fitted_`` or
``n_features_in_``), and raises when the state does not allow the call. The decorator
``validate_data`` calls them before a method runs, and ``Pipeline`` and the scalers call
the ones they need directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..exceptions import NotFittedError, ShapeMismatchError

if TYPE_CHECKING:
    from ..dtypes import FeatureMatrix
    from ..protocols import SupportsDataValidation


def validate_is_fitted(estimator: SupportsDataValidation, /) -> None:
    """Check that the estimator has been fitted.

    Parameters
    ----------
    estimator : SupportsDataValidation
        The estimator to check.

    Raises
    ------
    NotFittedError
        If ``is_fitted_`` of the estimator is False.
    """
    if not estimator.is_fitted_:
        raise NotFittedError(
            f"This {type(estimator).__name__} instance is not fitted yet. "
            "Call 'fit' with appropriate arguments before using this estimator."
        )


def validate_n_features(estimator: SupportsDataValidation, X: FeatureMatrix, /) -> None:
    """Check that X has the number of features that the estimator saw during fit.

    Parameters
    ----------
    estimator : SupportsDataValidation
        A fitted estimator, which has ``n_features_in_``.
    X : FeatureMatrix
        Input data of shape (n_samples, n_features).

    Raises
    ------
    ShapeMismatchError
        If the number of columns of X differs from ``n_features_in_``.
    """
    if estimator.n_features_in_ != X.shape[1]:
        raise ShapeMismatchError(
            f"X has {X.shape[1]} features, but this {type(estimator).__name__} "
            f"was fitted with {estimator.n_features_in_} features."
        )
