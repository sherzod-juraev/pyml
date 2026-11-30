"""Checks of the arrays that an estimator receives.

Each function looks at the arrays only, and raises on the first problem it finds. The
decorator ``validate_data`` calls them before a method runs, and the K-fold splitters call
the ones they need directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..exceptions import ShapeMismatchError

if TYPE_CHECKING:
    from typing import Literal

    from ..dtypes import ClassificationTarget, FeatureMatrix, RegressionTarget


def validate_feature_matrix(X: FeatureMatrix, /) -> None:
    """Check that X is a well-formed 2D floating-point feature matrix.

    Parameters
    ----------
    X : FeatureMatrix
        Feature matrix to check.

    Raises
    ------
    ValueError
        If X is not 2D, or contains NaN, infinite or out-of-range values.
    TypeError
        If the dtype of X is not floating-point.
    """
    if X.ndim != 2:
        raise ValueError(f"X was expected 2D array, got {X.ndim}D array.")
    if not np.issubdtype(X.dtype, np.floating):
        raise TypeError(f"X must be of floating-point type, got {X.dtype.name}")
    if np.any(~np.isfinite(X)):
        raise ValueError(
            f"Input X contains NaN, infinity or a value too large for dtype('{X.dtype.name}')"
        )


def validate_target(
    y: ClassificationTarget | RegressionTarget, kind: Literal["classifier", "regressor"], /
) -> None:
    """Check that y is a well-formed 1D target array of the kind that the estimator needs.

    Parameters
    ----------
    y : ClassificationTarget or RegressionTarget
        Target array to check.
    kind : {"classifier", "regressor"}
        What y must look like. For ``"classifier"``, y is a 1D array of integer class
        labels. For ``"regressor"``, y is a 1D array of finite floating-point values.

    Raises
    ------
    ValueError
        If y is not 1D, or, for ``"regressor"``, contains NaN, infinite or out-of-range
        values.
    TypeError
        If the dtype of y does not fit ``kind``: not an integer dtype for
        ``"classifier"``, not a floating-point dtype for ``"regressor"``.
    """
    if kind == "classifier":
        if y.ndim != 1:
            raise ValueError(f"y labels expected 1D array, got {y.ndim}D array.")
        if not np.issubdtype(y.dtype, np.integer):
            raise TypeError(f"y labels must be integers, got {y.dtype.name}")
    elif kind == "regressor":
        if y.ndim != 1:
            raise ValueError(f"y was expected 1D array, got {y.ndim}D array.")
        if not np.issubdtype(y.dtype, np.floating):
            raise TypeError(f"y must be floating-point numbers, got {y.dtype.name}")
        if np.any(~np.isfinite(y)):
            raise ValueError(
                f"Input y contains NaN, infinity or a value too large for dtype('{y.dtype.name}')"
            )


def validate_sample_count(X: FeatureMatrix, y: ClassificationTarget | RegressionTarget, /) -> None:
    """Check that X and y have the same number of samples.

    Parameters
    ----------
    X : FeatureMatrix
        Feature matrix of shape (n_samples, n_features).
    y : ClassificationTarget or RegressionTarget
        Target array of shape (n_samples,).

    Raises
    ------
    ShapeMismatchError
        If X and y have a different number of rows along axis 0.
    """
    if X.shape[0] != y.shape[0]:
        raise ShapeMismatchError(
            "Found input variables with inconsistent numbers of samples: "
            f"[{X.shape[0]}, {y.shape[0]}]"
        )
