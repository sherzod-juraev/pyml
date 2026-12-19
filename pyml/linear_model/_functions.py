"""Pure functions shared by the linear and the logistic bases.

Each function computes from the arrays it gets and reads no attribute of an
estimator. ``_fit`` can then call it with local coefficients while it is
running, and ``_predict`` can call it with the fitted ``coef_`` and
``intercept_``, so the formula is written once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix

    _FloatArray = npt.NDArray[np.floating[Any]]


def linear_output(X: FeatureMatrix, coef: _FloatArray, intercept: float, /) -> _FloatArray:
    """Compute the linear combination of the features, ``X @ coef + intercept``.

    Parameters
    ----------
    X : ndarray
        Input data of shape (n_samples, n_features).
    coef : ndarray
        Coefficients of shape (n_features,).
    intercept : float
        Intercept added to every sample.

    Returns
    -------
    ndarray
        The value of the linear combination for each sample, of shape
        (n_samples,). A new array: the inputs are not changed.
    """
    return X @ coef + intercept


def positive_probability(X: FeatureMatrix, coef: _FloatArray, intercept: float, /) -> _FloatArray:
    r"""Compute the probability of the positive class with the sigmoid function.

    .. math::
        \hat{p} = \sigma(Xw + b) = \frac{1}{1 + e^{-(Xw + b)}}

    The linear combination is clipped to [-300, 300] before the sigmoid to
    avoid overflow, and the probability is clipped to [1e-15, 1 - 1e-15] so
    that ``log(p)`` and ``log(1 - p)`` stay finite in the loss.

    Parameters
    ----------
    X : ndarray
        Input data of shape (n_samples, n_features).
    coef : ndarray
        Coefficients of shape (n_features,).
    intercept : float
        Intercept added to every sample.

    Returns
    -------
    ndarray
        Probabilities of the positive class, of shape (n_samples,), in the
        open interval (0, 1). A new array: the inputs are not changed.
    """
    z = X @ coef + intercept
    z.clip(-3e2, 3e2, out=z)
    y_pred: _FloatArray = 1 / (1 + np.exp(-z))
    y_pred.clip(1e-15, 1 - 1e-15, out=y_pred)
    return y_pred
