"""Abstract base class for gradient-descent-based linear regression models.

Holds the squared-error loss, its gradient, the output function and the
prediction logic of the linear regression models. The hyperparameters, the
fit loop and the penalty hooks come from ``_LinearModelBase``, so
regularized variants (Ridge, Lasso, ElasticNet) reuse the same optimization
machinery.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.base import Regressor
from ..metrics.regression import _mean_squared_error
from ._functions import linear_output
from ._linear_model_base import _LinearModelBase

if TYPE_CHECKING:
    from typing import Any

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix, RegressionTarget

    _FloatArray = npt.NDArray[np.floating[Any]]


class _LinearRegressionBase(_LinearModelBase, Regressor):
    r"""Abstract base class for linear regression models fit via gradient descent.

    All linear regression models share the same prediction rule:

    .. math::
        \hat{y} = Xw + b

    and the same parameter-update rule, given a loss gradient:

    .. math::
        w \leftarrow w - \alpha \frac{\partial J}{\partial w}, \quad
        b \leftarrow b - \alpha \frac{\partial J}{\partial b}

    Subclasses differ only in the penalty they add to the mean squared
    error, through the hooks ``_penalty_loss`` and ``_penalty_gradient``
    declared in ``_LinearModelBase``, which lets them add regularization
    terms without duplicating the optimization loop. The hyperparameters
    (``learning_rate``, ``max_iter``, ``tol`` and ``fit_intercept``) are
    described in ``_LinearModelBase``.

    The fit loop is in ``_LinearModelBase``. It stores ``coef_``,
    ``intercept_`` and ``n_iter_`` together when it is done, so a fit that
    raises leaves the previous model as it was.

    Attributes
    ----------
    coef_ : FeatureMatrix
        Learned weight vector, of shape (n_features,).
    intercept_ : float
        Learned intercept term. Remains 0.0 if fit_intercept is False.
    n_iter_ : int
        Number of iterations actually run before stopping (either by
        convergence or by reaching max_iter).


    .. note::
        Gradient descent is sensitive to the scale of the input
        features. If features have very different ranges (e.g. one
        column in the thousands, another between 0 and 1), the loss
        surface becomes elongated and convergence can be slow or
        unstable. Standardizing X (e.g. with StandardScaler)
        before fitting is strongly recommended.
    """

    def _fit(self, X: FeatureMatrix, y: RegressionTarget, /) -> None:
        """Fit the model by gradient descent on the squared error.

        Runs the fit loop of ``_LinearModelBase`` on the continuous target,
        with the linear combination of the features as the model output.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : RegressionTarget
            Continuous target values of shape (n_samples,).

        Raises
        ------
        ValueError
            If the loss becomes NaN or infinite, which means that the fit
            diverges, for example because ``learning_rate`` or, for a
            penalized model, ``alpha`` is too large.
        """
        self._gradient_descent(X, y, linear_output)

    def _compute_loss(
        self,
        y_true: RegressionTarget,
        y_pred: RegressionTarget,
        coef: _FloatArray,
        /,
    ) -> float:
        """Compute the loss for the given predictions.

        The loss is the mean squared error plus the penalty of the
        coefficients, which subclasses define in ``_penalty_loss``.

        Parameters
        ----------
        y_true : RegressionTarget
            Ground truth target values.
        y_pred : RegressionTarget
            Predicted target values.
        coef : FloatArray
            Current coefficients of shape (n_features,), the argument of the
            penalty term.

        Returns
        -------
        float
            The loss value.
        """
        return _mean_squared_error(y_true, y_pred) + self._penalty_loss(coef)

    def _compute_gradient(
        self, X: FeatureMatrix, residuals: _FloatArray, coef: _FloatArray, /
    ) -> tuple[_FloatArray, float]:
        """Compute the loss gradient with respect to the coefficients and the intercept.

        The gradient is the mean squared error gradient plus the derivative
        of the penalty, which subclasses define in ``_penalty_gradient``. The
        intercept has no penalty, and its gradient is 0.0 when fit_intercept
        is False.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        residuals : FloatArray
            Difference between predictions and true targets (y_pred - y_true).
        coef : FloatArray
            Current coefficients of shape (n_features,), the argument of the
            penalty derivative.

        Returns
        -------
        tuple[FloatArray, float]
            Gradient with respect to the coefficients, of shape
            (n_features,), and gradient with respect to the intercept.
        """
        grad_coef = (2 / X.shape[0]) * (X.T @ residuals) + self._penalty_gradient(coef)
        grad_intercept = 0.0
        if self.fit_intercept:
            grad_intercept = (2 / X.shape[0]) * residuals.sum()
        return grad_coef, float(grad_intercept)

    def _predict(self, X: FeatureMatrix, /) -> RegressionTarget:
        """Compute predictions as a linear combination of features.

        Uses the fitted ``coef_`` and ``intercept_``. Does no input
        validation: it is called by ``predict`` after the checks.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        RegressionTarget
            Predicted continuous values of shape (n_samples,).
        """
        return linear_output(X, self.coef_, self.intercept_)
