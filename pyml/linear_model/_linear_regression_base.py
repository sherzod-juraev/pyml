"""Abstract base class for gradient-descent-based linear regression models.

Centralizes the shared fit loop (gradient descent with early
stopping), the squared-error loss and the prediction logic for linear
regression models. The hyperparameters and the penalty hooks come from
``_LinearModelBase``, so regularized variants (Ridge, Lasso, ElasticNet)
reuse the same optimization machinery.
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

    The fit loop works on local coefficients and an intercept, and the hooks
    that compute the loss and the gradient receive the coefficients as an
    argument, so no attribute that ends in an underscore is read while the
    model is being fitted. ``coef_``, ``intercept_`` and ``n_iter_`` are stored
    together when the loop is done, so a fit that raises leaves the previous
    model as it was.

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
        """Run gradient descent until convergence or max_iter is reached.

        The coefficients and the intercept are local to the loop. They are
        stored in ``coef_`` and ``intercept_`` only when the loop is done, so
        a fit that fails keeps the previous model.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : RegressionTarget
            Continuous target values of shape (n_samples,).

        Raises
        ------
        ValueError
            If the loss becomes NaN or infinite, which means that the fit diverges, for
            example because ``learning_rate`` is too large.
        """
        coef = np.zeros(X.shape[1])
        intercept = 0.0
        J_old: float = np.inf
        for i in range(self.max_iter):
            y_pred = linear_output(X, coef, intercept)
            residuals = y_pred - y
            J_new = self._compute_loss(y, y_pred, coef)
            if ~np.isfinite(J_new):
                raise ValueError(
                    "The loss became NaN, infinity or a value too large for"
                    f" dtype('{y_pred.dtype.name}'), so the fit diverges. Try a smaller"
                    " learning_rate or scale the features."
                )
            grad_coef, grad_intercept = self._compute_gradient(X, residuals, coef)
            coef -= self.learning_rate * grad_coef
            if self.fit_intercept:
                intercept -= self.learning_rate * grad_intercept
            if np.abs(J_new - J_old) <= self.tol:
                n_iter = i + 1
                break
            J_old = J_new
        else:
            n_iter = self.max_iter
        self.n_iter_ = n_iter
        self.coef_ = coef
        self.intercept_ = intercept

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
