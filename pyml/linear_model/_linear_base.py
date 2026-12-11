"""Abstract base class for gradient-descent-based linear models.

Centralizes the shared fit loop (gradient descent with early
stopping) and prediction logic for linear models. Subclasses supply
their own loss and gradient computation, allowing regularized
variants (Ridge, Lasso) to reuse the same optimization machinery.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ..core.base import Regressor
from ..core.validation.constraints import Bool, Integer, NonNegative, Positive
from ..metrics.regression import _mean_squared_error
from ._functions import linear_output

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix, RegressionTarget
    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class _LinearModelBase(Regressor):
    r"""Abstract base class for linear models fit via gradient descent.

    All linear models share the same prediction rule:

    .. math::
        \hat{y} = Xw + b

    and the same parameter-update rule, given a loss gradient:

    .. math::
        w \leftarrow w - \alpha \frac{\partial J}{\partial w}, \quad
        b \leftarrow b - \alpha \frac{\partial J}{\partial b}

    Subclasses differ only in how the loss J and its gradient are
    computed, which lets them add regularization terms without
    duplicating the optimization loop.

    The fit loop works on local coefficients and an intercept, and the hooks
    that compute the loss and the gradient receive the coefficients as an
    argument, so no attribute that ends in an underscore is read while the
    model is being fitted. ``coef_``, ``intercept_`` and ``n_iter_`` are stored
    together when the loop is done, so a fit that raises leaves the previous
    model as it was.

    Parameters
    ----------
    learning_rate : float, optional
        Step size alpha for each gradient descent update.
    max_iter : int, optional
        Maximum number of gradient descent iterations.
    tol : float, optional
        Minimum absolute change in loss between consecutive iterations
        required to continue optimizing; if the change falls below this,
        training stops early.
    fit_intercept : bool, optional
        Whether to fit an intercept term b. If False, b remains 0.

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
        unstable. Standardizing X (e.g. with a future StandardScaler)
        before fitting is strongly recommended.
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "learning_rate": Positive(finite=True),
        "max_iter": Integer(minimum=1),
        "tol": NonNegative(),
        "fit_intercept": Bool(),
    }

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-4,
        fit_intercept: bool = True,
    ) -> None:
        """Initialize gradient descent hyperparameters and fit-state.

        Parameters
        ----------
        learning_rate : float, optional
            Step size alpha for each gradient descent update.
        max_iter : int, optional
            Maximum number of gradient descent iterations.
        tol : float, optional
            Minimum absolute change in loss between consecutive iterations
            required to continue optimizing.
        fit_intercept : bool, optional
            Whether to fit an intercept term b.
        """
        super().__init__()
        self.learning_rate: float = learning_rate
        self.max_iter: int = max_iter
        self.tol: float = tol
        self.fit_intercept: bool = fit_intercept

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

    @abstractmethod
    def _penalty_loss(self, coef: _FloatArray, /) -> float:
        """Compute this model's regularization term for the loss.

        Subclasses implement this to add their specific penalty (e.g.
        an L2 term for Ridge, an L1 term for Lasso) computed from the
        given ``coef``. Unregularized models (e.g. plain OLS) return 0.0.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        float
            The penalty value added to the base mean squared error.
        """

    @abstractmethod
    def _penalty_gradient(self, coef: _FloatArray, /) -> _FloatArray | float:
        """Compute the gradient of this model's regularization term.

        Subclasses implement this to add the derivative of their
        penalty with respect to ``coef``. The result is added to
        the base MSE gradient before the parameter update.
        Unregularized models return 0.0, which broadcasts over the
        coefficients. A subclass that always returns an array may declare
        the narrower ``FloatArray``.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        FloatArray or float
            Gradient of the penalty term with respect to ``coef``, of
            shape (n_features,), or the scalar 0.0 for an unregularized
            model.
        """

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
