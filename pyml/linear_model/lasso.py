"""Lasso regression (L1-regularized linear regression)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.validation.constraints import NonNegative
from ._linear_base import _LinearModelBase

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class Lasso(_LinearModelBase):
    r"""Linear regression with L1 (lasso) regularization, fit via gradient descent.

    Predicts a continuous target as a linear combination of features,
    identically to :class:`~pyml.linear_model.linear_regression.LinearRegression`:

    .. math::
        \hat{y} = Xw + b

    Fitting minimizes the mean squared error plus an L1 penalty on the
    coefficients:

    .. math::
        J(w, b) = \frac{1}{m} \sum_{i=1}^{m} \left( \hat{y}_i - y_i \right)^2
            + \alpha \sum_{j=1}^{n} |w_j|

    The intercept b is not penalized, since it only shifts the data and
    does not contribute to model complexity. Unlike the L2 penalty, :math:`|w_j|`
    is not differentiable at :math:`w_j = 0`, so a subgradient is used instead:

    .. math::
        \frac{\partial J}{\partial w} = \frac{2}{m} X^T (\hat{y} - y)
            + \alpha \cdot \text{sign}(w), \quad
        \frac{\partial J}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)

    where sign(w) is applied elementwise and sign(0) = 0. This gradient is
    used to update the parameters at each iteration via gradient descent:

    .. math::
        w \leftarrow w - \alpha_{lr} \frac{\partial J}{\partial w}, \quad
        b \leftarrow b - \alpha_{lr} \frac{\partial J}{\partial b}

    where alpha_lr is the learning rate (distinct from the
    regularization strength alpha above).

    Parameters
    ----------
    learning_rate : float, optional
        Step size for each gradient descent update.
    max_iter : int, optional
        Maximum number of gradient descent iterations.
    tol : float, optional
        Minimum absolute change in loss between consecutive iterations
        required to continue optimizing.
    fit_intercept : bool, optional
        Whether to fit an intercept term b.
    alpha : float, optional
        Regularization strength. Larger values push more coefficients
        toward zero. ``alpha=0`` recovers ordinary least squares.

    Attributes
    ----------
    coef_ : FeatureMatrix
        Learned weight vector, of shape (n_features,).
    intercept_ : float
        Learned intercept term. Remains 0.0 if fit_intercept is False.
    n_iter_ : int
        Number of iterations actually run before stopping.


    .. note::
        Unlike Ridge, Lasso pushes the coefficients of features that add
        little to the prediction toward zero, since the L1 penalty applies
        a constant push regardless of a coefficient's magnitude. This makes
        it useful for feature selection. The coefficients do not land
        exactly on zero, though: gradient descent with a subgradient moves
        them back and forth around it, so do not test for ``coef_ == 0``.
        How close a coefficient that should be dropped gets to zero
        depends mainly on the number of iterations, so there is no fixed
        threshold below which a coefficient is zero. Look at the fitted
        values and pick a threshold for your data.

    .. note::
        Because the subgradient update takes a fixed-size step
        (independent of the coefficient's magnitude), a coefficient near
        zero keeps swinging around it, by an amount of the order of
        ``learning_rate * alpha``. A smaller learning_rate lowers the
        swing but needs more iterations, so raise max_iter with it. The
        number of coefficients that look dropped grows with max_iter: if
        the coefficients of features that should be dropped stay large,
        the loop may have stopped before they reached zero.

    .. note::
        As with all gradient-descent-based linear models here, features
        should be standardized before fitting — otherwise the penalty is
        applied unevenly across features of different scales. The penalty is
        added to the loss averaged over the samples, so the same ``alpha``
        keeps the same weight when the number of samples changes. The
        default ``alpha=1.0`` is only a starting value: tune it for your
        data.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.linear_model import LinearRegression, Lasso

        rng = np.random.default_rng(42)
        X = np.sort(rng.uniform(0, 10, size=(30, 1)), axis=0)
        y = 2.5 * X.ravel() + 1.0 + rng.normal(0, 1.5, size=30)

        ols = LinearRegression(max_iter=5000).fit(X, y)
        lasso = Lasso(alpha=5.0, max_iter=5000).fit(X, y)
        X_line = np.linspace(0, 10, 100).reshape(-1, 1)

        fig, ax = plt.subplots()
        ax.scatter(X, y, alpha=0.6, label="Training data")
        ax.plot(X_line, ols.predict(X_line), color="red", label="OLS")
        ax.plot(X_line, lasso.predict(X_line), color="green", label="Lasso (alpha=5.0)")
        ax.set_xlabel("X")
        ax.set_ylabel("y")
        ax.set_title("Lasso vs. OLS fit")
        ax.legend(loc="best")
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "alpha": NonNegative(finite=True),
    }

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-4,
        fit_intercept: bool = True,
        alpha: float = 1.0,
    ) -> None:
        """Initialize this regressor with gradient descent and regularization hyperparameters.

        Parameters
        ----------
        learning_rate : float, optional
            Step size for each gradient descent update.
        max_iter : int, optional
            Maximum number of gradient descent iterations.
        tol : float, optional
            Minimum absolute change in loss between consecutive iterations
            required to continue optimizing.
        fit_intercept : bool, optional
            Whether to fit an intercept term b.
        alpha : float, optional
            Regularization strength; must be non-negative.
        """
        super().__init__(
            learning_rate=learning_rate, max_iter=max_iter, tol=tol, fit_intercept=fit_intercept
        )
        self.alpha: float = alpha

    def _penalty_loss(self, coef: _FloatArray, /) -> float:
        """Compute the L1 penalty term, alpha times the sum of absolute coefficients.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        float
            The value of alpha * sum(abs(``coef``)).
        """
        return float(self.alpha * np.abs(coef).sum())

    def _penalty_gradient(self, coef: _FloatArray, /) -> _FloatArray | float:
        """Compute the subgradient of the L1 penalty with respect to ``coef``.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        FloatArray
            The value of alpha * sign(``coef``), of shape (n_features,).
            sign(0) is taken as 0.
        """
        return self.alpha * np.sign(coef)
