"""Ridge classifier (L2-regularized logistic regression)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.validation.constraints import NonNegative
from ._logistic_base import _LogisticRegressionBase

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class RidgeClassifier(_LogisticRegressionBase):
    r"""Logistic regression with L2 regularization, fit via gradient descent.

    Predicts the probability of the positive class identically to
    :class:`~pyml.linear_model.logistic_regression.LogisticRegression`:

    .. math::
        \hat{p} = \sigma(Xw + b) = \frac{1}{1 + e^{-(Xw + b)}}

    Fitting minimizes binary cross-entropy loss plus an L2 penalty on
    the coefficients:

    .. math::
        J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log(\hat{p}_i)
            + (1 - y_i) \log(1 - \hat{p}_i) \right]
            + \alpha \sum_{j=1}^{n} w_j^2

    The intercept b is not penalized, since it only shifts the decision
    boundary and does not contribute to model complexity.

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
        Regularization strength. Larger values shrink the coefficients
        more aggressively toward zero (but never exactly to zero).
        ``alpha=0`` recovers plain LogisticRegression.

    Attributes
    ----------
    coef_ : FeatureMatrix
        Learned weight vector, of shape (n_features,).
    intercept_ : float
        Learned intercept term. Remains 0.0 if fit_intercept is False.
    classes_ : ClassificationTarget
        The two distinct class labels seen in fit, sorted ascending, of
        shape (2,). ``classes_[1]`` is the positive class.
    n_iter_ : int
        Number of iterations actually run before stopping.


    .. note::
        L2 regularization is especially useful here when features are
        correlated or when classes are close to linearly separable,
        where unregularized logistic regression can push coefficients
        toward unbounded magnitudes while still reducing loss.

    .. note::
        As with all gradient-descent-based models here, features should be
        standardized before fitting. The penalty is added to the loss
        averaged over the samples, so the same ``alpha`` keeps the same
        weight when the number of samples changes. The default ``alpha=1.0``
        is only a starting value: tune it for your data.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.linear_model import RidgeClassifier

        rng = np.random.default_rng(42)
        n = 100
        X0 = rng.normal(loc=(-2, -2), scale=1.0, size=(n // 2, 2))
        X1 = rng.normal(loc=(2, 2), scale=1.0, size=(n // 2, 2))
        X = np.vstack([X0, X1])
        y = np.array([0] * (n // 2) + [1] * (n // 2))

        model = RidgeClassifier(alpha=1.0, max_iter=5000).fit(X, y)

        xx, yy = np.meshgrid(
            np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
            np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200),
        )
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        probs = model.predict_proba(grid).reshape(xx.shape)

        fig, ax = plt.subplots()
        ax.contourf(xx, yy, probs, levels=20, cmap="RdBu", alpha=0.6)
        ax.scatter(X0[:, 0], X0[:, 1], label="Class 0", edgecolor="k")
        ax.scatter(X1[:, 0], X1[:, 1], label="Class 1", edgecolor="k")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_title("RidgeClassifier decision boundary")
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
        """Initialize this classifier with gradient descent and regularization hyperparameters.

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
        """Compute the L2 penalty term, alpha times the sum of squared coefficients.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        float
            The value of alpha * sum(``coef`` ** 2).
        """
        return float(self.alpha * (coef**2).sum())

    def _penalty_gradient(self, coef: _FloatArray, /) -> _FloatArray | float:
        """Compute the gradient of the L2 penalty with respect to ``coef``.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        FloatArray
            The value of 2 * alpha * ``coef``, of shape (n_features,).
        """
        return 2 * (self.alpha * coef)
