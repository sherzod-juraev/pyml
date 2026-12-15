"""Ridge regression (L2-regularized linear regression)."""

from ._l2_penalty_base import _L2PenaltyBase
from ._linear_regression_base import _LinearRegressionBase


class Ridge(_L2PenaltyBase, _LinearRegressionBase):
    r"""Linear regression with L2 (Tikhonov) regularization, fit via gradient descent.

    Predicts a continuous target as a linear combination of features,
    identically to :class:`~pyml.linear_model.linear_regression.LinearRegression`:

    .. math::
        \hat{y} = Xw + b

    Fitting minimizes the mean squared error plus an L2 penalty on the
    coefficients:

    .. math::
        J(w, b) = \frac{1}{m} \sum_{i=1}^{m} \left( \hat{y}_i - y_i \right)^2
            + \alpha \sum_{j=1}^{n} w_j^2

    The intercept b is not penalized, since it only shifts the data and
    does not contribute to model complexity. The gradient of this loss
    with respect to w and b:

    .. math::
        \frac{\partial J}{\partial w} = \frac{2}{m} X^T (\hat{y} - y) + 2 \alpha w, \quad
        \frac{\partial J}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)

    is used to update the parameters at each iteration via gradient
    descent:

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
        Regularization strength. Larger values shrink the coefficients
        more aggressively toward zero (but never exactly to zero).
        ``alpha=0`` recovers ordinary least squares.

    Attributes
    ----------
    coef_ : FeatureMatrix
        Learned weight vector, of shape (n_features,).
    intercept_ : float
        Learned intercept term. Remains 0.0 if fit_intercept is False.
    n_iter_ : int
        Number of iterations actually run before stopping.


    .. note::
        Ridge shrinks coefficients smoothly toward zero but never sets
        them exactly to zero, unlike Lasso. It is most useful when
        features are correlated (multicollinearity), where it stabilizes
        the solution that OLS would otherwise leave ill-conditioned.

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
        from pyml.linear_model import LinearRegression, Ridge

        rng = np.random.default_rng(42)
        X = np.sort(rng.uniform(0, 10, size=(30, 1)), axis=0)
        y = 2.5 * X.ravel() + 1.0 + rng.normal(0, 1.5, size=30)

        ols = LinearRegression(max_iter=5000).fit(X, y)
        ridge = Ridge(alpha=5.0, max_iter=5000).fit(X, y)
        X_line = np.linspace(0, 10, 100).reshape(-1, 1)

        fig, ax = plt.subplots()
        ax.scatter(X, y, alpha=0.6, label="Training data")
        ax.plot(X_line, ols.predict(X_line), color="red", label="OLS")
        ax.plot(X_line, ridge.predict(X_line), color="blue", label="Ridge (alpha=5.0)")
        ax.set_xlabel("X")
        ax.set_ylabel("y")
        ax.set_title("Ridge vs. OLS fit")
        ax.legend(loc="best")
    """
