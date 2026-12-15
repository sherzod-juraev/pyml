"""Lasso classifier (L1-regularized logistic regression)."""

from ._l1_penalty_base import _L1PenaltyBase
from ._logistic_regression_base import _LogisticRegressionBase


class LassoClassifier(_L1PenaltyBase, _LogisticRegressionBase):
    r"""Logistic regression with L1 regularization, fit via gradient descent.

    Predicts the probability of the positive class identically to
    :class:`~pyml.linear_model.logistic_regression.LogisticRegression`:

    .. math::
        \hat{p} = \sigma(Xw + b) = \frac{1}{1 + e^{-(Xw + b)}}

    Fitting minimizes binary cross-entropy loss plus an L1 penalty on
    the coefficients:

    .. math::
        J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log(\hat{p}_i)
            + (1 - y_i) \log(1 - \hat{p}_i) \right]
            + \alpha \sum_{j=1}^{n} |w_j|

    The intercept b is not penalized, since it only shifts the decision
    boundary and does not contribute to model complexity. As with
    :class:`~pyml.linear_model.Lasso`, :math:`|w_j|` is not differentiable at
    :math:`w_j = 0`, so a subgradient is used:

    .. math::
        \frac{\partial J}{\partial w} = \frac{1}{m} X^T (\hat{p} - y)
            + \alpha \cdot \text{sign}(w), \quad
        \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{p}_i - y_i)

    where sign(w) is applied elementwise and sign(0) = 0.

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
        toward zero. ``alpha=0`` recovers plain LogisticRegression.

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
        Unlike RidgeClassifier, LassoClassifier pushes the coefficients
        of features that add little to the decision toward zero, which
        makes it useful for feature selection. The coefficients do not
        land exactly on zero, though: gradient descent with a subgradient
        moves them back and forth around it, so do not test for
        ``coef_ == 0``. How close a coefficient that should be dropped
        gets to zero depends mainly on the number of iterations, so there
        is no fixed threshold below which a coefficient is zero. Look at
        the fitted values and pick a threshold for your data.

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
        As with all gradient-descent-based models here, features should be
        standardized before fitting. The penalty is added to the loss
        averaged over the samples, so the same ``alpha`` keeps the same
        weight when the number of samples changes. The default ``alpha=1.0``
        is only a starting value: tune it for your data.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.linear_model import LassoClassifier

        rng = np.random.default_rng(42)
        n = 100
        X0 = rng.normal(loc=(-2, -2), scale=1.0, size=(n // 2, 2))
        X1 = rng.normal(loc=(2, 2), scale=1.0, size=(n // 2, 2))
        X = np.vstack([X0, X1])
        y = np.array([0] * (n // 2) + [1] * (n // 2))

        model = LassoClassifier(alpha=0.5, max_iter=5000).fit(X, y)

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
        ax.set_title("LassoClassifier decision boundary")
        ax.legend(loc="best")
    """
