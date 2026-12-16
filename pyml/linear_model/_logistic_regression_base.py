"""Abstract base class for gradient-descent-based logistic regression models.

Holds the binary cross-entropy loss, its gradient, the sigmoid output and
the prediction logic of the logistic regression models. The hyperparameters,
the fit loop and the penalty hooks come from ``_LinearModelBase``, so
regularized variants (RidgeClassifier, LassoClassifier, ElasticNetClassifier)
reuse the same optimization machinery.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.base import Classifier
from ..core.validation.decorators import validate_data
from ..metrics.classification import _log_loss
from ._functions import positive_probability
from ._linear_model_base import _LinearModelBase

if TYPE_CHECKING:
    from typing import Any

    import numpy.typing as npt

    from ..core.dtypes import ClassificationTarget, FeatureMatrix

    _FloatArray = npt.NDArray[np.floating[Any]]


class _LogisticRegressionBase(_LinearModelBase, Classifier):
    r"""Abstract base class for logistic regression models fit via gradient descent.

    All logistic regression models share the same prediction rule: a
    linear combination of features is passed through the sigmoid
    function to produce a probability, which is then thresholded to a
    class label:

    .. math::
        z = Xw + b, \quad \hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}

    .. math::
        \hat{y} = \begin{cases} 1 & \text{if } \hat{p} \geq 0.5 \\
        0 & \text{otherwise} \end{cases}

    Labels need not be 0 and 1: ``fit`` takes the two distinct values in
    ``y`` as ``classes_`` and encodes the larger one as 1 (the positive
    class) and the smaller one as 0 before optimizing, and ``predict``
    maps the thresholded probabilities back to the original labels.

    Fitting minimizes binary cross-entropy loss, optionally plus a
    regularization term:

    .. math::
        J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log(\hat{p}_i)
            + (1 - y_i) \log(1 - \hat{p}_i) \right]

    Sigmoid and cross-entropy are paired deliberately: their combination
    yields a gradient with the same simple form as ordinary least
    squares, using the probability residual in place of the continuous
    one:

    .. math::
        \frac{\partial J}{\partial w} = \frac{1}{m} X^T (\hat{p} - y), \quad
        \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{p}_i - y_i)

    and the same parameter-update rule as the linear regression models:

    .. math::
        w \leftarrow w - \alpha \frac{\partial J}{\partial w}, \quad
        b \leftarrow b - \alpha \frac{\partial J}{\partial b}

    Subclasses differ only in the penalty they add to the cross-entropy
    loss, through the hooks ``_penalty_loss`` and ``_penalty_gradient``
    declared in ``_LinearModelBase``, which lets them add penalty terms
    without duplicating the optimization loop. The hyperparameters
    (``learning_rate``, ``max_iter``, ``tol`` and ``fit_intercept``) are
    described in ``_LinearModelBase``.

    The fit loop is in ``_LinearModelBase``. ``fit`` stores ``classes_``
    after the loop has stored ``coef_``, ``intercept_`` and ``n_iter_``, and
    it stores nothing when it raises, so a fit that fails leaves the previous
    model as it was.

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
        Number of iterations actually run before stopping (either by
        convergence or by reaching max_iter).


    .. note::
        Predicted probabilities are clipped away from exactly 0 or 1
        before use, to avoid ``log(0)`` and division-by-zero issues in
        the loss and its gradient. As with the linear regression models,
        features should be standardized before fitting for stable
        convergence.
    """

    def _fit(self, X: FeatureMatrix, y: ClassificationTarget, /) -> None:
        """Fit the model by gradient descent on the cross-entropy.

        Encodes the larger of the two classes as 1 and the smaller as 0, runs
        the fit loop of ``_LinearModelBase`` on the encoded labels, with the
        probability of the positive class as the model output, and then
        stores ``classes_``.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : ClassificationTarget
            Class labels of shape (n_samples,) with exactly two distinct
            values. The larger one is the positive class.

        Raises
        ------
        ValueError
            If y does not contain exactly two distinct classes, or if the loss
            becomes NaN or infinite, which means that the fit diverges, for
            example because ``learning_rate`` or, for a penalized model,
            ``alpha`` is too large.
        """
        classes = np.unique(y)
        if classes.shape[0] != 2:
            raise ValueError(
                f"{type(self).__name__} is a binary classifier and needs exactly 2 distinct "
                f"classes in y, but found {classes.shape[0]}."
            )
        y_enc = (y == classes[1]).astype(float)
        self._gradient_descent(X, y_enc, positive_probability)
        self.classes_ = classes

    def _compute_loss(
        self, y_true: _FloatArray, y_pred: _FloatArray, coef: _FloatArray, /
    ) -> float:
        """Compute binary cross-entropy loss for the given probabilities.

        The loss is the log loss (the mean negative log-likelihood, computed by
        ``_log_loss``) plus the penalty of the coefficients, which subclasses
        define in ``_penalty_loss``.

        Parameters
        ----------
        y_true : ClassificationTarget
            Ground truth binary labels encoded as 0.0 and 1.0.
        y_pred : FloatArray
            Predicted probabilities of the positive class, in the open
            interval (0, 1).
        coef : FloatArray
            Current coefficients of shape (n_features,), the argument of the
            penalty term.

        Returns
        -------
        float
            The loss value.
        """
        return _log_loss(y_true, y_pred) + self._penalty_loss(coef)

    def _compute_gradient(
        self, X: FeatureMatrix, residuals: _FloatArray, coef: _FloatArray, /
    ) -> tuple[_FloatArray, float]:
        """Compute the loss gradient with respect to the coefficients and the intercept.

        The gradient is the cross-entropy gradient plus the derivative of the
        penalty, which subclasses define in ``_penalty_gradient``. The
        intercept has no penalty, and its gradient is 0.0 when fit_intercept
        is False.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        residuals : FloatArray
            Difference between predicted probabilities and true labels
            (y_pred - y_true).
        coef : FloatArray
            Current coefficients of shape (n_features,), the argument of the
            penalty derivative.

        Returns
        -------
        tuple[FloatArray, float]
            Gradient with respect to the coefficients, of shape
            (n_features,), and gradient with respect to the intercept.
        """
        grad_coef = (1 / X.shape[0]) * (X.T @ residuals) + self._penalty_gradient(coef)
        grad_intercept = 0.0
        if self.fit_intercept:
            grad_intercept = (1 / X.shape[0]) * residuals.sum()
        return grad_coef, float(grad_intercept)

    def _predict(self, X: FeatureMatrix, /) -> ClassificationTarget:
        """Predict binary class labels by thresholding predicted probabilities.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        ClassificationTarget
            Predicted labels of shape (n_samples,), taken from ``classes_``:
            ``classes_[1]`` where the predicted probability is at least 0.5
            and ``classes_[0]`` otherwise.
        """
        pred = self._predict_proba(X)
        y_pred: ClassificationTarget = self.classes_[(pred >= 0.5).astype(int)]
        return y_pred

    @validate_data()
    def predict_proba(self, X: FeatureMatrix, /) -> _FloatArray:
        """Predict the probability of the positive class for each sample.

        The positive class is ``classes_[1]``, the larger of the two labels
        seen in fit. Validates the input, then delegates to ``_predict_proba``.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        FloatArray
            Predicted probabilities of the positive class, of shape
            (n_samples,), in the open interval (0, 1).

        Raises
        ------
        NotFittedError
            If the model has not been fitted yet.
        ValueError
            If X is not 2D, or contains NaN or infinite values.
        TypeError
            If X's dtype is not floating-point.
        ShapeMismatchError
            If X has a different number of features than seen in fit.
        """
        return self._predict_proba(X)

    def _predict_proba(self, X: FeatureMatrix, /) -> _FloatArray:
        r"""Compute the predicted probability of the positive class.

        Uses the fitted ``coef_`` and ``intercept_``, through
        ``positive_probability``. Does no input validation: it is called by
        ``predict_proba`` and ``_predict`` after the checks. The fit loop
        calls the same function with its local coefficients.

        .. math::
            \hat{p} = \sigma(Xw + b) = \frac{1}{1 + e^{-(Xw + b)}}

        The linear combination is clipped before the sigmoid to avoid
        overflow, and the resulting probability is clipped away from exactly
        0 or 1 to avoid downstream ``log(0)`` errors.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        FloatArray
            Predicted probabilities of the positive class, of shape
            (n_samples,), in the open interval (0, 1).
        """
        return positive_probability(X, self.coef_, self.intercept_)
