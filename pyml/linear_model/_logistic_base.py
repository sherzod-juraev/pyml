"""Abstract base class for gradient-descent-based logistic regression models.

Centralizes the shared fit loop (gradient descent with early
stopping), sigmoid-based prediction, and binary cross-entropy loss
for logistic regression models. Subclasses supply their own
regularization penalty and its gradient, allowing regularized
variants (RidgeClassifier, LassoClassifier) to reuse the same
optimization machinery.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ..core.base import Classifier
from ..core.validation.constraints import Bool, Integer, NonNegative, Positive
from ..core.validation.decorators import validate_data
from ..metrics.classification import _log_loss
from ._functions import positive_probability

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.dtypes import ClassificationTarget, FeatureMatrix
    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class _LogisticRegressionBase(Classifier):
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

    and the same parameter-update rule as the linear models:

    .. math::
        w \leftarrow w - \alpha \frac{\partial J}{\partial w}, \quad
        b \leftarrow b - \alpha \frac{\partial J}{\partial b}

    Subclasses differ only in how the regularization penalty and its
    gradient are computed, which lets them add penalty terms without
    duplicating the optimization loop.

    The fit loop works on local coefficients and an intercept, and the hooks
    that compute the loss and the gradient receive the coefficients as an
    argument, so no attribute that ends in an underscore is read while the
    model is being fitted. ``classes_``, ``coef_``, ``intercept_`` and
    ``n_iter_`` are stored together when the loop is done, so a fit that
    raises leaves the previous model as it was.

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

    def _fit(self, X: FeatureMatrix, y: ClassificationTarget, /) -> None:
        """Run gradient descent until convergence or max_iter is reached.

        The classes, the coefficients, the intercept and the iteration count
        are local to the method. They are stored in ``classes_``, ``coef_``,
        ``intercept_`` and ``n_iter_`` only when the loop is done, so a fit
        that fails keeps the previous model.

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
            If y does not contain exactly two distinct classes, or if the loss becomes
            NaN or infinite, which means that the fit diverges, for example because
            ``learning_rate`` or ``alpha`` is too large.
        """
        classes = np.unique(y)
        if classes.shape[0] != 2:
            raise ValueError(
                f"{type(self).__name__} is a binary classifier and needs exactly 2 distinct "
                f"classes in y, but found {classes.shape[0]}."
            )
        y_enc = (y == classes[1]).astype(float)
        coef = np.zeros(X.shape[1])
        intercept = 0.0
        J_old: float = np.inf
        for i in range(self.max_iter):
            y_pred = positive_probability(X, coef, intercept)
            residuals = y_pred - y_enc
            J_new = self._compute_loss(y_enc, y_pred, coef)
            if ~np.isfinite(J_new):
                raise ValueError(
                    "The loss became NaN, infinity or a value too large for"
                    f" dtype('{y_pred.dtype.name}'), so the fit diverges. Try a smaller"
                    " learning_rate or alpha, or scale the features."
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
        self.classes_ = classes
        self.coef_ = coef
        self.intercept_ = intercept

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

    @abstractmethod
    def _penalty_loss(self, coef: _FloatArray, /) -> float:
        """Compute this model's regularization term for the loss.

        Subclasses implement this to add their specific penalty (e.g. an L2
        term for RidgeClassifier, an L1 term for LassoClassifier) computed
        from the given ``coef``. Unregularized models return 0.0.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        float
            The penalty value added to the base cross-entropy loss.
        """

    @abstractmethod
    def _penalty_gradient(self, coef: _FloatArray, /) -> _FloatArray | float:
        """Compute the gradient of this model's regularization term.

        Subclasses implement this to add the derivative of their penalty
        with respect to ``coef``. The result is added to the base gradient
        before the parameter update. Unregularized models return 0.0, which
        broadcasts over the coefficients. A subclass that always returns an
        array may declare the narrower ``FloatArray``.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        FloatArray or float
            Gradient of the penalty term with respect to ``coef``, of shape
            (n_features,), or the scalar 0.0 for an unregularized model.
        """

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
        ``predict_proba`` and ``_predict`` after the checks. ``_fit`` calls
        ``positive_probability`` itself with its local coefficients.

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
