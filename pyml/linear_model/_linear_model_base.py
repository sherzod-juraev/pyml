"""Shared base of the gradient-descent linear models.

Holds what every linear model of this package has in common: the
hyperparameters of gradient descent with the table that validates them, the
fit loop, and the hooks through which a model supplies the loss with its
gradient and the regularization penalty. The data term of the loss lives in
``_LinearRegressionBase`` (squared error) and ``_LogisticRegressionBase``
(cross-entropy), which also pass their output function to the loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ..core.validation.constraints import Bool, Integer, NonNegative, Positive

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix
    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class _LinearModelBase(ABC):
    r"""Abstract base class of the linear models fit via gradient descent.

    The class holds the hyperparameters of gradient descent, the table that
    validates them and the fit loop. The loop gets the output function of the
    model as an argument and calls hooks for the rest of what differs between
    the models: the regression and the classification bases supply the data
    term of the loss and of its gradient (mean squared error or
    cross-entropy), and the penalty classes supply the regularization penalty
    through two hooks. A model that has no penalty returns 0.0 from both of
    them.

    The loop works on local coefficients and an intercept, and the function
    and the hooks receive them as arguments, so no attribute that ends in an
    underscore is read while the model is being fitted. ``coef_``, ``intercept_`` and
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
        """Store the gradient descent hyperparameters."""
        super().__init__()
        self.learning_rate: float = learning_rate
        self.max_iter: int = max_iter
        self.tol: float = tol
        self.fit_intercept: bool = fit_intercept

    @abstractmethod
    def _penalty_loss(self, coef: _FloatArray, /) -> float:
        """Compute this model's regularization term for the loss.

        Subclasses implement this to add their specific penalty (e.g. an L2
        term for Ridge, an L1 term for Lasso) computed from the given
        ``coef``. Unregularized models return 0.0.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        float
            The penalty value added to the data loss (mean squared error or
            cross-entropy).
        """

    @abstractmethod
    def _penalty_gradient(self, coef: _FloatArray, /) -> _FloatArray | float:
        """Compute the gradient of this model's regularization term.

        Subclasses implement this to add the derivative of their penalty
        with respect to ``coef``. The result is added to the data gradient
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

    @abstractmethod
    def _compute_loss(
        self, y_true: _FloatArray, y_pred: _FloatArray, coef: _FloatArray, /
    ) -> float:
        """Compute the loss for the given model output.

        Subclasses implement this to return the data term of their loss
        (mean squared error or cross-entropy) plus the penalty of the
        coefficients from ``_penalty_loss``.

        Parameters
        ----------
        y_true : FloatArray
            Target values of shape (n_samples,).
        y_pred : FloatArray
            Model output of shape (n_samples,), as the output function
            returns it.
        coef : FloatArray
            Current coefficients of shape (n_features,), the argument of the
            penalty term.

        Returns
        -------
        float
            The loss value.
        """

    @abstractmethod
    def _compute_gradient(
        self, X: FeatureMatrix, residuals: _FloatArray, coef: _FloatArray, /
    ) -> tuple[_FloatArray, float]:
        """Compute the loss gradient with respect to the coefficients and the intercept.

        Subclasses implement this to return the gradient of the data term of
        their loss plus the derivative of the penalty from
        ``_penalty_gradient``. The intercept has no penalty, and its gradient
        is 0.0 when fit_intercept is False.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        residuals : FloatArray
            Difference between the model output and the target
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

    def _gradient_descent(
        self,
        X: FeatureMatrix,
        y: _FloatArray,
        output: Callable[[FeatureMatrix, _FloatArray, float], _FloatArray],
        /,
    ) -> None:
        """Run gradient descent until convergence or max_iter is reached.

        The coefficients and the intercept are local to the loop. They are
        stored in ``coef_`` and ``intercept_``, together with ``n_iter_``,
        only when the loop is done, so a fit that fails keeps the previous
        model.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : FloatArray
            Target values of shape (n_samples,): the continuous target for
            regression, the labels encoded as 0.0 and 1.0 for classification.
        output : Callable
            Function that turns the features, the current coefficients and the
            current intercept into the model output of shape (n_samples,): the
            linear combination for regression, its sigmoid for classification.

        Raises
        ------
        ValueError
            If the loss becomes NaN or infinite, which means that the fit
            diverges, for example because ``learning_rate`` or, for a
            penalized model, ``alpha`` is too large.
        """
        coef = np.zeros(X.shape[1])
        intercept = 0.0
        J_old: float = np.inf
        for i in range(self.max_iter):
            y_pred = output(X, coef, intercept)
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
