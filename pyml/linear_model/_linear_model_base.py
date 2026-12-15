"""Shared base of the gradient-descent linear models.

Holds what every linear model of this package has in common: the
hyperparameters of gradient descent with the table that validates them, and
the two hooks that supply the regularization penalty. The loss, its gradient
and the fit loop are not here. They live in ``_LinearRegressionBase``
(squared error) and ``_LogisticRegressionBase`` (cross-entropy).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..core.validation.constraints import Bool, Integer, NonNegative, Positive

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy as np
    import numpy.typing as npt

    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class _LinearModelBase(ABC):
    r"""Abstract base class of the linear models fit via gradient descent.

    The class holds the hyperparameters of gradient descent, the table that
    validates them, and the two hooks through which a model adds its
    regularization penalty to the loss. It computes no loss or gradient by
    itself: the regression and the classification bases add the data term
    (mean squared error or cross-entropy) and run the fit loop. A model that
    has no penalty returns 0.0 from both hooks.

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
