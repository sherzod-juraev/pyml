"""L1 penalty shared by Lasso and LassoClassifier."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.validation.constraints import NonNegative
from ._linear_model_base import _LinearModelBase

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class _L1PenaltyBase(_LinearModelBase):
    r"""Abstract base class of the linear models with an L1 penalty.

    Adds to the loss the sum of the absolute values of the coefficients,
    scaled by ``alpha``:

    .. math::
        \alpha \sum_{j=1}^{n} |w_j|

    The penalty is not differentiable at ``w_j = 0``, so the update uses the
    subgradient :math:`\alpha \, \text{sign}(w)`, with sign(0) = 0. The
    intercept is not penalized. The data term of the loss (mean squared error
    or cross-entropy) comes from the regression or the classification base
    that follows this class in the MRO.

    Parameters
    ----------
    alpha : float, optional
        Regularization strength; must be non-negative. ``alpha=0`` removes the
        penalty. The other hyperparameters are described in
        ``_LinearModelBase``.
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
        """Store the penalty strength and the gradient descent hyperparameters."""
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

    def _penalty_gradient(self, coef: _FloatArray, /) -> _FloatArray:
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
