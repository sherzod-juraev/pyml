"""Combined L1 and L2 penalty shared by ElasticNet and ElasticNetClassifier."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.validation.constraints import InRange, NonNegative
from ._linear_model_base import _LinearModelBase

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class _ElasticNetPenaltyBase(_LinearModelBase):
    r"""Abstract base class of the linear models with an elastic net penalty.

    Adds to the loss a mix of the L1 and the L2 penalty, scaled by ``alpha``,
    where :math:`\rho` is ``l1_ratio``:

    .. math::
        \alpha \left( \rho \sum_{j=1}^{n} |w_j|
            + \frac{1 - \rho}{2} \sum_{j=1}^{n} w_j^2 \right)

    The L1 part is not differentiable at ``w_j = 0``, so the update uses the
    subgradient :math:`\alpha \rho \, \text{sign}(w) + \alpha (1 - \rho) w`,
    with sign(0) = 0. The intercept is not penalized. The data term of the
    loss (mean squared error or cross-entropy) comes from the regression or
    the classification base that follows this class in the MRO.

    Parameters
    ----------
    alpha : float, optional
        Regularization strength; must be non-negative.
    l1_ratio : float, optional
        Mix of the two penalties, between 0 and 1. The value 1 keeps the L1
        penalty alone, and 0 keeps the L2 penalty alone, with the factor 1/2
        of the formula above. The other hyperparameters are described in
        ``_LinearModelBase``.
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "alpha": NonNegative(finite=True),
        "l1_ratio": InRange(low=0, high=1),
    }

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-4,
        fit_intercept: bool = True,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
    ) -> None:
        """Store the penalty strength, the penalty mix and the gradient descent settings."""
        super().__init__(
            learning_rate=learning_rate, max_iter=max_iter, tol=tol, fit_intercept=fit_intercept
        )
        self.alpha: float = alpha
        self.l1_ratio: float = l1_ratio

    def _penalty_loss(self, coef: _FloatArray, /) -> float:
        """Compute the combined L1/L2 penalty term.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        float
            The value of alpha * (l1_ratio * sum(abs(``coef``)) +
            (1 - l1_ratio) / 2 * sum(``coef`` ** 2)).
        """
        return float(
            self.alpha
            * (self.l1_ratio * np.abs(coef).sum() + ((1 - self.l1_ratio) / 2) * (coef**2).sum())
        )

    def _penalty_gradient(self, coef: _FloatArray, /) -> _FloatArray:
        """Compute the subgradient of the combined L1/L2 penalty with respect to ``coef``.

        Parameters
        ----------
        coef : FloatArray
            Current coefficients of shape (n_features,).

        Returns
        -------
        FloatArray
            The value of alpha * (l1_ratio * sign(``coef``) +
            (1 - l1_ratio) * ``coef``), of shape (n_features,). sign(0) is
            taken as 0.
        """
        l1_term = self.alpha * (self.l1_ratio * np.sign(coef))
        l2_term = self.alpha * ((1 - self.l1_ratio) * coef)
        return l1_term + l2_term
