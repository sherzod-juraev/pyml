"""Shared base of the neighbors models.

Holds what the K-nearest and the radius neighbors models have in common: the
distance metric and the weighting scheme with the table that validates them,
and the storage of the training data. The selection of the neighbors lives in
``_KNNBase`` and ``_RadiusBase``, and the aggregation of their targets lives
in the models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.options import DISTANCE_METRIC, NEIGHBORS_WEIGHTS

if TYPE_CHECKING:
    from typing import ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix
    from ..core.options import DistanceMetric, NeighborsWeights
    from ..core.validation.constraints import Constraint


class _NeighborsBase[ScalarT: np.number[Any]]:
    """Base class of the neighbors models.

    The class holds the distance metric, the weighting scheme and the table
    that validates them, and keeps a copy of the training data for use at
    prediction time. It selects no neighbors by itself. ``ScalarT`` is the
    scalar type of the target: integer for the classifiers, floating point
    for the regressors.

    Parameters
    ----------
    metric : {"euclidean", "chebyshev", "cityblock"}, optional
        Distance metric, passed to :func:`scipy.spatial.distance.cdist`.
    weights : {"uniform", "distance"}, optional
        How the neighbors of a query point are weighted when their targets
        are combined.

    Attributes
    ----------
    X_ : FeatureMatrix
        Copy of the training feature matrix, set by ``fit``.
    y_ : ndarray
        Copy of the training target, set by ``fit``.
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "metric": DISTANCE_METRIC,
        "weights": NEIGHBORS_WEIGHTS,
    }

    def __init__(
        self,
        metric: DistanceMetric = "euclidean",
        weights: NeighborsWeights = "uniform",
    ) -> None:
        """Store the distance metric and the weighting scheme."""
        super().__init__()
        self.metric: DistanceMetric = metric
        self.weights: NeighborsWeights = weights

    def _store_training_data(self, X: FeatureMatrix, y: npt.NDArray[ScalarT], /) -> None:
        """Keep copies of the training data, so later changes to the inputs do not affect the model.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : ndarray
            Training target of shape (n_samples,).
        """
        self.X_ = X.copy()
        self.y_ = y.copy()
