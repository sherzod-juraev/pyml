"""Shared base of the K-nearest neighbors models.

Holds the ``n_neighbors`` hyperparameter, its check against the number of
training samples, and the selection of the nearest neighbors of a block of
query points. The aggregation of the selected neighbors (a vote or a mean) is
left to the model through ``_aggregate_block``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.distance import cdist

from ..core.exceptions import InvalidParameterError
from ..core.validation.constraints import Integer
from ._neighbors_base import _NeighborsBase

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix
    from ..core.options import DistanceMetric, NeighborsWeights
    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]
    _IntegerArray = npt.NDArray[np.integer[Any]]


class _KNNBase[ScalarT: np.number[Any]](_NeighborsBase[ScalarT], ABC):
    """Abstract base class of the K-nearest neighbors models.

    The class selects the ``n_neighbors`` training samples nearest to each
    query point and passes their distances and indices to
    ``_aggregate_block``, which the classifier implements as a vote and the
    regressor as a mean. The distance metric, the weighting scheme and the
    stored training data come from ``_NeighborsBase``.

    Parameters
    ----------
    n_neighbors : int, optional
        Number of nearest neighbors to use. Must be at least 1 and must not
        exceed the number of training samples.
    metric : {"euclidean", "chebyshev", "cityblock"}, optional
        Distance metric, see ``_NeighborsBase``.
    weights : {"uniform", "distance"}, optional
        Weighting scheme, see ``_NeighborsBase``.
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "n_neighbors": Integer(minimum=1),
    }

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: DistanceMetric = "euclidean",
        weights: NeighborsWeights = "uniform",
    ) -> None:
        """Store the number of neighbors, the distance metric and the weighting scheme."""
        super().__init__(metric=metric, weights=weights)
        self.n_neighbors: int = n_neighbors

    def _fit(self, X: FeatureMatrix, y: npt.NDArray[ScalarT], /) -> None:
        """Check n_neighbors against the sample count and store the training data.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : ndarray
            Training target of shape (n_samples,).

        Raises
        ------
        InvalidParameterError
            If n_neighbors exceeds the number of training samples.
        """
        if self.n_neighbors > X.shape[0]:
            raise InvalidParameterError(
                f"n_neighbors={self.n_neighbors} cannot exceed the number of "
                f"training samples ({X.shape[0]})."
            )
        self._store_training_data(X, y)

    def _predict_block(self, X: FeatureMatrix, /) -> npt.NDArray[ScalarT]:
        """Predict a block of query points from their nearest neighbors.

        Computes the distances from the query points to all stored training
        samples, selects the n_neighbors smallest in each row, and passes
        them to ``_aggregate_block``. The distance matrix of the whole block is
        held in memory, so the caller bounds the size of the block.

        Parameters
        ----------
        X : FeatureMatrix
            Query points of shape (n_queries, n_features).

        Returns
        -------
        ndarray
            Predictions of shape (n_queries,).
        """
        dists = cdist(X, self.X_, metric=self.metric)
        neighbor_ind = np.argpartition(dists, kth=self.n_neighbors - 1, axis=1)[
            :, : self.n_neighbors
        ]
        return self._aggregate_block(dists, neighbor_ind)

    @abstractmethod
    def _aggregate_block(
        self,
        dists: _FloatArray,
        neighbor_ind: _IntegerArray,
    ) -> npt.NDArray[ScalarT]:
        """Combine the selected neighbors of each query point into one prediction.

        Parameters
        ----------
        dists : FloatArray
            Distances from every query point to every training sample, of
            shape (n_queries, n_samples).
        neighbor_ind : IntegerArray
            Indices of the n_neighbors nearest training samples of each query
            point, of shape (n_queries, n_neighbors), in no particular order.

        Returns
        -------
        ndarray
            Predictions of shape (n_queries,).
        """
