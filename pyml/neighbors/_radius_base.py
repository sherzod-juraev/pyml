"""Shared base of the radius neighbors models.

Holds the ``radius`` and ``outlier_label`` hyperparameters and the selection
of the training samples within the radius of each query point. The aggregation
of the selected neighbors is left to the model through ``_aggregate_point``.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.distance import cdist

from ..core.exceptions import NoNeighborsError
from ..core.validation.constraints import Positive
from ._neighbors_base import _NeighborsBase

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix
    from ..core.options import DistanceMetric, NeighborsWeights
    from ..core.validation.constraints import Constraint

    _FloatArray = npt.NDArray[np.floating[Any]]


class _RadiusBase[ScalarT: np.number[Any], LabelT: float | int](_NeighborsBase[ScalarT]):
    """Base class of the radius neighbors models.

    The class selects, for each query point, the training samples within
    ``radius`` and passes their targets and distances to ``_aggregate_point``,
    which the classifier implements as a vote and the regressor as a mean. The
    number of neighbors differs from point to point, so the points of a block
    are handled one by one. The distance metric, the weighting scheme and the
    stored training data come from ``_NeighborsBase``. ``LabelT`` is the type
    of ``outlier_label``: int for the classifier, float for the regressor.

    Parameters
    ----------
    radius : float, optional
        Radius within which training samples are considered neighbors. Must
        be positive and finite.
    metric : {"euclidean", "chebyshev", "cityblock"}, optional
        Distance metric, see ``_NeighborsBase``.
    weights : {"uniform", "distance"}, optional
        Weighting scheme, see ``_NeighborsBase``.
    outlier_label : LabelT or None, optional
        Prediction for a query point with no training samples within the
        radius. If None, such a query raises NoNeighborsError instead.
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "radius": Positive(finite=True),
    }

    def __init__(
        self,
        radius: float = 1.0,
        metric: DistanceMetric = "euclidean",
        weights: NeighborsWeights = "uniform",
        outlier_label: LabelT | None = None,
    ) -> None:
        """Store the radius, the distance metric, the weighting scheme and the outlier label."""
        super().__init__(metric=metric, weights=weights)
        self.radius: float = radius
        self.outlier_label: LabelT | None = outlier_label

    def _fit(self, X: FeatureMatrix, y: npt.NDArray[ScalarT], /) -> None:
        """Store the training data.

        None of the hyperparameters depends on the data, so there is nothing
        to check against it.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : ndarray
            Training target of shape (n_samples,).
        """
        self._store_training_data(X, y)

    def _predict_block(self, X: FeatureMatrix, /) -> npt.NDArray[ScalarT]:
        """Predict a block of query points from the training samples within the radius.

        Computes the distances from the query points to all stored training
        samples at once, then handles the points one by one: a point with
        neighbors is passed to ``_aggregate_point``, a point without gets
        ``outlier_label``. The distance matrix of the whole block is held in
        memory, so the caller bounds the size of the block.

        Parameters
        ----------
        X : FeatureMatrix
            Query points of shape (n_queries, n_features).

        Returns
        -------
        ndarray
            Predictions of shape (n_queries,).

        Raises
        ------
        NoNeighborsError
            If a query point has no training samples within the radius and
            outlier_label is None.
        """
        dists = cdist(X, self.X_, metric=self.metric)
        y_pred = np.empty(X.shape[0], dtype=self.y_.dtype)
        for i in range(X.shape[0]):
            mask = dists[i] <= self.radius
            if not np.any(mask):
                if self.outlier_label is None:
                    raise NoNeighborsError(
                        "No neighbors found within the radius and outlier_label is None."
                    )
                y_pred[i] = self.outlier_label
                continue
            y_pred[i] = self._aggregate_point(self.y_[mask], dists[i][mask])
        return y_pred

    @abstractmethod
    def _aggregate_point(
        self,
        values: npt.NDArray[ScalarT],
        distances: _FloatArray,
    ) -> ScalarT:
        """Combine the neighbors of one query point into one prediction.

        Parameters
        ----------
        values : ndarray
            Targets of the training samples within the radius, of shape
            (n_neighbors,). There is at least one.
        distances : FloatArray
            Distances from the query point to those training samples, of
            shape (n_neighbors,).

        Returns
        -------
        ScalarT
            Prediction for the query point.
        """
