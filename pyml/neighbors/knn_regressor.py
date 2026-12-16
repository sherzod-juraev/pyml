"""K-Nearest Neighbors regression."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.base import Regressor
from ..core.dtypes import RegressionTarget
from ._knn_base import _KNNBase

if TYPE_CHECKING:
    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix

    _FloatArray = npt.NDArray[np.floating[Any]]
    _IntegerArray = npt.NDArray[np.integer[Any]]
_MAX_BLOCK_ELEMENTS = 1 << 22  # distances computed at once: about 32 MB of float64


class KNNRegressor(_KNNBase[np.floating[Any]], Regressor):
    r"""K-Nearest Neighbors regression.

    Predicts a continuous target by finding the n_neighbors closest
    training samples (by the given distance metric) to each query point,
    and averaging their target values:

    .. math::
        \hat{y} = \frac{\sum_{i \in N_k(x)} w_i \cdot y_i}{\sum_{i \in N_k(x)} w_i}

    where :math:`N_k(x)` is the set of the k training samples closest to the
    query point x, and w_i = 1 for uniform weighting or w_i = 1 / (d_i +
    \epsilon) for distance weighting. Unlike the gradient-descent-based
    models, KNN has no training phase beyond storing the data — all
    computation happens at prediction time.

    Parameters
    ----------
    n_neighbors : int, optional
        Number of nearest neighbors to use. Must be at least 1 and must
        not exceed the number of training samples.
    metric : {"euclidean", "chebyshev", "cityblock"}, optional
        Distance metric. See :doc:`/api-reference/core/distance-metrics` for
        formulas. Passed directly to :func:`scipy.spatial.distance.cdist`.
    weights : {"uniform", "distance"}, optional
        How neighbors are weighted when averaging their targets.
        "uniform" gives every neighbor equal weight; "distance" weights
        each neighbor by the inverse of its distance to the query point,
        so closer neighbors contribute more.

    Attributes
    ----------
    X_ : FeatureMatrix
        Copy of the training feature matrix, used at prediction time.
    y_ : RegressionTarget
        Copy of the training target values, used at prediction time.


    .. note::
        With weights="distance", a query point that exactly coincides
        with a training sample is handled by adding a small constant to
        every distance before inverting it, so a zero distance produces
        a very large but finite weight rather than a division-by-zero
        error.

    .. note::
        Because prediction requires computing distances to every stored
        training sample, KNN scales poorly to large datasets compared to
        parametric models like linear regression, whose prediction cost
        does not grow with the size of the training set.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.neighbors import KNNRegressor

        rng = np.random.default_rng(42)
        X = np.sort(rng.uniform(0, 10, size=(30, 1)), axis=0)
        y = np.sin(X.ravel()) + rng.normal(0, 0.1, size=30)

        model = KNNRegressor(n_neighbors=5).fit(X, y)
        X_line = np.linspace(0, 10, 200).reshape(-1, 1)
        y_line = model.predict(X_line)

        fig, ax = plt.subplots()
        ax.scatter(X, y, alpha=0.6, label="Training data")
        ax.plot(X_line, y_line, color="red", label="KNN prediction")
        ax.set_xlabel("X")
        ax.set_ylabel("y")
        ax.set_title("KNNRegressor fit (n_neighbors=5)")
        ax.legend(loc="best")
    """

    def _predict(self, X: FeatureMatrix, /) -> RegressionTarget:
        """Predict targets by averaging the n_neighbors nearest training targets.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        RegressionTarget
            Predicted continuous values of shape (n_samples,), computed as
            the (optionally distance-weighted) average of each query point's
            nearest neighbors' targets.
        """
        block_size = max(1, _MAX_BLOCK_ELEMENTS // self.X_.shape[0])
        blocks = [
            self._predict_block(X[start : start + block_size])
            for start in range(0, X.shape[0], block_size)
        ]
        return np.concatenate(blocks) if blocks else np.empty(0, dtype=self.y_.dtype)

    def _aggregate_block(
        self,
        dists: _FloatArray,
        neighbor_ind: _IntegerArray,
    ) -> RegressionTarget:
        """Average the targets of each row's neighbors, optionally weighted by distance.

        Parameters
        ----------
        dists : FloatArray
            Distances from every query point to every training sample, of
            shape (n_queries, n_samples).
        neighbor_ind : IntegerArray
            Indices of the n_neighbors nearest training samples of each query
            point, of shape (n_queries, n_neighbors).

        Returns
        -------
        RegressionTarget
            Predicted values of shape (n_queries,).
        """
        if self.weights == "uniform":
            return np.mean(self.y_[neighbor_ind], axis=1)
        neighbor_dist = np.take_along_axis(dists, neighbor_ind, axis=1)
        weights = 1 / (neighbor_dist + 1e-12)
        y_pred = np.average(self.y_[neighbor_ind], axis=1, weights=weights)
        return y_pred
