"""Radius Neighbors regression."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.base import Regressor
from ..core.dtypes import RegressionTarget
from ..core.validation.constraints import Finite, OrNone
from ._radius_base import _RadiusBase

if TYPE_CHECKING:
    from typing import ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix
    from ..core.validation.constraints import Constraint


_MAX_BLOCK_ELEMENTS = 1 << 22  # distances computed at once: about 32 MB of float64


class RadiusNeighborsRegressor(_RadiusBase[np.floating[Any], float], Regressor):
    r"""Radius Neighbors regression.

    Predicts a continuous target by finding all training samples within
    a fixed radius of each query point, and averaging their target
    values:

    .. math::
        \hat{y} = \frac{\sum_{i \in N_r(x)} w_i \cdot y_i}{\sum_{i \in N_r(x)} w_i}

    where :math:`N_r(x)` is the set of training samples within distance
    r (the radius) of the query point x, and w_i = 1 for uniform
    weighting or w_i = 1 / (d_i + \epsilon) for distance weighting.
    Unlike KNNRegressor, the number of neighbors considered varies per
    query point depending on how many training samples fall within the
    radius — it is not fixed.

    Parameters
    ----------
    radius : float, optional
        Radius within which training samples are considered neighbors.
        Must be positive and finite.
    metric : {"euclidean", "chebyshev", "cityblock"}, optional
        Distance metric. See :doc:`/api-reference/core/distance-metrics` for
        formulas. Passed directly to :func:`scipy.spatial.distance.cdist`.
    weights : {"uniform", "distance"}, optional
        How neighbors are weighted when averaging their targets.
        "uniform" gives every neighbor equal weight; "distance" weights
        each neighbor by the inverse of its distance to the query point,
        so closer neighbors contribute more.
    outlier_label : float or None, optional
        Value to assign to a query point with no training samples within
        the radius. If None, such a query raises NoNeighborsError
        instead.

    Attributes
    ----------
    X_ : FeatureMatrix
        Copy of the training feature matrix, used at prediction time.
    y_ : RegressionTarget
        Copy of the training target values, used at prediction time.


    .. note::
        With weights="distance", a training sample at distance zero from the
        query point is handled by adding a small constant to every distance
        before inverting it, so its weight is very large but finite rather
        than a division-by-zero error.

    .. note::
        Because the number of neighbors per query point is not fixed,
        prediction cannot be fully vectorized the way KNNRegressor's can.
        The distances of a block of query points are computed at once, but
        the neighbors of each query point are then picked and averaged in a
        loop over the query points. This makes RadiusNeighborsRegressor
        slower than KNNRegressor for large numbers of queries.

    .. note::
        Choosing an appropriate radius depends heavily on the scale and
        density of the feature space. Too small a radius produces many
        outliers (no neighbors found); too large a radius includes
        distant, less relevant samples in every prediction.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.neighbors import RadiusNeighborsRegressor

        rng = np.random.default_rng(42)
        X = np.sort(rng.uniform(0, 10, size=(30, 1)), axis=0)
        y = np.sin(X.ravel()) + rng.normal(0, 0.1, size=30)

        model = RadiusNeighborsRegressor(radius=1.5).fit(X, y)
        X_line = np.linspace(0, 10, 200).reshape(-1, 1)
        y_line = model.predict(X_line)

        fig, ax = plt.subplots()
        ax.scatter(X, y, alpha=0.6, label="Training data")
        ax.plot(X_line, y_line, color="red", label="Radius Neighbors prediction")
        ax.set_xlabel("X")
        ax.set_ylabel("y")
        ax.set_title("RadiusNeighborsRegressor fit (radius=1.5)")
        ax.legend(loc="best")
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "outlier_label": OrNone(Finite()),
    }

    def _predict(self, X: FeatureMatrix, /) -> RegressionTarget:
        """Predict targets by averaging training targets within the radius.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        RegressionTarget
            Predicted continuous values of shape (n_samples,), computed as
            the (optionally distance-weighted) average of each query point's
            targets within the radius.

        Raises
        ------
        NoNeighborsError
            If a query point has no training samples within the radius and
            outlier_label is None.
        """
        y_pred = np.empty(shape=X.shape[0], dtype=self.y_.dtype)
        block_size = max(1, _MAX_BLOCK_ELEMENTS // self.X_.shape[0])
        for start in range(0, X.shape[0], block_size):
            stop = start + block_size
            y_pred[start:stop] = self._predict_block(X[start:stop])
        return y_pred

    def _aggregate_point(
        self,
        values: RegressionTarget,
        distances: npt.NDArray[np.floating[Any]],
    ) -> np.floating[Any]:
        """Average the targets of one point's neighbors, optionally weighted by distance.

        Parameters
        ----------
        values : RegressionTarget
            Targets of the training samples within the radius.
        distances : FloatArray
            Distances from the query point to those training samples.

        Returns
        -------
        float
            Predicted value of the query point.
        """
        if self.weights == "uniform":
            return np.mean(values)
        weights = 1 / (distances + 1e-10)
        return np.average(values, weights=weights)
