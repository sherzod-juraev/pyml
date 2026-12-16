"""Radius Neighbors classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import mode

from ..core.base import Classifier
from ..core.dtypes import ClassificationTarget
from ..core.validation.constraints import Integer, OrNone
from ._radius_base import _RadiusBase

if TYPE_CHECKING:
    from typing import ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix
    from ..core.validation.constraints import Constraint


_MAX_BLOCK_ELEMENTS = 1 << 22  # distances computed at once: about 32 MB of float64


class RadiusNeighborsClassifier(_RadiusBase[np.integer[Any], int], Classifier):
    r"""Radius Neighbors classification.

    Predicts a class label by finding all training samples within a
    fixed radius of each query point, and taking an (optionally
    distance-weighted) majority vote among their labels:

    .. math::
        \hat{y} = \arg\max_{c} \sum_{i \in N_r(x)} w_i \cdot \mathbb{1}(y_i = c)

    where :math:`N_r(x)` is the set of training samples within distance
    r (the radius) of the query point x, and w_i = 1 for uniform
    weighting or w_i = 1 / (d_i + \epsilon) for distance weighting.
    Unlike KNNClassifier, the number of neighbors considered varies per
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
        How neighbors are weighted when voting. "uniform" gives every
        neighbor one equal vote; "distance" weights each neighbor's vote
        by the inverse of its distance to the query point, so closer
        neighbors have more influence.
    outlier_label : int or None, optional
        Label to assign to a query point with no training samples within
        the radius. If None, such a query raises NoNeighborsError
        instead.

    Attributes
    ----------
    X_ : FeatureMatrix
        Copy of the training feature matrix, used at prediction time.
    y_ : ClassificationTarget
        Copy of the training class labels, used at prediction time.


    .. note::
        With weights="distance", a training sample at distance zero from the
        query point is handled by adding a small constant to every distance
        before inverting it, so its weight is very large but finite rather
        than a division-by-zero error.

    .. note::
        Because the number of neighbors per query point is not fixed,
        prediction cannot be fully vectorized the way KNNClassifier's
        can. The distances of a block of query points are computed at once,
        but the neighbors of each query point are then picked and voted on
        in a loop over the query points. This makes
        RadiusNeighborsClassifier slower than KNNClassifier for large
        numbers of queries.

    .. note::
        Choosing an appropriate radius depends heavily on the scale and
        density of the feature space. Too small a radius produces many
        outliers (no neighbors found); too large a radius includes
        distant, less relevant samples in every vote.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.neighbors import RadiusNeighborsClassifier

        rng = np.random.default_rng(42)
        n = 100
        X0 = rng.normal(loc=(-2, -2), scale=1.0, size=(n // 2, 2))
        X1 = rng.normal(loc=(2, 2), scale=1.0, size=(n // 2, 2))
        X = np.vstack([X0, X1])
        y = np.array([0] * (n // 2) + [1] * (n // 2))

        model = RadiusNeighborsClassifier(radius=2.0, outlier_label=-1).fit(X, y)

        xx, yy = np.meshgrid(
            np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 100),
            np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 100),
        )
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        preds = model.predict(grid).reshape(xx.shape)

        fig, ax = plt.subplots()
        ax.contourf(xx, yy, preds, levels=2, cmap="RdBu", alpha=0.5)
        ax.scatter(X0[:, 0], X0[:, 1], label="Class 0", edgecolor="k")
        ax.scatter(X1[:, 0], X1[:, 1], label="Class 1", edgecolor="k")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_title("RadiusNeighborsClassifier decision boundary (radius=2.0)")
        ax.legend(loc="best")
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "outlier_label": OrNone(Integer()),
    }

    def _predict(self, X: FeatureMatrix, /) -> ClassificationTarget:
        """Predict labels by a majority vote among training labels within the radius.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        ClassificationTarget
            Predicted labels of shape (n_samples,), computed as the
            (optionally distance-weighted) majority vote among each query
            point's neighbors within the radius.

        Raises
        ------
        NoNeighborsError
            If a query point has no training samples within the radius and
            outlier_label is None.
        """
        y_pred = np.empty(X.shape[0], dtype=self.y_.dtype)
        block_size = max(1, _MAX_BLOCK_ELEMENTS // self.X_.shape[0])
        for start in range(0, X.shape[0], block_size):
            stop = start + block_size
            y_pred[start:stop] = self._predict_block(X[start:stop])
        return y_pred

    def _aggregate_point(
        self,
        values: ClassificationTarget,
        distances: npt.NDArray[np.floating[Any]],
    ) -> Any:
        """Take the (optionally distance-weighted) majority vote of one point's neighbors.

        Parameters
        ----------
        values : ClassificationTarget
            Labels of the training samples within the radius.
        distances : FloatArray
            Distances from the query point to those training samples.

        Returns
        -------
        int
            Predicted label of the query point.
        """
        if self.weights == "uniform":
            return mode(values, keepdims=False).mode
        weights = 1 / (distances + 1e-10)
        uniq_labels, inverse = np.unique(values, return_inverse=True)
        votes = np.bincount(inverse, weights=weights)
        return uniq_labels[np.argmax(votes)]
