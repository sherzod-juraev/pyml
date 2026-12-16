"""K-Nearest Neighbors classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import mode

from ..core.base import Classifier
from ..core.dtypes import ClassificationTarget
from ._knn_base import _KNNBase

if TYPE_CHECKING:
    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix

    _FloatArray = npt.NDArray[np.floating[Any]]
    _IntegerArray = npt.NDArray[np.integer[Any]]

_MAX_BLOCK_ELEMENTS = 1 << 22  # distances computed at once: about 32 MB of float64


class KNNClassifier(_KNNBase[np.integer[Any]], Classifier):
    r"""K-Nearest Neighbors classification.

    Predicts a class label by finding the n_neighbors closest training
    samples (by the given distance metric) to each query point, and
    taking an (optionally distance-weighted) majority vote among their
    labels:

    .. math::
        \hat{y} = \arg\max_{c} \sum_{i \in N_k(x)} w_i \cdot \mathbb{1}(y_i = c)

    where :math:`N_k(x)` is the set of the k training samples closest to
    the query point x, and w_i = 1 for uniform weighting or
    w_i = 1 / (d_i + \epsilon) for distance weighting. Unlike the
    gradient-descent-based models, KNN has no training phase beyond
    storing the data — all computation happens at prediction time.

    Parameters
    ----------
    n_neighbors : int, optional
        Number of nearest neighbors to use. Must be at least 1 and must
        not exceed the number of training samples.
    metric : {"euclidean", "chebyshev", "cityblock"}, optional
        Distance metric. See :doc:`/api-reference/core/distance-metrics` for
        formulas. Passed directly to :func:`scipy.spatial.distance.cdist`.
    weights : {"uniform", "distance"}, optional
        How neighbors are weighted when voting. "uniform" gives every
        neighbor one equal vote; "distance" weights each neighbor's vote
        by the inverse of its distance to the query point, so closer
        neighbors have more influence.

    Attributes
    ----------
    X_ : FeatureMatrix
        Copy of the training feature matrix, used at prediction time.
    y_ : ClassificationTarget
        Copy of the training class labels, used at prediction time.
    classes_ : ClassificationTarget
        Sorted array of the unique class labels seen during fit.


    .. note::
        With weights="distance", a query point that exactly coincides
        with a training sample is handled by adding a small constant to
        every distance before inverting it, so a zero distance produces
        a very large but finite weight rather than a division-by-zero
        error.

    .. note::
        Because prediction requires computing distances to every stored
        training sample, KNN scales poorly to large datasets compared to
        parametric models like logistic regression, whose prediction
        cost does not grow with the size of the training set.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.neighbors import KNNClassifier

        rng = np.random.default_rng(42)
        n = 100
        X0 = rng.normal(loc=(-2, -2), scale=1.0, size=(n // 2, 2))
        X1 = rng.normal(loc=(2, 2), scale=1.0, size=(n // 2, 2))
        X = np.vstack([X0, X1])
        y = np.array([0] * (n // 2) + [1] * (n // 2))

        model = KNNClassifier(n_neighbors=5).fit(X, y)

        xx, yy = np.meshgrid(
            np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
            np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200),
        )
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        preds = model.predict(grid).reshape(xx.shape)

        fig, ax = plt.subplots()
        ax.contourf(xx, yy, preds, levels=1, cmap="RdBu", alpha=0.5)
        ax.scatter(X0[:, 0], X0[:, 1], label="Class 0", edgecolor="k")
        ax.scatter(X1[:, 0], X1[:, 1], label="Class 1", edgecolor="k")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_title("KNNClassifier decision boundary (n_neighbors=5)")
        ax.legend(loc="best")
    """

    def _fit(self, X: FeatureMatrix, y: ClassificationTarget, /) -> None:
        """Check n_neighbors, store the training data and record the class labels.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : ClassificationTarget
            Class labels of shape (n_samples,).

        Raises
        ------
        InvalidParameterError
            If n_neighbors exceeds the number of training samples.
        """
        super()._fit(X, y)
        self.classes_ = np.unique(y)

    def _aggregate_block(
        self,
        dists: _FloatArray,
        neighbor_ind: _IntegerArray,
    ) -> ClassificationTarget:
        """Take the (optionally distance-weighted) majority vote of each row's neighbors.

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
        ClassificationTarget
            Predicted labels of shape (n_queries,).
        """
        if self.weights == "uniform":
            result = mode(self.y_[neighbor_ind], axis=1, keepdims=False)
            return np.asarray(result.mode)
        neighbor_dist = np.take_along_axis(dists, neighbor_ind, axis=1)
        neighbor_labels = self.y_[neighbor_ind]
        weights = 1 / (neighbor_dist + 1e-10)
        class_scores = np.empty((neighbor_ind.shape[0], len(self.classes_)))
        for index, label in enumerate(self.classes_):
            class_scores[:, index] = np.sum(weights * (neighbor_labels == label), axis=1)
        predicted_idx = np.argmax(class_scores, axis=1)
        return self.classes_[predicted_idx]

    def _predict(self, X: FeatureMatrix, /) -> ClassificationTarget:
        """Predict labels by a majority vote among the n_neighbors nearest training labels.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        ClassificationTarget
            Predicted labels of shape (n_samples,), computed as the
            (optionally distance-weighted) majority vote among each query
            point's nearest neighbors' labels.
        """
        y_pred = np.empty(X.shape[0], dtype=self.y_.dtype)
        block_size = max(1, _MAX_BLOCK_ELEMENTS // self.X_.shape[0])
        for start in range(0, X.shape[0], block_size):
            stop = start + block_size
            y_pred[start:stop] = self._predict_block(X[start:stop])
        return y_pred
