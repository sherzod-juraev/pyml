"""Decision tree classifier fit via recursive Gini-impurity splitting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.base import Classifier
from ..core.validation.decorators import validate_data
from ._base import _DecisionTreeBase, _Node

if TYPE_CHECKING:
    import numpy.typing as npt

    from ..core.dtypes import ClassificationTarget, FeatureMatrix

    _FloatArray = npt.NDArray[np.floating[Any]]


class DecisionTreeClassifier(_DecisionTreeBase[np.integer[Any]], Classifier):
    r"""Decision tree classifier fit via recursive splitting.

    .. versionchanged:: 0.4.6
        Added ``classes_`` and ``predict_proba``.

    At each node, the split that most reduces Gini impurity is chosen.
    For a node with class proportions :math:`p_1, \dots, p_k`:

    .. math::
        Gini = 1 - \sum_{i=1}^{k} p_i^2

    Gini is 0 when a node is pure (all samples share one class) and is
    largest, :math:`1 - 1/k`, when all k classes have equal shares, which
    is 0.5 for two classes. Each leaf predicts
    the majority class among the samples that reach it, and
    ``predict_proba`` returns the share of each class among those
    samples.

    Parameters
    ----------
    max_depth : int
        Maximum depth of the tree; must be non-negative. Splitting stops
        once a node reaches this depth, regardless of impurity. A depth of 0
        gives a tree made of a single leaf.
    min_samples : int, optional
        Minimum number of samples required to consider splitting a node;
        must be at least 1. Nodes with fewer samples become leaves.
    min_impurity_decrease : float, optional
        Minimum impurity gain required to accept a split. A candidate
        split whose gain falls below this becomes a leaf instead. Must
        be non-negative.
    max_features : int or None, optional
        Number of features drawn at random, without replacement, as split
        candidates at each node; must be at least 1 and at most the number
        of features seen in fit. None, or the number of features itself,
        uses every feature and makes the tree deterministic.
    random_state : int or None, optional
        Seed for the generator that draws the candidate features; must be
        non-negative. Only used when max_features is smaller than the
        number of features. None draws a fresh seed on every fit.

    Attributes
    ----------
    tree_ : _Node
        Root node of the fitted tree.
    classes_ : ClassificationTarget
        Sorted class labels seen in fit, of shape (n_classes,). The columns
        of ``predict_proba`` follow this order.


    .. note::
        Splitting is exhaustive: for every candidate feature, the point
        halfway between each two distinct consecutive values is tried as a
        threshold. The samples are sorted by the feature once per node and
        the impurity of every threshold comes from cumulative sums, so very
        large datasets or deep trees can still be slow to fit. A smaller
        max_features makes each node proportionally cheaper.

    .. plot::

        import numpy as np
        import matplotlib.pyplot as plt
        from pyml.tree import DecisionTreeClassifier

        rng = np.random.default_rng(42)
        X0 = rng.normal(loc=(-2, -2), scale=1.0, size=(50, 2))
        X1 = rng.normal(loc=(2, 2), scale=1.0, size=(50, 2))
        X = np.vstack([X0, X1])
        y = np.array([0] * 50 + [1] * 50)

        model = DecisionTreeClassifier(max_depth=3).fit(X, y)

        xx, yy = np.meshgrid(
            np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
            np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200),
        )
        grid_pred = model.predict(np.c_[xx.ravel(), yy.ravel()])

        fig, ax = plt.subplots()
        ax.contourf(xx, yy, grid_pred.reshape(xx.shape), alpha=0.3, cmap="coolwarm")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k")
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.set_title("DecisionTreeClassifier decision boundary (max_depth=3)")
    """

    def _split_quality(self, y: ClassificationTarget, /) -> float:
        r"""Compute the Gini impurity of this node's class distribution.

        .. math::
            Gini = 1 - \sum_{i=1}^{k} p_i^2

        Parameters
        ----------
        y : ClassificationTarget
            Targets at this node, of shape (n_samples,).

        Returns
        -------
        float
            The Gini impurity, in [0, 1). 0.0 for an empty or pure node.
        """
        if y.shape[0] == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / y.shape[0]
        return float(1.0 - np.sum(probabilities**2))

    def _leaf_node(self, y: ClassificationTarget, /) -> int | float:
        """Compute the majority class among the targets at a leaf.

        Parameters
        ----------
        y : ClassificationTarget
            Targets at this leaf, of shape (n_samples,).

        Returns
        -------
        int or float
            The most frequent class label in `y`.
        """
        vals, counts = np.unique(y, return_counts=True)
        return int(vals[np.argmax(counts)])

    def _before_build(self, y: ClassificationTarget, /) -> ClassificationTarget:
        """Return the classes, the order in which the leaves count the classes.

        The classes are the context of the build: they go down to the leaves
        and to the split search, and are stored in ``classes_`` only when the
        tree is complete, see ``_after_build``.

        Parameters
        ----------
        y : ClassificationTarget
            Class labels of shape (n_samples,).

        Returns
        -------
        ClassificationTarget
            The sorted distinct labels of y.
        """
        return np.unique(y)

    def _after_build(self, context: ClassificationTarget, /) -> None:
        """Store the classes of the build in ``classes_``.

        It runs together with the store of the tree, so a fit that fails keeps
        the previous classes.

        Parameters
        ----------
        context : ClassificationTarget
            The classes that ``_before_build`` returned.
        """
        self.classes_ = context

    def _make_leaf(self, y: ClassificationTarget, context: ClassificationTarget, /) -> _Node:
        """Create a leaf that also counts the samples of each class.

        Parameters
        ----------
        y : ClassificationTarget
            Class labels at this leaf, of shape (n_samples,).
        context : ClassificationTarget
            The classes of the build, sorted, of shape (n_classes,).

        Returns
        -------
        _Node
            A leaf holding the majority class and, in ``counts``, the number
            of samples of each class of the context.
        """
        leaf = super()._make_leaf(y, context)
        # searchsorted maps each label to its position in the classes (which are sorted);
        # minlength keeps a column of zeros for classes absent from this leaf.
        leaf.counts = np.bincount(np.searchsorted(context, y), minlength=context.shape[0])
        return leaf

    @validate_data()
    def predict_proba(self, X: FeatureMatrix, /) -> _FloatArray:
        """Predict the class probabilities for each sample.

        The probabilities of a sample are the shares of the classes among the
        training samples in the leaf it reaches, so a pure leaf gives 0 and 1.
        The class with the largest share is the one ``predict`` returns, and
        on a tie both give the smallest label. Validates the input, then
        delegates to ``_predict_proba``.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        FloatArray
            Class probabilities of shape (n_samples, n_classes). The columns
            follow ``classes_`` and every row sums to 1.

        Raises
        ------
        NotFittedError
            If the model has not been fitted yet.
        ValueError
            If X is not 2D, or contains NaN or infinite values.
        TypeError
            If X's dtype is not floating-point.
        ShapeMismatchError
            If X has a different number of features than seen in fit.
        """
        return self._predict_proba(X)

    def _predict_proba(self, X: FeatureMatrix, /) -> _FloatArray:
        """Compute the class probabilities of each sample from its leaf.

        Does no input validation: it is called by ``predict_proba`` after the
        checks.

        Parameters
        ----------
        X : FeatureMatrix
            Input data of shape (n_samples, n_features).

        Returns
        -------
        FloatArray
            Class probabilities of shape (n_samples, n_classes).
        """
        leaf_counts = self._flat.counts
        # A classifier always fills counts in fit; the assert is only for mypy (not None).
        assert leaf_counts is not None

        # Class counts of each sample's leaf, normalized to shares (each row sums to 1).
        # A leaf holds at least one training sample, so the division is never by zero.
        final_counts = leaf_counts[self._apply(X)].astype(np.float64)

        probabilities = final_counts / final_counts.sum(axis=1, keepdims=True)
        return probabilities

    def _impurity_from_counts(
        self, counts: _FloatArray, n: npt.NDArray[np.integer[Any]], /
    ) -> _FloatArray:
        r"""Compute the Gini impurity of several nodes from their class counts.

        .. math::
            Gini = 1 - \sum_{i=1}^{k} p_i^2, \qquad p_i = \frac{counts_i}{n}

        Parameters
        ----------
        counts : FloatArray
            Number of samples of each class in each node, of shape
            (n_nodes, n_classes).
        n : numpy.ndarray of int
            Number of samples in each node, of shape (n_nodes, 1).

        Returns
        -------
        FloatArray
            The Gini impurity of each node, of shape (n_nodes,).
        """
        p = counts / n
        impurity: _FloatArray = 1.0 - np.sum(p**2, axis=-1)
        return impurity

    def _weighted_child_impurity(
        self,
        y_sorted: ClassificationTarget,
        w_left: _FloatArray,
        w_right: _FloatArray,
        context: ClassificationTarget,
        /,
    ) -> _FloatArray:
        """Compute the weighted Gini impurity of every split of one feature.

        A cumulative sum of the one-hot class indicators gives the class
        counts of the left child for every split at once. The counts of the
        right child are the totals minus the left counts. A class that does
        not occur at the node has a count of 0 and does not change the
        impurity.

        Parameters
        ----------
        y_sorted : ClassificationTarget
            Class labels ordered by the feature's value, of shape
            (n_samples,).
        w_left : FloatArray
            Share of the samples that go left in each split, of shape
            (n_samples - 1,).
        w_right : FloatArray
            Share of the samples that go right in each split, of shape
            (n_samples - 1,).
        context : ClassificationTarget
            The classes of the build, sorted, of shape (n_classes,).

        Returns
        -------
        FloatArray
            The weighted sum of the two child Gini impurities of each split,
            of shape (n_samples - 1,).
        """
        onehot = y_sorted[:, None] == context
        cum = np.cumsum(onehot, axis=0).astype(np.float64)
        total = cum[-1]
        left = cum[:-1]
        right = total - left
        n_left = np.arange(1, y_sorted.shape[0])[:, None]
        n_right = y_sorted.shape[0] - n_left
        g_left = self._impurity_from_counts(left, n_left)
        g_right = self._impurity_from_counts(right, n_right)
        return w_left * g_left + w_right * g_right
