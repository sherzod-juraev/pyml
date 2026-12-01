"""Shared base class for random forests.

Holds the construction loop that every forest has in common: validating the
hyper-parameters, drawing a seed and a bootstrap sample for each tree, growing
the trees and storing them in ``estimators_``. Subclasses decide which kind of
tree the forest is made of and how the predictions of the trees are combined,
a vote of class probabilities for classification and an average for
regression.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np

from ..core.exceptions import InvalidParameterError
from ..core.protocols import _ForestTree
from ..core.validation.constraints import AnyOf, Bool, Choice, Integer, NonNegative, OrNone

if TYPE_CHECKING:
    from typing import Any, ClassVar

    import numpy.typing as npt

    from ..core.dtypes import FeatureMatrix
    from ..core.validation.constraints import Constraint


_MaxFeatureName = Literal["sqrt"]
_MaxFeatures = _MaxFeatureName | int | None
"""Names accepted by max_features besides an int or None."""


class _ForestBase[TreeT: _ForestTree, ScalarT: np.number[Any]](ABC):
    """Abstract base class for random forests.

    A random forest combines many decision trees that are each grown on a
    different view of the data. Two kinds of randomness make the trees differ:
    every tree is fitted on its own bootstrap sample of the rows when
    ``bootstrap`` is True, and, when ``max_features`` is smaller than the
    number of features, every node of a tree considers only a random subset of
    the features as split candidates. Combining the predictions of such
    decorrelated trees lowers the variance of a single deep tree and leaves its
    bias nearly unchanged.

    One ``random_state`` makes the whole forest reproducible. A generator
    seeded with it first draws a seed for every tree, which the tree uses for
    its feature sampling, and then the bootstrap indices of each tree in turn.

    Subclasses implement ``_make_tree`` to say which kind of tree the forest
    is made of, override ``_after_build`` when the forest needs something from
    the whole target, such as the classes of a classifier, and combine the
    predictions of the trees themselves.

    A fit changes the forest only when it has succeeded. The trees are grown
    into a local list, and ``estimators_`` and whatever ``_after_build`` sets
    are stored together at the end, so a fit that raises while the trees are
    grown leaves the previous forest as it was.

    Attributes
    ----------
    estimators_ : list
        The fitted trees, in the order they were grown, of length
        ``n_estimators``.

    .. note::
        The trees are fitted one after another, so the fit time grows
        linearly with ``n_estimators`` on top of the cost of a single tree.
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "n_estimators": Integer(minimum=1),
        "bootstrap": Bool(),
        "max_depth": Integer(minimum=0),
        "min_samples": Integer(minimum=1),
        "min_impurity_decrease": NonNegative(),
        "random_state": OrNone(Integer(minimum=0)),
        "max_features": AnyOf(OrNone(Integer(minimum=1)), Choice(get_args(_MaxFeatureName))),
    }

    def __init__(
        self,
        max_depth: int,
        n_estimators: int = 100,
        min_samples: int = 2,
        min_impurity_decrease: float = 1e-7,
        max_features: _MaxFeatures = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        """Initialize the forest and the tree-growth hyper-parameters.

        Parameters
        ----------
        max_depth : int
            Maximum depth of every tree; must be non-negative. Passed to each
            tree unchanged.
        n_estimators : int, optional
            Number of trees in the forest; must be at least 1. A forest of a
            single tree is allowed.
        min_samples : int, optional
            Minimum number of samples required to consider splitting a node
            of a tree; must be at least 1.
        min_impurity_decrease : float, optional
            Minimum impurity gain required to accept a split in a tree; must
            be non-negative.
        max_features : int, {"sqrt"} or None, optional
            Number of features drawn at random, without replacement, as split
            candidates at each node of every tree. An int must be at least 1
            and at most the number of features seen in fit. "sqrt" uses the
            integer part of the square root of the number of features. None
            uses every feature, so only the bootstrap decorrelates the trees.
            The default is the usual choice for classification; regression
            forests often use about a third of the features instead, which is
            set with an int.
        bootstrap : bool, optional
            If True, each tree is grown on a bootstrap sample: as many rows as
            the training set, drawn with replacement. If False, every tree
            sees the whole training set.
        random_state : int or None, optional
            Seed that makes the forest reproducible; must be non-negative. It
            controls the bootstrap samples and the feature sampling of the
            trees. None draws fresh randomness on every fit.
        """
        super().__init__()
        self.max_depth: int = max_depth
        self.n_estimators: int = n_estimators
        self.min_samples: int = min_samples
        self.min_impurity_decrease: float = min_impurity_decrease
        self.max_features: _MaxFeatures = max_features
        self.bootstrap: bool = bootstrap
        self.random_state: int | None = random_state

    def _resolve_max_features(self, n_features: int, /) -> int | None:
        """Turn max_features into the value handed to every tree.

        Parameters
        ----------
        n_features : int
            Number of features seen in fit.

        Returns
        -------
        int or None
            ``isqrt(n_features)`` for "sqrt", otherwise max_features as given
            (an int, or None for every feature).
        """
        if isinstance(self.max_features, str):
            return math.isqrt(n_features)
        return self.max_features

    @abstractmethod
    def _make_tree(self, random_state: int | None, max_features: int | None, /) -> TreeT:
        """Build one unfitted decision tree with the forest's tree parameters.

        Parameters
        ----------
        random_state : int or None
            Seed handed to the tree for its per-node feature sampling.
        max_features : int or None
            Number of candidate features per node, already resolved from the
            forest's max_features; None uses every feature.

        Returns
        -------
        _DecisionTreeBase
            An unfitted tree of the type the forest is made of, created with
            max_depth, min_samples, min_impurity_decrease and the given
            max_features and random_state.
        """

    def _after_build(self, y: npt.NDArray[ScalarT], /) -> None:  # noqa: B027
        """Set what the forest needs from the whole target, after the trees are grown.

        Called once per fit, after every tree is grown and just before
        ``estimators_`` is stored, so a fit that raises while the trees are
        grown does not change what a subclass sets here. A subclass overrides
        it to set what it needs from the whole target, such as the classes of
        a classifier. The default does nothing on purpose, so it is not
        abstract.

        Parameters
        ----------
        y : ClassificationTarget or RegressionTarget
            Target values of shape (n_samples,), the whole target and not a
            bootstrap sample.
        """

    def _fit(self, X: FeatureMatrix, y: npt.NDArray[ScalarT], /) -> None:
        """Grow the trees of the forest.

        One generator seeded with random_state first draws a seed for every
        tree. Then, for each tree in turn, the bootstrap indices are drawn when
        bootstrap is True, the tree is created with its seed, fitted on the
        sample and added to a local list. When every tree is grown,
        ``_after_build`` runs and then the list is stored in ``estimators_``,
        so a fit that fails while growing the trees keeps the previous forest.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        y : ClassificationTarget or RegressionTarget
            Target values of shape (n_samples,).

        Raises
        ------
        InvalidParameterError
            If max_features, once resolved, exceeds the number of features
            in X.
        """
        n_samples, n_features = X.shape
        resolved = self._resolve_max_features(n_features)
        if resolved is not None and resolved > n_features:
            raise InvalidParameterError(
                f"max_features={resolved} cannot exceed the number of features ({n_features})."
            )
        rng = np.random.default_rng(self.random_state)
        seeds = rng.integers(np.iinfo(np.int32).max, size=self.n_estimators)
        estimators: list[TreeT] = []
        for i in range(self.n_estimators):
            X_i, y_i = X, y
            if self.bootstrap:
                idx = rng.integers(n_samples, size=n_samples)
                X_i, y_i = X[idx], y[idx]
            tree = self._make_tree(int(seeds[i]), resolved)
            tree.fit(X_i, y_i)
            estimators.append(tree)
        self._after_build(y)
        self.estimators_ = estimators
