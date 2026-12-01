"""Abstract base classes for clustering estimators.

Defines the fit/fit_predict lifecycle shared by all clusterers,
including input validation and fit-state tracking. Concrete
clusterers implement _fit and _get_labels with their own algorithm.
PredictableClusterer additionally supports assigning cluster labels
to new, previously unseen samples via predict — not all clustering
algorithms support this (e.g. DBSCAN does not).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..validation.decorators import validate_data, validate_hyperparams
from .estimator import BaseEstimator

if TYPE_CHECKING:
    from typing import Self

    from ..dtypes import ClusterLabels, FeatureMatrix


class Clusterer(ABC, BaseEstimator):
    """Abstract base class for all pyml clusterers.

    Subclasses implement _fit (the clustering algorithm) and _get_labels
    (returning the cluster assignments computed during fit). The public
    fit/fit_predict methods handle input validation and fit-state
    tracking automatically.
    """

    @abstractmethod
    def _fit(self, X: FeatureMatrix, /) -> None:
        """Fit the clusterer to the given data.

        Subclasses implement the model-specific clustering logic here,
        typically storing per-sample cluster assignments for later retrieval
        via _get_labels. Input is already validated by the time this is
        called.

        The method must not read or write an attribute that ends in an
        underscore while it runs: it works on local values, and stores the
        fitted attributes together as its last step. ``fit`` records
        ``n_features_in_`` and ``is_fitted_`` only after this method returns,
        so a fit that raises leaves the estimator as it was before the call.

        Parameters
        ----------
        X : FeatureMatrix
            Data to cluster, of shape (n_samples, n_features).
        """

    @validate_hyperparams
    @validate_data(fit=True)
    def fit(self, X: FeatureMatrix, /) -> Self:
        """Validate input, fit the clusterer, and mark it as fitted.

        ``n_features_in_`` and ``is_fitted_`` are set only when the fit has
        succeeded. If it raises, the estimator keeps the state it had before
        the call.

        Parameters
        ----------
        X : FeatureMatrix
            Data to cluster, of shape (n_samples, n_features).

        Returns
        -------
        Self
            The fitted estimator instance.

        Raises
        ------
        ValueError
            If X is not 2D or contains NaN or infinity.
        TypeError
            If X is not of floating-point type.
        InvalidParameterError
            If a hyper-parameter has an invalid value.
        """
        self._fit(X)
        self._set_n_features(X)
        self.is_fitted_ = True
        return self

    @abstractmethod
    def _get_labels(self) -> ClusterLabels:
        """Return the cluster labels computed during fit.

        Subclasses implement this to expose whatever cluster assignments
        were computed and stored during _fit.

        Returns
        -------
        ClusterLabels
            Cluster index assigned to each sample seen during fit.
        """

    def fit_predict(self, X: FeatureMatrix, /) -> ClusterLabels:
        """Fit the clusterer to X and return the resulting cluster labels.

        Equivalent to calling fit(X) followed by retrieving the labels
        computed during fitting.

        Parameters
        ----------
        X : FeatureMatrix
            Data to cluster, of shape (n_samples, n_features).

        Returns
        -------
        ClusterLabels
            Cluster index assigned to each sample in X.
        """
        return self.fit(X)._get_labels()


class PredictableClusterer(Clusterer):
    """Base class for clusterers that can assign labels to new samples.

    Extends Clusterer with predict, for algorithms where a fitted model
    can meaningfully assign a cluster to previously unseen data (e.g.
    KMeans, via nearest centroid). Not suitable for algorithms without
    this notion (e.g. DBSCAN).
    """

    @abstractmethod
    def _predict(self, X: FeatureMatrix, /) -> ClusterLabels:
        """Assign a cluster label to new, previously unseen samples.

        Subclasses implement the model-specific assignment logic here.

        Parameters
        ----------
        X : FeatureMatrix
            New data of shape (n_samples, n_features).

        Returns
        -------
        ClusterLabels
            Cluster index assigned to each sample in X.
        """

    @validate_data()
    def predict(self, X: FeatureMatrix, /) -> ClusterLabels:
        """Validate input and assign cluster labels to new samples.

        Parameters
        ----------
        X : FeatureMatrix
            New data of shape (n_samples, n_features).

        Returns
        -------
        ClusterLabels
            Cluster index assigned to each sample in X.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.
        ValueError
            If X is not 2D or contains NaN or infinity.
        TypeError
            If X is not of floating-point type.
        ShapeMismatchError
            If X's feature count doesn't match the one seen during fit.
        """
        return self._predict(X)
