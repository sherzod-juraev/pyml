"""Tests for the Clusterer and PredictableClusterer abstract base classes."""

from typing import Any, ClassVar

import numpy as np
import pytest

from pyml.core.base import Clusterer, PredictableClusterer
from pyml.core.exceptions import InvalidParameterError, NotFittedError
from pyml.core.validation.constraints import Constraint, Positive


class _DummyClusterer(Clusterer):
    """Assigns every sample to cluster 0."""

    def _fit(self, X):
        self._labels = np.zeros(X.shape[0], dtype=np.int64)

    def _get_labels(self):
        return self._labels


class _DummyPredictableClusterer(PredictableClusterer):
    """Assigns every sample to cluster 0, including new samples."""

    def _fit(self, X):
        self._labels = np.zeros(X.shape[0], dtype=np.int64)

    def _get_labels(self):
        return self._labels

    def _predict(self, X):
        return np.zeros(X.shape[0], dtype=np.int64)


class _FailingClusterer(_DummyClusterer):
    """Raises inside _fit while ``fail`` is True."""

    fail = False

    def _fit(self, X) -> None:
        if self.fail:
            raise RuntimeError("boom")


class _BadParamsClusterer(_DummyClusterer):
    """Has a default value that violates the constraint of its hyper-parameter."""

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {"alpha": Positive()}

    def __init__(self, alpha: float = -1.0) -> None:
        super().__init__()
        self.alpha = alpha


class _BadParamsPredictableClusterer(_DummyPredictableClusterer):
    """Has a default value that violates the constraint of its hyper-parameter."""

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {"alpha": Positive()}

    def __init__(self, alpha: float = -1.0) -> None:
        super().__init__()
        self.alpha = alpha


@pytest.fixture
def clusterer():
    return _DummyClusterer()


@pytest.fixture
def predictable_clusterer():
    return _DummyPredictableClusterer()


class TestAbstractness:
    def test_cannot_instantiate_clusterer_directly(self):
        with pytest.raises(TypeError):
            Clusterer()  # type: ignore[abstract]

    def test_cannot_instantiate_predictable_clusterer_directly(self):
        with pytest.raises(TypeError):
            PredictableClusterer()  # type: ignore[abstract]


class TestFit:
    def test_sets_is_fitted_true(self, clusterer, rng):
        X = rng.random((10, 3))
        clusterer.fit(X)
        assert clusterer.is_fitted_ is True

    def test_returns_self(self, clusterer, rng):
        X = rng.random((10, 3))
        result = clusterer.fit(X)
        assert result is clusterer

    def test_rejects_invalid_x(self, clusterer, rng):
        X = rng.random(10)  # 1D, invalid
        with pytest.raises(ValueError, match="2D"):
            clusterer.fit(X)

    def test_failure_in_fit_keeps_the_previous_n_features(self, rng):
        model = _FailingClusterer()
        model.fit(rng.random((10, 3)))
        model.fail = True

        with pytest.raises(RuntimeError, match="boom"):
            model.fit(rng.random((10, 5)))

        assert model.n_features_in_ == 3
        assert model.is_fitted_ is True

    def test_failure_in_first_fit_leaves_n_features_unset(self, rng):
        model = _FailingClusterer()
        model.fail = True

        with pytest.raises(RuntimeError, match="boom"):
            model.fit(rng.random((10, 3)))

        assert not hasattr(model, "n_features_in_")
        assert model.is_fitted_ is False


class TestValidateParams:
    def test_rejects_invalid_hyperparameters(self, rng):
        X = rng.random((10, 3))

        with pytest.raises(InvalidParameterError):
            _BadParamsClusterer().fit(X)

    def test_is_checked_before_the_data(self, rng):
        X = rng.random(10)  # 1D, invalid

        with pytest.raises(InvalidParameterError):
            _BadParamsClusterer().fit(X)

    def test_failed_fit_leaves_the_estimator_untouched(self, rng):
        X = rng.random((10, 3))
        model = _BadParamsClusterer()

        with pytest.raises(InvalidParameterError):
            model.fit(X)

        assert model.is_fitted_ is False
        assert not hasattr(model, "n_features_in_")
        assert not hasattr(model, "_labels")

    def test_checks_each_constraint_once_per_fit(self, rng, monkeypatch):
        X = rng.random((10, 3))
        model = _BadParamsClusterer(alpha=1.0)
        calls = []
        monkeypatch.setattr(
            model._param_constraints["alpha"],
            "check",
            lambda name, value: calls.append((name, value)),
        )

        model.fit(X)

        assert calls == [("alpha", 1.0)]

    def test_fit_predict_checks_the_hyperparameters_too(self, rng):
        X = rng.random((10, 3))

        with pytest.raises(InvalidParameterError):
            _BadParamsClusterer().fit_predict(X)

    def test_predictable_clusterer_inherits_the_check(self, rng):
        X = rng.random((10, 3))

        with pytest.raises(InvalidParameterError):
            _BadParamsPredictableClusterer().fit(X)


class TestFitPredict:
    def test_returns_labels_for_each_sample(self, clusterer, rng):
        X = rng.random((10, 3))
        labels = clusterer.fit_predict(X)
        assert labels.shape == (10,)
        assert np.all(labels == 0)

    def test_sets_is_fitted_true(self, clusterer, rng):
        X = rng.random((10, 3))
        clusterer.fit_predict(X)
        assert clusterer.is_fitted_ is True


class TestPredictableClustererPredict:
    def test_raises_not_fitted_before_fit(self, predictable_clusterer, rng):
        X = rng.random((5, 3))
        with pytest.raises(NotFittedError):
            predictable_clusterer.predict(X)

    def test_returns_labels_after_fit(self, predictable_clusterer, rng):
        X_train = rng.random((10, 3))
        predictable_clusterer.fit(X_train)

        X_test = rng.random((5, 3))
        labels = predictable_clusterer.predict(X_test)
        assert labels.shape == (5,)
        assert np.all(labels == 0)

    def test_rejects_invalid_x(self, predictable_clusterer, rng):
        X_train = rng.random((10, 3))
        predictable_clusterer.fit(X_train)

        X_test = rng.random(5)  # 1D, invalid
        with pytest.raises(ValueError, match="2D"):
            predictable_clusterer.predict(X_test)
