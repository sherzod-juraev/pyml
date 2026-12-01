"""Tests for the Classifier abstract base class."""

from typing import Any, ClassVar

import numpy as np
import pytest

from pyml.core.base import Classifier
from pyml.core.exceptions import InvalidParameterError, NotFittedError, ShapeMismatchError
from pyml.core.validation.constraints import Constraint, Positive
from pyml.metrics import accuracy_score


class _DummyClassifier(Classifier):
    """Always predicts the most frequent label seen during fit."""

    def _fit(self, X, y):
        values, counts = np.unique(y, return_counts=True)
        self._majority_label = int(values[np.argmax(counts)])

    def _predict(self, X):
        return np.full(X.shape[0], self._majority_label, dtype=np.int64)


class _FailingClassifier(_DummyClassifier):
    """Raises inside _fit while ``fail`` is True."""

    fail = False

    def _fit(self, X, y) -> None:
        if self.fail:
            raise RuntimeError("boom")


class _BadParamsClassifier(_DummyClassifier):
    """Has a default value that violates the constraint of its hyper-parameter."""

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {"alpha": Positive()}

    def __init__(self, alpha: float = -1.0) -> None:
        super().__init__()
        self.alpha = alpha


@pytest.fixture
def classifier():
    return _DummyClassifier()


class TestAbstractness:
    def test_cannot_instantiate_classifier_directly(self):
        with pytest.raises(TypeError):
            Classifier()  # type: ignore[abstract]


class TestFit:
    def test_sets_is_fitted_true(self, classifier, rng):
        X = rng.random((10, 3))
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        classifier.fit(X, y)
        assert classifier.is_fitted_ is True

    def test_returns_self(self, classifier, rng):
        X = rng.random((10, 3))
        y = np.zeros(10, dtype=np.int64)
        result = classifier.fit(X, y)
        assert result is classifier

    def test_calls_underlying_fit_logic(self, classifier, rng):
        X = rng.random((5, 3))
        y = np.array([0, 1, 1, 1, 0], dtype=np.int64)
        classifier.fit(X, y)
        assert classifier._majority_label == 1

    def test_rejects_invalid_x(self, classifier, rng):
        X = rng.random(10)  # 1D, invalid
        y = np.zeros(10, dtype=np.int64)
        with pytest.raises(ValueError, match="2D"):
            classifier.fit(X, y)

    def test_rejects_invalid_y(self, classifier, rng):
        X = rng.random((10, 3))
        y = rng.random(10)  # floating, invalid for labels
        with pytest.raises(TypeError, match="integers"):
            classifier.fit(X, y)

    def test_rejects_mismatched_samples(self, classifier, rng):
        X = rng.random((10, 3))
        y = np.zeros(5, dtype=np.int64)
        with pytest.raises(ShapeMismatchError):
            classifier.fit(X, y)

    def test_failure_in_fit_keeps_the_previous_n_features(self, rng):
        model = _FailingClassifier()
        model.fit(rng.random((10, 3)), np.arange(10) % 2)
        model.fail = True

        with pytest.raises(RuntimeError, match="boom"):
            model.fit(rng.random((10, 5)), np.arange(10) % 2)

        assert model.n_features_in_ == 3
        assert model.is_fitted_ is True

    def test_failure_in_first_fit_leaves_n_features_unset(self, rng):
        model = _FailingClassifier()
        model.fail = True

        with pytest.raises(RuntimeError, match="boom"):
            model.fit(rng.random((10, 3)), np.arange(10) % 2)

        assert not hasattr(model, "n_features_in_")
        assert model.is_fitted_ is False


class TestValidateParams:
    def test_rejects_invalid_hyperparameters(self, rng):
        X = rng.random((10, 3))
        y = np.zeros(10, dtype=np.int64)

        with pytest.raises(InvalidParameterError):
            _BadParamsClassifier().fit(X, y)

    def test_is_checked_before_the_data(self, rng):
        X = rng.random(10)  # 1D, invalid
        y = np.zeros(10, dtype=np.int64)

        with pytest.raises(InvalidParameterError):
            _BadParamsClassifier().fit(X, y)

    def test_failed_fit_leaves_the_estimator_untouched(self, rng):
        X = rng.random((10, 3))
        y = np.zeros(10, dtype=np.int64)
        model = _BadParamsClassifier()

        with pytest.raises(InvalidParameterError):
            model.fit(X, y)

        assert model.is_fitted_ is False
        assert not hasattr(model, "n_features_in_")
        assert not hasattr(model, "_majority_label")

    def test_checks_each_constraint_once_per_fit(self, rng, monkeypatch):
        X = rng.random((10, 3))
        y = np.zeros(10, dtype=np.int64)
        model = _BadParamsClassifier(alpha=1.0)
        calls = []
        monkeypatch.setattr(
            model._param_constraints["alpha"],
            "check",
            lambda name, value: calls.append((name, value)),
        )

        model.fit(X, y)

        assert calls == [("alpha", 1.0)]


class TestPredict:
    def test_raises_not_fitted_before_fit(self, classifier, rng):
        X = rng.random((5, 3))
        with pytest.raises(NotFittedError):
            classifier.predict(X)

    def test_returns_predictions_after_fit(self, classifier, rng):
        X_train = rng.random((10, 3))
        y_train = np.ones(10, dtype=np.int64)
        classifier.fit(X_train, y_train)

        X_test = rng.random((5, 3))
        predictions = classifier.predict(X_test)
        assert predictions.shape == (5,)
        assert np.all(predictions == 1)

    def test_rejects_invalid_x(self, classifier, rng):
        X_train = rng.random((10, 3))
        y_train = np.zeros(10, dtype=np.int64)
        classifier.fit(X_train, y_train)

        X_test = rng.random(5)  # 1D, invalid
        with pytest.raises(ValueError, match="2D"):
            classifier.predict(X_test)


class TestScore:
    def test_matches_accuracy_score(self, classifier, rng):
        X_train = rng.random((10, 3))
        y_train = np.array([0, 1] * 5, dtype=np.int64)
        classifier.fit(X_train, y_train)

        X_test = rng.random((5, 3))
        y_test = np.array([0, 1, 0, 1, 1], dtype=np.int64)
        expected = accuracy_score(y_test, classifier.predict(X_test))
        assert classifier.score(X_test, y_test) == pytest.approx(expected)
