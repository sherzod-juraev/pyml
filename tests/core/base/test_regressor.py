"""Tests for the Regressor abstract base class."""

from typing import Any, ClassVar

import numpy as np
import pytest

from pyml.core.base import Regressor
from pyml.core.exceptions import InvalidParameterError, NotFittedError, ShapeMismatchError
from pyml.core.validation.constraints import Constraint, Positive
from pyml.metrics import r2_score


class _DummyRegressor(Regressor):
    """Always predicts the mean of y seen during fit."""

    def _fit(self, X, y):
        self._mean = float(np.mean(y))

    def _predict(self, X):
        return np.full(X.shape[0], self._mean)


class _FailingRegressor(_DummyRegressor):
    """Raises inside _fit while ``fail`` is True."""

    fail = False

    def _fit(self, X, y) -> None:
        if self.fail:
            raise RuntimeError("boom")


class _BadParamsRegressor(_DummyRegressor):
    """Has a default value that violates the constraint of its hyper-parameter."""

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {"alpha": Positive()}

    def __init__(self, alpha: float = -1.0) -> None:
        super().__init__()
        self.alpha = alpha


@pytest.fixture
def regressor():
    return _DummyRegressor()


class TestAbstractness:
    def test_cannot_instantiate_regressor_directly(self):
        with pytest.raises(TypeError):
            Regressor()  # type: ignore[abstract]


class TestFit:
    def test_sets_is_fitted_true(self, regressor, rng):
        X = rng.random((10, 3))
        y = rng.random(10)
        regressor.fit(X, y)
        assert regressor.is_fitted_ is True

    def test_returns_self(self, regressor, rng):
        X = rng.random((10, 3))
        y = rng.random(10)
        result = regressor.fit(X, y)
        assert result is regressor

    def test_calls_underlying_fit_logic(self, regressor, rng):
        X = rng.random((10, 3))
        y = np.full(10, 5.0)
        regressor.fit(X, y)
        assert regressor._mean == pytest.approx(5.0)

    def test_rejects_invalid_x(self, regressor, rng):
        X = rng.random(10)  # 1D, invalid
        y = rng.random(10)
        with pytest.raises(ValueError, match="2D"):
            regressor.fit(X, y)

    def test_rejects_invalid_y(self, regressor, rng):
        X = rng.random((10, 3))
        y = np.array([1, 2, 3], dtype=np.int64)  # wrong dtype
        with pytest.raises(TypeError, match="floating-point"):
            regressor.fit(X, y)

    def test_rejects_mismatched_samples(self, regressor, rng):
        X = rng.random((10, 3))
        y = rng.random(5)
        with pytest.raises(ShapeMismatchError):
            regressor.fit(X, y)

    def test_failure_in_fit_keeps_the_previous_n_features(self, rng):
        model = _FailingRegressor()
        model.fit(rng.random((10, 3)), rng.random(10))
        model.fail = True

        with pytest.raises(RuntimeError, match="boom"):
            model.fit(rng.random((10, 5)), rng.random(10))

        assert model.n_features_in_ == 3
        assert model.is_fitted_ is True

    def test_failure_in_first_fit_leaves_n_features_unset(self, rng):
        model = _FailingRegressor()
        model.fail = True

        with pytest.raises(RuntimeError, match="boom"):
            model.fit(rng.random((10, 3)), rng.random(10))

        assert not hasattr(model, "n_features_in_")
        assert model.is_fitted_ is False


class TestValidateParams:
    def test_rejects_invalid_hyperparameters(self, rng):
        X = rng.random((10, 3))
        y = rng.random(10)

        with pytest.raises(InvalidParameterError):
            _BadParamsRegressor().fit(X, y)

    def test_is_checked_before_the_data(self, rng):
        X = rng.random(10)  # 1D, invalid
        y = rng.random(10)

        with pytest.raises(InvalidParameterError):
            _BadParamsRegressor().fit(X, y)

    def test_failed_fit_leaves_the_estimator_untouched(self, rng):
        X = rng.random((10, 3))
        y = rng.random(10)
        model = _BadParamsRegressor()

        with pytest.raises(InvalidParameterError):
            model.fit(X, y)

        assert model.is_fitted_ is False
        assert not hasattr(model, "n_features_in_")
        assert not hasattr(model, "_mean")

    def test_checks_each_constraint_once_per_fit(self, rng, monkeypatch):
        X = rng.random((10, 3))
        y = rng.random(10)
        model = _BadParamsRegressor(alpha=1.0)
        calls = []
        monkeypatch.setattr(
            model._param_constraints["alpha"],
            "check",
            lambda name, value: calls.append((name, value)),
        )

        model.fit(X, y)

        assert calls == [("alpha", 1.0)]


class TestPredict:
    def test_raises_not_fitted_before_fit(self, regressor, rng):
        X = rng.random((5, 3))
        with pytest.raises(NotFittedError):
            regressor.predict(X)

    def test_returns_predictions_after_fit(self, regressor, rng):
        X_train = rng.random((10, 3))
        y_train = np.full(10, 3.0)
        regressor.fit(X_train, y_train)

        X_test = rng.random((5, 3))
        predictions = regressor.predict(X_test)
        assert predictions.shape == (5,)
        assert np.allclose(predictions, 3.0)

    def test_rejects_invalid_x(self, regressor, rng):
        X_train = rng.random((10, 3))
        y_train = rng.random(10)
        regressor.fit(X_train, y_train)

        X_test = rng.random(5)  # 1D, invalid
        with pytest.raises(ValueError, match="2D"):
            regressor.predict(X_test)


class TestScore:
    def test_matches_r2_score(self, regressor, rng):
        X_train = rng.random((10, 3))
        y_train = rng.random(10)
        regressor.fit(X_train, y_train)

        X_test = rng.random((5, 3))
        y_test = rng.random(5)
        expected = r2_score(y_test, regressor.predict(X_test))
        assert regressor.score(X_test, y_test) == pytest.approx(expected)
