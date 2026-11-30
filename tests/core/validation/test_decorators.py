"""Tests for the argument-checking decorators in pyml.core.validation.decorators."""

import inspect
from typing import Any, ClassVar

import numpy as np
import pytest

from pyml.core.exceptions import InvalidParameterError, NotFittedError, ShapeMismatchError
from pyml.core.validation.constraints import Bool, Constraint, Integer, Positive
from pyml.core.validation.decorators import validate_data, validate_hyperparams, validate_params


class _Recorder(Constraint[Any]):
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def check(self, name, value):
        self.calls.append((name, value))


class _Rejecting(Constraint[Any]):
    def check(self, name, value):
        raise InvalidParameterError(f"{name} is always rejected, got {value!r}.")


class TestCall:
    def test_returns_what_the_function_returns(self):
        @validate_params(cv=Integer(minimum=2))
        def split(X, cv=5):
            return ("done", X, cv)

        assert split([1], 3) == ("done", [1], 3)

    def test_returns_none_when_the_function_returns_none(self):
        @validate_params(cv=Integer())
        def split(cv):
            pass

        assert split(3) is None

    @pytest.mark.parametrize(
        "call",
        [
            lambda f: f([1], 3, False),
            lambda f: f([1], cv=3, shuffle=False),
            lambda f: f(X=[1], shuffle=False, cv=3),
            lambda f: f([1], 3, shuffle=False),
        ],
    )
    def test_accepts_positional_and_keyword_arguments_alike(self, call):
        @validate_params(cv=Integer(minimum=2), shuffle=Bool())
        def split(X, cv=5, shuffle=True):
            return (X, cv, shuffle)

        assert call(split) == ([1], 3, False)

    def test_passes_the_arguments_on_unchanged(self):
        @validate_params(cv=Integer())
        def collect(a, b, cv=0, **extra):
            return a, b, cv, extra

        assert collect(1, 2, cv=3, extra="x") == (1, 2, 3, {"extra": "x"})

    def test_checks_a_keyword_only_parameter(self):
        @validate_params(shuffle=Bool())
        def split(X, *, shuffle=True):
            return shuffle

        assert split([1], shuffle=False) is False
        with pytest.raises(InvalidParameterError, match="shuffle must be a bool"):
            split([1], shuffle=1)

    def test_arguments_that_have_no_constraint_are_not_checked(self):
        @validate_params(cv=Integer())
        def split(X, cv=5):
            return X

        assert split("anything", 3) == "anything"

    def test_without_checks_the_function_runs_as_before(self):
        @validate_params()
        def add(a, b):
            return a + b

        assert add(1, 2) == 3

    def test_checks_the_arguments_on_every_call(self):
        @validate_params(cv=Integer(minimum=2))
        def split(cv):
            return cv

        assert split(3) == 3
        with pytest.raises(InvalidParameterError):
            split(1)
        assert split(4) == 4


class TestChecking:
    def test_each_constraint_gets_the_name_and_the_value_of_its_argument(self):
        cv_check, shuffle_check = _Recorder(), _Recorder()

        @validate_params(cv=cv_check, shuffle=shuffle_check)
        def split(X, cv=5, shuffle=True):
            pass

        split([1], 3, False)

        assert cv_check.calls == [("cv", 3)]
        assert shuffle_check.calls == [("shuffle", False)]

    def test_a_default_value_is_checked_too(self):
        recorder = _Recorder()

        @validate_params(cv=recorder)
        def split(X, cv=5):
            pass

        split([1])

        assert recorder.calls == [("cv", 5)]

    def test_an_invalid_default_value_is_rejected(self):
        @validate_params(cv=Integer(minimum=2))
        def split(X, cv=1):
            pass

        with pytest.raises(InvalidParameterError, match="cv must be at least 2, got 1."):
            split([1])

    def test_rejects_with_the_message_of_the_constraint(self):
        @validate_params(cv=Integer(minimum=2), radius=Positive(finite=True))
        def run(cv, radius):
            pass

        with pytest.raises(InvalidParameterError, match=r"^cv must be at least 2, got 1\.$"):
            run(1, 1.0)
        with pytest.raises(
            InvalidParameterError,
            match=r"^radius must be a positive finite number, got inf\.$",
        ):
            run(2, float("inf"))

    def test_the_function_does_not_run_when_an_argument_is_rejected(self):
        ran = []

        @validate_params(cv=Integer(minimum=2))
        def split(cv):
            ran.append(cv)

        with pytest.raises(InvalidParameterError):
            split(1)

        assert ran == []

    def test_reports_the_first_rejected_argument_in_the_order_of_the_checks(self):
        @validate_params(b=_Rejecting(), a=_Rejecting())
        def run(a, b):
            pass

        with pytest.raises(InvalidParameterError, match=r"^b is always rejected"):
            run(1, 2)

    def test_stops_at_the_first_rejected_argument(self):
        later = _Recorder()

        @validate_params(a=_Rejecting(), b=later)
        def run(a, b):
            pass

        with pytest.raises(InvalidParameterError):
            run(1, 2)

        assert later.calls == []

    def test_an_error_raised_by_the_function_is_not_changed(self):
        @validate_params(cv=Integer())
        def split(cv):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="^boom$"):
            split(3)


class TestBadCall:
    def test_a_missing_required_argument_raises_type_error(self):
        @validate_params(cv=Integer())
        def split(X, cv=5):
            pass

        with pytest.raises(TypeError, match="'X'"):
            split()  # type: ignore[call-arg]

    def test_a_missing_argument_that_has_a_constraint_raises_type_error(self):
        recorder = _Recorder()

        @validate_params(cv=recorder)
        def split(cv):
            pass

        with pytest.raises(TypeError, match="'cv'"):
            split()  # type: ignore[call-arg]

        assert recorder.calls == []

    def test_an_unexpected_keyword_argument_raises_type_error(self):
        @validate_params(cv=Integer())
        def split(X, cv=5):
            pass

        with pytest.raises(TypeError, match="bogus"):
            split([1], bogus=1)  # type: ignore[call-arg]

    def test_the_function_does_not_run_after_a_bad_call(self):
        ran = []

        @validate_params(cv=Integer())
        def split(X, cv=5):
            ran.append(X)

        with pytest.raises(TypeError):
            split()  # type: ignore[call-arg]

        assert ran == []


class TestDecoration:
    def test_a_name_that_is_not_a_parameter_is_rejected_at_once(self):
        with pytest.raises(TypeError, match=r"^split has no parameter 'cvv'$"):

            @validate_params(cvv=Integer())
            def split(X, cv=5):
                pass

    def test_every_name_in_the_checks_must_be_a_parameter(self):
        with pytest.raises(TypeError, match="'nope'"):

            @validate_params(cv=Integer(), nope=Integer())
            def split(X, cv=5):
                pass

    def test_keeps_the_name_and_the_docstring_of_the_function(self):
        @validate_params(cv=Integer())
        def split(X, cv=5):
            """Split the data."""

        assert split.__name__ == "split"
        assert split.__doc__ == "Split the data."

    def test_keeps_the_signature_of_the_function(self):
        def split(X, cv=5, *, shuffle=True):
            pass

        decorated = validate_params(cv=Integer())(split)

        assert inspect.signature(decorated) == inspect.signature(split)

    def test_the_original_function_stays_reachable(self):
        def split(cv):
            return cv

        decorated = validate_params(cv=Integer(minimum=2))(split)

        assert decorated.__wrapped__ is split  # type: ignore[attr-defined]
        assert split(1) == 1

    def test_decorating_one_function_does_not_affect_another(self):
        @validate_params(cv=Integer(minimum=2))
        def first(cv):
            return cv

        def second(cv: int) -> int:
            return cv

        assert second(1) == 1
        with pytest.raises(InvalidParameterError):
            first(1)

    def test_the_same_constraint_can_be_used_on_several_functions(self):
        shared = Integer(minimum=2)

        @validate_params(cv=shared)
        def first(cv):
            return cv

        @validate_params(n=shared)
        def second(n):
            return n

        assert first(3) == 3
        assert second(4) == 4
        with pytest.raises(InvalidParameterError, match="^n must be at least 2"):
            second(1)


class TestMethods:
    def test_checks_the_arguments_of_a_method_but_not_self(self):
        class _Splitter:
            @validate_params(cv=Integer(minimum=2))
            def split(self, X, cv=5):
                return (type(self).__name__, cv)

        assert _Splitter().split([1], 3) == ("_Splitter", 3)
        with pytest.raises(InvalidParameterError, match="cv must be at least 2"):
            _Splitter().split([1], 1)


class _Estimator:
    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {"alpha": Positive()}

    def __init__(self, alpha: float = 1.0, is_fitted: bool = True, n_features: int = 3) -> None:
        self.alpha = alpha
        self.is_fitted_ = is_fitted
        self.n_features_in_ = n_features
        self.calls = 0

    @validate_data(fit=True, y="regressor")
    def fit(self, X, y):
        """Fit docstring."""
        self.calls += 1
        return self

    @validate_data()
    def predict(self, X):
        self.calls += 1
        return "predicted"

    @validate_data(n_features=False)
    def inverse(self, X):
        self.calls += 1
        return "inverted"

    @validate_data(y="classifier")
    def score(self, X, y):
        self.calls += 1
        return "scored"

    @validate_hyperparams
    @validate_data(fit=True)
    def fit_stacked(self, X):
        self.calls += 1
        return self

    @validate_data()
    def predict_keyword_only(self, *, X):
        self.calls += 1
        return "predicted"


class TestValidateData:
    def test_runs_the_method_and_returns_its_value(self, rng):
        estimator = _Estimator()

        result = estimator.predict(rng.random((4, 3)))

        assert result == "predicted"
        assert estimator.calls == 1

    def test_finds_x_by_keyword_as_well_as_by_position(self, rng):
        estimator = _Estimator()
        X = rng.random((4, 5))

        with pytest.raises(ShapeMismatchError):
            estimator.predict(X=X)
        with pytest.raises(ShapeMismatchError):
            estimator.predict(X)

    def test_finds_keyword_only_x(self, rng):
        estimator = _Estimator()

        assert estimator.predict_keyword_only(X=rng.random((4, 3))) == "predicted"
        with pytest.raises(ValueError, match="2D"):
            estimator.predict_keyword_only(X=rng.random(4))

    def test_keeps_name_docstring_and_signature(self):
        assert _Estimator.fit.__name__ == "fit"
        assert _Estimator.fit.__doc__ == "Fit docstring."
        assert list(inspect.signature(_Estimator.fit).parameters) == ["self", "X", "y"]

    def test_does_not_run_the_method_when_a_check_fails(self, rng):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError):
            estimator.predict(rng.random((4, 3)))

        assert estimator.calls == 0

    def test_raises_type_error_for_missing_x(self):
        estimator = _Estimator()

        with pytest.raises(TypeError, match="X"):
            estimator.predict()  # type: ignore[call-arg]

    def test_raises_type_error_for_unexpected_argument(self, rng):
        estimator = _Estimator()

        with pytest.raises(TypeError, match="unexpected"):
            estimator.predict(rng.random((4, 3)), extra=1)  # type: ignore[call-arg]

    def test_does_not_change_the_arrays(self, rng):
        estimator = _Estimator()
        X = rng.random((4, 3))
        expected = X.copy()

        estimator.predict(X)

        np.testing.assert_array_equal(X, expected)


class TestValidateDataFitted:
    def test_raises_not_fitted_error_when_not_fitted(self, rng):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError, match="_Estimator"):
            estimator.predict(rng.random((4, 3)))

    def test_checks_fitted_before_the_arrays(self):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError):
            estimator.predict(np.zeros(4, dtype=np.int64))

    def test_fit_does_not_need_a_fitted_estimator(self, rng):
        estimator = _Estimator(is_fitted=False)

        result = estimator.fit(rng.random((4, 3)), rng.random(4))

        assert result is estimator


class TestValidateDataFeatureMatrix:
    def test_rejects_1d_x(self, rng):
        estimator = _Estimator()

        with pytest.raises(ValueError, match="2D"):
            estimator.predict(rng.random(4))

    def test_rejects_integer_x(self):
        estimator = _Estimator()

        with pytest.raises(TypeError, match="floating-point"):
            estimator.predict(np.ones((4, 3), dtype=np.int64))

    def test_rejects_nan_x(self, rng):
        estimator = _Estimator()
        X = rng.random((4, 3))
        X[0, 0] = np.nan

        with pytest.raises(ValueError, match="NaN"):
            estimator.predict(X)


class TestValidateDataNFeatures:
    def test_rejects_another_number_of_features(self, rng):
        estimator = _Estimator(n_features=3)

        with pytest.raises(ShapeMismatchError, match="fitted with 3 features"):
            estimator.predict(rng.random((4, 2)))

    def test_fit_accepts_any_number_of_features(self, rng):
        estimator = _Estimator(n_features=3)

        estimator.fit(rng.random((4, 9)), rng.random(4))

        assert estimator.calls == 1

    def test_n_features_false_accepts_another_number(self, rng):
        estimator = _Estimator(n_features=3)

        assert estimator.inverse(rng.random((4, 9))) == "inverted"

    def test_n_features_false_still_checks_fitted(self, rng):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError):
            estimator.inverse(rng.random((4, 3)))

    def test_n_features_false_still_checks_the_matrix(self, rng):
        estimator = _Estimator()

        with pytest.raises(ValueError, match="2D"):
            estimator.inverse(rng.random(4))


class TestValidateDataTarget:
    def test_regressor_rejects_integer_y(self, rng):
        estimator = _Estimator()

        with pytest.raises(TypeError, match="floating-point numbers"):
            estimator.fit(rng.random((4, 3)), np.arange(4))

    def test_regressor_rejects_nan_y(self, rng):
        estimator = _Estimator()
        y = rng.random(4)
        y[1] = np.nan

        with pytest.raises(ValueError, match="Input y"):
            estimator.fit(rng.random((4, 3)), y)

    def test_classifier_accepts_integer_y(self, rng):
        estimator = _Estimator()

        assert estimator.score(rng.random((4, 3)), np.array([0, 1, 0, 1])) == "scored"

    def test_classifier_rejects_float_y(self, rng):
        estimator = _Estimator()

        with pytest.raises(TypeError, match="y labels must be integers"):
            estimator.score(rng.random((4, 3)), rng.random(4))

    def test_finds_y_by_keyword(self, rng):
        estimator = _Estimator()

        with pytest.raises(TypeError, match="y labels"):
            estimator.score(rng.random((4, 3)), y=rng.random(4))

    def test_rejects_different_sample_counts(self, rng):
        estimator = _Estimator()

        with pytest.raises(ShapeMismatchError, match=r"\[4, 5\]"):
            estimator.fit(rng.random((4, 3)), rng.random(5))

    def test_no_y_means_no_sample_count_check(self, rng):
        estimator = _Estimator()

        assert estimator.predict(rng.random((4, 3))) == "predicted"


class TestValidateDataOrder:
    def test_matrix_is_checked_before_target(self):
        estimator = _Estimator()

        with pytest.raises(ValueError, match="2D array"):
            estimator.fit(np.zeros(4), np.zeros(4, dtype=np.int64))

    def test_feature_count_is_checked_before_sample_count(self, rng):
        estimator = _Estimator(n_features=3)

        with pytest.raises(ShapeMismatchError, match="features"):
            estimator.score(rng.random((4, 2)), np.array([0, 1, 0, 1, 1]))

    def test_target_is_checked_before_feature_count(self, rng):
        estimator = _Estimator(n_features=3)

        with pytest.raises(TypeError, match="y labels"):
            estimator.score(rng.random((4, 2)), rng.random(4))


class TestValidateDataWithHyperparams:
    def test_stacked_decorators_check_both(self, rng):
        estimator = _Estimator(alpha=1.0, is_fitted=False)

        assert estimator.fit_stacked(rng.random((4, 3))) is estimator

    def test_hyperparameters_are_checked_first(self):
        estimator = _Estimator(alpha=-1.0)

        with pytest.raises(InvalidParameterError, match="alpha"):
            estimator.fit_stacked(np.zeros(4, dtype=np.int64))

    def test_arrays_are_checked_when_hyperparameters_are_valid(self):
        estimator = _Estimator(alpha=1.0)

        with pytest.raises(ValueError, match="2D"):
            estimator.fit_stacked(np.zeros(4))
