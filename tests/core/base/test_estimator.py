"""Tests for BaseEstimator's parameter management and fit-state tracking."""

from typing import Any

import numpy as np
import pytest

from pyml.core.base.estimator import BaseEstimator
from pyml.core.exceptions import InvalidParameterError, NotFittedError, ShapeMismatchError
from pyml.core.validation.constraints import Constraint, Integer, NonNegative, Positive


class _DummyEstimator(BaseEstimator):
    def __init__(self, alpha: float = 1.0, beta: int = 2) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta


def _undeclared(parent: type) -> Any:
    return type("_Undeclared", (parent,), {})


def _declare(*bases: type, **constraints: Constraint[Any]) -> Any:
    return type("_Declared", bases or (BaseEstimator,), {"_param_constraints": constraints})


class _VariadicEstimator(BaseEstimator):
    def __init__(self, alpha: float = 1.0, *args: object, **kwargs: object) -> None:
        super().__init__()
        self.alpha = alpha


class TestInit:
    def test_is_fitted_starts_false(self):
        estimator = _DummyEstimator()
        assert estimator.is_fitted_ is False


class TestCheckIsFitted:
    def test_raises_not_fitted_error_when_not_fitted(self):
        estimator = _DummyEstimator()
        with pytest.raises(NotFittedError):
            estimator._check_is_fitted()

    def test_does_not_raise_when_fitted(self):
        estimator = _DummyEstimator()
        estimator.is_fitted_ = True
        estimator._check_is_fitted()

    def test_not_fitted_error_message_mentions_class_name(self):
        estimator = _DummyEstimator()
        with pytest.raises(NotFittedError, match="_DummyEstimator"):
            estimator._check_is_fitted()


class TestGetParams:
    def test_returns_constructor_params_with_defaults(self):
        estimator = _DummyEstimator()
        assert estimator.get_params() == {"alpha": 1.0, "beta": 2}

    def test_returns_constructor_params_with_custom_values(self):
        estimator = _DummyEstimator(alpha=0.5, beta=10)
        assert estimator.get_params() == {"alpha": 0.5, "beta": 10}

    def test_reflects_attribute_mutation_after_construction(self):
        estimator = _DummyEstimator()
        estimator.alpha = 99.0
        assert estimator.get_params()["alpha"] == 99.0

    def test_ignores_variadic_args_and_kwargs(self):
        estimator = _VariadicEstimator(alpha=3.0)
        assert estimator.get_params() == {"alpha": 3.0}


class TestSetParams:
    def test_updates_existing_attribute(self):
        estimator = _DummyEstimator()
        estimator.set_params(alpha=7.0)
        assert estimator.alpha == 7.0

    def test_updates_multiple_attributes(self):
        estimator = _DummyEstimator()
        estimator.set_params(alpha=7.0, beta=42)
        assert estimator.alpha == 7.0
        assert estimator.beta == 42

    def test_returns_self_for_chaining(self):
        estimator = _DummyEstimator()
        result = estimator.set_params(alpha=7.0)
        assert result is estimator

    def test_no_arguments_returns_self_unchanged(self):
        estimator = _DummyEstimator()
        result = estimator.set_params()
        assert result is estimator
        assert estimator.get_params() == {"alpha": 1.0, "beta": 2}

    def test_raises_invalid_parameter_error_for_unknown_param(self):
        estimator = _DummyEstimator()
        with pytest.raises(InvalidParameterError):
            estimator.set_params(gamma=1.0)

    def test_invalid_parameter_error_lists_valid_params(self):
        estimator = _DummyEstimator()
        with pytest.raises(InvalidParameterError, match="alpha"):
            estimator.set_params(gamma=1.0)


class TestSetNFeatures:
    def test_records_number_of_features(self):
        estimator = _DummyEstimator()
        X = np.zeros((10, 4))
        estimator._set_n_features(X)
        assert estimator.n_features_in_ == 4

    def test_overwrites_previous_value_on_refit(self):
        estimator = _DummyEstimator()
        estimator._set_n_features(np.zeros((10, 4)))
        estimator._set_n_features(np.zeros((5, 7)))
        assert estimator.n_features_in_ == 7


class TestCheckNFeatures:
    def test_does_not_raise_when_feature_count_matches(self):
        estimator = _DummyEstimator()
        estimator._set_n_features(np.zeros((10, 4)))
        estimator._check_n_features(np.zeros((3, 4)))

    def test_raises_shape_mismatch_error_when_feature_count_differs(self):
        estimator = _DummyEstimator()
        estimator._set_n_features(np.zeros((10, 4)))
        with pytest.raises(ShapeMismatchError):
            estimator._check_n_features(np.zeros((3, 5)))

    def test_shape_mismatch_error_message_mentions_class_name(self):
        estimator = _DummyEstimator()
        estimator._set_n_features(np.zeros((10, 4)))
        with pytest.raises(ShapeMismatchError, match="_DummyEstimator"):
            estimator._check_n_features(np.zeros((3, 5)))


class TestParamConstraints:
    def test_base_estimator_declares_no_constraints(self):
        assert BaseEstimator._param_constraints == {}

    def test_subclass_without_a_table_gets_an_empty_one(self):
        class _Plain(BaseEstimator):
            pass

        assert _Plain._param_constraints == {}

    def test_subclass_keeps_the_constraints_it_declares(self):
        alpha = Positive()

        model = _declare(alpha=alpha)

        assert model._param_constraints == {"alpha": alpha}

    def test_subclass_without_a_table_inherits_the_table_of_its_parent(self):
        alpha = Positive()
        parent = _declare(alpha=alpha)

        child = _undeclared(parent)

        assert child._param_constraints == {"alpha": alpha}

    def test_subclass_adds_its_constraints_to_those_of_its_parent(self):
        alpha, beta = Positive(), NonNegative()
        parent = _declare(alpha=alpha)

        child = _declare(parent, beta=beta)

        assert child._param_constraints == {"alpha": alpha, "beta": beta}

    def test_subclass_overrides_the_constraint_of_its_parent(self):
        child_alpha = NonNegative()
        parent = _declare(alpha=Positive())

        child = _declare(parent, alpha=child_alpha)

        assert child._param_constraints["alpha"] is child_alpha

    def test_override_does_not_change_the_table_of_the_parent(self):
        parent_alpha = Positive()
        parent = _declare(alpha=parent_alpha)

        _declare(parent, alpha=NonNegative())

        assert parent._param_constraints == {"alpha": parent_alpha}

    def test_constraints_are_merged_over_the_whole_chain_of_bases(self):
        alpha, beta, gamma = Positive(), NonNegative(), Integer()
        root = _declare(alpha=alpha)
        middle = _declare(root, beta=beta)

        leaf = _declare(middle, gamma=gamma)

        assert leaf._param_constraints == {"alpha": alpha, "beta": beta, "gamma": gamma}

    def test_the_nearest_base_wins_when_several_bases_declare_the_same_parameter(self):
        middle_alpha = NonNegative()
        root = _declare(alpha=Positive())
        middle = _declare(root, alpha=middle_alpha)

        leaf = _undeclared(middle)

        assert leaf._param_constraints["alpha"] is middle_alpha

    def test_constraints_of_a_base_come_before_those_of_the_subclass(self):
        parent = _declare(alpha=Positive(), beta=NonNegative())

        child = _declare(parent, gamma=Integer(), alpha=NonNegative())

        assert list(child._param_constraints) == ["alpha", "beta", "gamma"]

    def test_constraints_of_a_mixin_are_merged_with_those_of_the_estimator(self):
        alpha, beta = Positive(), NonNegative()
        mixin = type("_Mixin", (), {"_param_constraints": {"beta": beta}})

        model = _declare(mixin, BaseEstimator, alpha=alpha)

        assert model._param_constraints == {"alpha": alpha, "beta": beta}

    def test_a_subclass_without_a_table_does_not_share_the_table_of_its_parent(self):
        parent = _declare(alpha=Positive())

        child = _undeclared(parent)

        assert child._param_constraints is not parent._param_constraints

    def test_changing_the_table_of_a_subclass_leaves_the_parent_unchanged(self):
        parent = _declare(alpha=Positive())

        child = _undeclared(parent)

        child._param_constraints["beta"] = NonNegative()

        assert list(parent._param_constraints) == ["alpha"]

    def test_sibling_classes_do_not_see_each_others_constraints(self):
        parent = _declare(alpha=Positive())

        left = _declare(parent, left=Integer())
        right = _declare(parent, right=Integer())

        assert list(left._param_constraints) == ["alpha", "left"]
        assert list(right._param_constraints) == ["alpha", "right"]

    def test_creating_subclasses_leaves_the_table_of_the_base_estimator_empty(self):
        _declare(alpha=Positive())

        class _Plain(BaseEstimator):
            pass

        assert BaseEstimator._param_constraints == {}

    def test_class_keywords_are_passed_on_to_the_parent_hook(self):
        seen = []

        class _Tagged(BaseEstimator):
            def __init_subclass__(cls, tag: str | None = None, **kwargs: Any) -> None:
                super().__init_subclass__(**kwargs)
                seen.append(tag)

        class _Model(_Tagged, tag="x"):
            pass

        assert seen == ["x"]

    def test_unknown_class_keyword_is_rejected(self):
        with pytest.raises(TypeError):

            class _Model(BaseEstimator, unknown=1):
                pass
