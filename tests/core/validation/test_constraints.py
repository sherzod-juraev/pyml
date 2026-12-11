"""Tests for the hyper-parameter constraints in pyml.core.validation.constraints."""

import re

import numpy as np
import pytest

from pyml.core.exceptions import InvalidParameterError
from pyml.core.validation.constraints import (
    AnyOf,
    Bool,
    Choice,
    Constraint,
    Finite,
    InRange,
    Integer,
    NonNegative,
    OrNone,
    Positive,
)

NAN = float("nan")
INF = float("inf")


def _exact(message: str) -> str:
    return f"^{re.escape(message)}$"


class TestConstraint:
    def test_cannot_be_instantiated_directly(self):
        with pytest.raises(TypeError):
            Constraint()  # type: ignore[abstract]

    def test_subclass_without_check_cannot_be_instantiated(self):
        class _NoCheck(Constraint[int]):
            pass

        with pytest.raises(TypeError):
            _NoCheck()  # type: ignore[abstract]

    def test_subclass_with_check_works(self):
        class _Even(Constraint[int]):
            def check(self, name: str, value: int) -> None:
                if value % 2:
                    raise InvalidParameterError(f"{name} must be even, got {value!r}.")

        constraint = _Even()

        constraint.check("n", 4)
        with pytest.raises(InvalidParameterError, match=_exact("n must be even, got 3.")):
            constraint.check("n", 3)


class TestInteger:
    @pytest.mark.parametrize("value", [0, 1, 7, -3, np.int64(5), np.int32(2), np.uint8(9)])
    def test_accepts_python_and_numpy_integers(self, value):
        Integer().check("n", value)

    @pytest.mark.parametrize("value", [True, False, np.True_, 1.0, 3.0, 1.5, NAN, INF, "3", None])
    def test_rejects_everything_that_is_not_an_integer(self, value):
        with pytest.raises(
            InvalidParameterError, match=_exact(f"n must be an integer, got {value!r}.")
        ):
            Integer().check("n", value)

    def test_has_no_lower_bound_by_default(self):
        Integer().check("n", -(10**9))

    @pytest.mark.parametrize("value", [1, 2, 100, np.int64(1)])
    def test_accepts_the_minimum_and_anything_above(self, value):
        Integer(minimum=1).check("n", value)

    @pytest.mark.parametrize("value", [0, -1, np.int64(0)])
    def test_rejects_values_below_the_minimum(self, value):
        with pytest.raises(
            InvalidParameterError,
            match=_exact(f"n must be at least 1, got {int(value)}."),
        ):
            Integer(minimum=1).check("n", value)

    def test_numpy_integer_is_shown_as_a_plain_int_in_the_message(self):
        with pytest.raises(InvalidParameterError, match=_exact("n must be at least 3, got 1.")):
            Integer(minimum=3).check("n", np.int64(1))  # type: ignore[arg-type]

    def test_a_zero_minimum_is_a_real_bound(self):
        constraint = Integer(minimum=0)

        constraint.check("n", 0)
        with pytest.raises(InvalidParameterError, match=_exact("n must be at least 0, got -1.")):
            constraint.check("n", -1)

    def test_message_names_the_parameter(self):
        with pytest.raises(InvalidParameterError, match="^max_iter must be an integer"):
            Integer().check("max_iter", 2.5)  # type: ignore[arg-type]


class TestNonNegative:
    @pytest.mark.parametrize("value", [0, 0.0, 1e-12, 3, 2.5, INF, np.float64(2.5), np.int64(4)])
    def test_accepts_zero_and_positive_numbers(self, value):
        NonNegative().check("p", value)

    @pytest.mark.parametrize("value", [-1e-12, -3, -INF, NAN, np.float64(-1.0)])
    def test_rejects_negative_numbers_and_nan(self, value):
        with pytest.raises(
            InvalidParameterError, match=_exact(f"p must be a non-negative number, got {value!r}.")
        ):
            NonNegative().check("p", value)

    def test_infinity_is_rejected_only_when_finite_is_required(self):
        NonNegative().check("p", INF)

        with pytest.raises(
            InvalidParameterError,
            match=_exact("p must be a non-negative finite number, got inf."),
        ):
            NonNegative(finite=True).check("p", INF)

    def test_nan_is_rejected_when_finite_is_required(self):
        with pytest.raises(InvalidParameterError, match="non-negative finite number, got nan"):
            NonNegative(finite=True).check("p", NAN)

    @pytest.mark.parametrize("value", [0, 1e-9, 12.5])
    def test_finite_flag_still_accepts_finite_non_negative_numbers(self, value):
        NonNegative(finite=True).check("p", value)

    def test_negative_number_is_reported_as_finite_variant_when_required(self):
        with pytest.raises(InvalidParameterError, match="non-negative finite number, got -1"):
            NonNegative(finite=True).check("p", -1)


class TestPositive:
    @pytest.mark.parametrize("value", [1e-12, 0.5, 1, 7, INF, np.float64(0.1), np.int64(3)])
    def test_accepts_strictly_positive_numbers(self, value):
        Positive().check("p", value)

    @pytest.mark.parametrize("value", [0, 0.0, -1e-12, -3, -INF, NAN])
    def test_rejects_zero_negative_numbers_and_nan(self, value):
        with pytest.raises(
            InvalidParameterError, match=_exact(f"p must be a positive number, got {value!r}.")
        ):
            Positive().check("p", value)

    def test_infinity_is_rejected_only_when_finite_is_required(self):
        Positive().check("p", INF)

        with pytest.raises(
            InvalidParameterError,
            match=_exact("p must be a positive finite number, got inf."),
        ):
            Positive(finite=True).check("p", INF)

    def test_nan_is_rejected_when_finite_is_required(self):
        with pytest.raises(InvalidParameterError, match="positive finite number, got nan"):
            Positive(finite=True).check("p", NAN)

    def test_zero_is_rejected_when_finite_is_required(self):
        with pytest.raises(InvalidParameterError, match="positive finite number, got 0"):
            Positive(finite=True).check("p", 0)

    def test_finite_flag_still_accepts_finite_positive_numbers(self):
        Positive(finite=True).check("p", 2.5)

    def test_message_names_the_parameter(self):
        with pytest.raises(InvalidParameterError, match=r"^radius .*-2\.5"):
            Positive().check("radius", -2.5)


class TestFinite:
    @pytest.mark.parametrize(
        "value", [0, 0.0, -3, 2.5, -1e300, 1e-300, np.float64(-2.5), np.int64(7)]
    )
    def test_accepts_any_finite_number(self, value):
        Finite().check("outlier_label", value)

    @pytest.mark.parametrize("value", [NAN, INF, -INF, np.float64("nan"), np.float64("inf")])
    def test_rejects_nan_and_both_infinities(self, value):
        with pytest.raises(
            InvalidParameterError,
            match=_exact(f"outlier_label must be a finite number, got {value!r}."),
        ):
            Finite().check("outlier_label", value)


class TestInRange:
    @pytest.mark.parametrize("value", [0, 0.0, 0.25, 1, 1.0, np.float64(0.5)])
    def test_accepts_the_bounds_and_values_between_them(self, value):
        InRange(low=0, high=1).check("p", value)

    @pytest.mark.parametrize("value", [-1e-12, -1, 1.0000001, 2, INF, -INF, NAN])
    def test_rejects_values_outside_the_interval_and_nan(self, value):
        with pytest.raises(
            InvalidParameterError, match=_exact("p must be in [0, 1], got " + repr(value) + ".")
        ):
            InRange(low=0, high=1).check("p", value)

    def test_message_shows_both_bounds(self):
        with pytest.raises(
            InvalidParameterError, match=_exact("l1_ratio must be in [0.5, 2.5], got 3.")
        ):
            InRange(low=0.5, high=2.5).check("l1_ratio", 3)

    @pytest.mark.parametrize(
        ("closed", "value"),
        [
            ("both", 2),
            ("both", 3.5),
            ("both", 5),
            ("neither", 3.5),
            ("left", 2),
            ("left", 3.5),
            ("right", 3.5),
            ("right", 5),
        ],
    )
    def test_closed_decides_which_bounds_are_accepted(self, closed, value):
        InRange(low=2, high=5, closed=closed).check("p", value)

    @pytest.mark.parametrize(
        ("closed", "value"),
        [
            ("both", 1.999),
            ("both", 5.001),
            ("neither", 1.999),
            ("neither", 2),
            ("neither", 5),
            ("neither", 5.001),
            ("left", 1.999),
            ("left", 5),
            ("left", 5.001),
            ("right", 1.999),
            ("right", 2),
            ("right", 5.001),
        ],
    )
    def test_closed_decides_which_bounds_are_rejected(self, closed, value):
        with pytest.raises(InvalidParameterError):
            InRange(low=2, high=5, closed=closed).check("p", value)

    @pytest.mark.parametrize("closed", ["both", "neither", "left", "right"])
    def test_nan_is_rejected_whatever_closed_is(self, closed):
        with pytest.raises(InvalidParameterError):
            InRange(low=2, high=5, closed=closed).check("p", NAN)

    @pytest.mark.parametrize(
        ("closed", "interval"),
        [("both", "[2, 5]"), ("neither", "(2, 5)"), ("left", "[2, 5)"), ("right", "(2, 5]")],
    )
    def test_message_writes_the_interval_with_the_ends_that_belong_to_it(self, closed, interval):
        with pytest.raises(InvalidParameterError, match=_exact(f"p must be in {interval}, got 9.")):
            InRange(low=2, high=5, closed=closed).check("p", 9)

    def test_bounds_are_keyword_only(self):
        with pytest.raises(TypeError):
            InRange(0, 1)  # type: ignore[call-arg]


class TestChoice:
    def test_accepts_every_option(self):
        constraint = Choice(("uniform", "distance"))

        constraint.check("weights", "uniform")
        constraint.check("weights", "distance")

    @pytest.mark.parametrize("value", ["", "Uniform", "other", None, 1, ("uniform",)])
    def test_rejects_anything_else(self, value):
        with pytest.raises(
            InvalidParameterError,
            match=_exact(f"weights must be one of 'uniform', 'distance', got {value!r}."),
        ):
            Choice(("uniform", "distance")).check("weights", value)

    def test_message_lists_the_options_in_the_given_order(self):
        with pytest.raises(
            InvalidParameterError, match=_exact("m must be one of 'b', 'a', 'c', got 'z'.")
        ):
            Choice(("b", "a", "c")).check("m", "z")

    def test_works_with_any_collection(self):
        Choice(["x", "y"]).check("m", "y")
        Choice(frozenset({"x"})).check("m", "x")

    def test_options_are_positional_only(self):
        with pytest.raises(TypeError):
            Choice(options=("a",))  # type: ignore[call-arg]


class TestBool:
    @pytest.mark.parametrize("value", [True, False, np.True_, np.False_])
    def test_accepts_python_and_numpy_booleans(self, value):
        Bool().check("flag", value)

    @pytest.mark.parametrize("value", [0, 1, 0.0, 1.0, "True", "false", None, [], np.int64(1)])
    def test_rejects_everything_that_is_not_a_boolean(self, value):
        with pytest.raises(
            InvalidParameterError, match=_exact(f"flag must be a bool, got {value!r}.")
        ):
            Bool().check("flag", value)


class TestOrNone:
    def test_accepts_none(self):
        OrNone(Integer(minimum=0)).check("random_state", None)

    @pytest.mark.parametrize("value", [0, 1, 42, np.int64(7)])
    def test_accepts_whatever_the_inner_constraint_accepts(self, value):
        OrNone(Integer(minimum=0)).check("random_state", value)

    def test_rejects_with_the_message_of_the_inner_constraint(self):
        constraint = OrNone(Integer(minimum=0))

        with pytest.raises(
            InvalidParameterError,
            match=_exact("random_state must be at least 0, got -1."),
        ):
            constraint.check("random_state", -1)
        with pytest.raises(
            InvalidParameterError,
            match=_exact("random_state must be an integer, got 1.5."),
        ):
            constraint.check("random_state", 1.5)  # type: ignore[arg-type]

    def test_none_is_allowed_even_when_the_inner_constraint_has_a_minimum(self):
        OrNone(Integer(minimum=1)).check("max_depth", None)

    def test_inner_constraint_is_positional_only(self):
        with pytest.raises(TypeError):
            OrNone(inner=Integer())  # type: ignore[call-arg]

    def test_wraps_a_constraint_that_is_not_an_integer_one(self):
        constraint = OrNone(Choice(("uniform", "distance")))

        constraint.check("weights", None)
        constraint.check("weights", "distance")
        with pytest.raises(
            InvalidParameterError,
            match=re.escape("weights must be one of"),
        ):
            constraint.check("weights", "other")


class TestAnyOf:
    @staticmethod
    def _max_features() -> AnyOf:
        return AnyOf(OrNone(Integer(minimum=1)), Choice(("sqrt",)))

    @pytest.mark.parametrize("value", [None, 1, 7, np.int64(3), "sqrt"])
    def test_accepts_what_any_alternative_accepts(self, value):
        self._max_features().check("max_features", value)

    def test_one_alternative_behaves_like_that_alternative(self):
        constraint = AnyOf(Integer(minimum=1))

        constraint.check("n", 1)
        with pytest.raises(InvalidParameterError):
            constraint.check("n", 0)

    @pytest.mark.parametrize("value", [0, -1, 1.5, NAN, "abc", [1]])
    def test_rejects_what_no_alternative_accepts(self, value):
        with pytest.raises(InvalidParameterError):
            self._max_features().check("max_features", value)

    def test_message_names_the_parameter_the_value_and_every_requirement(self):
        with pytest.raises(
            InvalidParameterError,
            match=_exact(
                "max_features is invalid, got 'abc'. One of these must hold: "
                "must be an integer; must be one of 'sqrt'."
            ),
        ):
            self._max_features().check("max_features", "abc")

    def test_a_value_failing_a_bound_reports_the_bound(self):
        with pytest.raises(
            InvalidParameterError,
            match=_exact(
                "max_features is invalid, got 0. One of these must hold: "
                "must be at least 1; must be one of 'sqrt'."
            ),
        ):
            self._max_features().check("max_features", 0)

    def test_alternatives_are_tried_in_order(self):
        calls: list[str] = []

        class Recorder(Constraint[object]):
            def __init__(self, tag: str, accepts: bool) -> None:
                self.tag = tag
                self.accepts = accepts

            def check(self, name: str, value: object) -> None:
                calls.append(self.tag)
                if not self.accepts:
                    raise InvalidParameterError(f"{name} must be {self.tag}, got {value!r}.")

        AnyOf(Recorder("a", False), Recorder("b", True), Recorder("c", True)).check("p", 1)

        assert calls == ["a", "b"]

    def test_needs_at_least_one_alternative(self):
        with pytest.raises(ValueError, match=_exact("AnyOf needs at least one constraint.")):
            AnyOf()
