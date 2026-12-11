"""Declarative constraints for estimator hyper-parameters.

Each constraint describes what a single ``__init__`` parameter may hold
and raises InvalidParameterError from ``check`` at the first violation.
Estimators declare them in one place (a class-level table) instead of
calling separate check functions. Comparisons are written so that NaN
is rejected as well, because any comparison with NaN is false and would
otherwise slip through silently.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Collection
from typing import Any, Literal

import numpy as np

from ..exceptions import InvalidParameterError

_Closed = Literal["both", "neither", "left", "right"]


class Constraint[T](ABC):
    """Base class of all parameter constraints.

    Subclasses implement ``check`` for one kind of rule. The type
    parameter is the type of value the constraint expects.
    """

    @abstractmethod
    def check(self, name: str, value: T) -> None:
        """Check that a parameter value satisfies the constraint.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : T
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` violates the constraint.
        """


class Integer(Constraint[int]):
    """Constraint for an integer, optionally with a lower bound.

    Python ``int`` and NumPy integer scalars are accepted. ``bool`` and
    floats are rejected, even if they hold a whole number.
    """

    def __init__(self, *, minimum: int | None = None) -> None:
        """Initialize this constraint with an optional lower bound.

        Parameters
        ----------
        minimum : int or None, optional
            Smallest allowed value (inclusive). If None, there is no bound.
        """
        self.minimum: int | None = minimum

    def check(self, name: str, value: int) -> None:
        """Check that ``value`` is an integer not below ``minimum``.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : int
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is not an integer, or is below ``minimum``.
        """
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise InvalidParameterError(f"{name} must be an integer, got {value!r}.")
        value = int(value)
        if self.minimum is not None and not value >= self.minimum:
            raise InvalidParameterError(f"{name} must be at least {self.minimum}, got {value!r}.")


class NonNegative(Constraint[float | int]):
    """Constraint for a number greater than or equal to zero."""

    def __init__(self, *, finite: bool = False) -> None:
        """Initialize this constraint.

        Parameters
        ----------
        finite : bool, optional
            If True, infinite values are rejected as well.
        """
        self.finite: bool = finite

    def check(self, name: str, value: float | int) -> None:
        """Check that ``value`` is not negative.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : float or int
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is negative or NaN, or infinite when
            ``finite`` is True.
        """
        if not value >= 0 or (self.finite and not math.isfinite(value)):
            qualifier = "non-negative finite" if self.finite else "non-negative"
            raise InvalidParameterError(f"{name} must be a {qualifier} number, got {value!r}.")


class Positive(Constraint[float | int]):
    """Constraint for a number strictly greater than zero."""

    def __init__(self, *, finite: bool = False) -> None:
        """Initialize this constraint.

        Parameters
        ----------
        finite : bool, optional
            If True, infinite values are rejected as well.
        """
        self.finite: bool = finite

    def check(self, name: str, value: float | int) -> None:
        """Check that ``value`` is strictly positive.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : float or int
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is zero, negative or NaN, or infinite when
            ``finite`` is True.
        """
        if not value > 0 or (self.finite and not math.isfinite(value)):
            qualifier = "positive finite" if self.finite else "positive"
            raise InvalidParameterError(f"{name} must be a {qualifier} number, got {value!r}.")


class Finite(Constraint[float | int]):
    """Constraint for a finite number.

    Any real number is accepted, negative or zero as well. NaN and both
    infinities are rejected.
    """

    def check(self, name: str, value: float | int) -> None:
        """Check that ``value`` is neither NaN nor infinite.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : float or int
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is NaN or infinite.
        """
        if not math.isfinite(value):
            raise InvalidParameterError(f"{name} must be a finite number, got {value!r}.")


class InRange(Constraint[float | int]):
    """Constraint for a number in the interval between ``low`` and ``high``.

    The interval is closed by default, ``[low, high]``. ``closed`` can leave
    out one or both ends.
    """

    def __init__(self, *, low: float | int, high: float | int, closed: _Closed = "both") -> None:
        """Initialize this constraint with the interval bounds and ends.

        Parameters
        ----------
        low : float or int
            Lower bound of the interval.
        high : float or int
            Upper bound of the interval.
        closed : {"both", "neither", "left", "right"}, optional
            Which ends belong to the interval: ``"both"`` (the default) for
            ``[low, high]``, ``"neither"`` for ``(low, high)``, ``"left"``
            for ``[low, high)`` and ``"right"`` for ``(low, high]``.
        """
        self.low: float | int = low
        self.high: float | int = high
        self.closed: _Closed = closed

    def check(self, name: str, value: float | int) -> None:
        """Check that ``value`` lies in the interval.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : float or int
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is outside the interval or NaN.
        """
        left_closed = self.closed in ("both", "left")
        right_closed = self.closed in ("both", "right")
        above_low = self.low <= value if left_closed else self.low < value
        below_high = value <= self.high if right_closed else value < self.high

        if not (above_low and below_high):
            opening = "[" if left_closed else "("
            closing = "]" if right_closed else ")"
            raise InvalidParameterError(
                f"{name} must be in {opening}{self.low}, {self.high}{closing}, got {value!r}."
            )


class Choice(Constraint[str]):
    """Constraint for a value taken from a fixed set of strings."""

    def __init__(self, options: Collection[str], /) -> None:
        """Initialize this constraint with the allowed values.

        Parameters
        ----------
        options : collection of str
            Allowed values. The error message lists them in iteration order,
            so pass an ordered collection such as a tuple.
        """
        self.options: Collection[str] = options

    def check(self, name: str, value: str) -> None:
        """Check that ``value`` is one of the allowed options.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : str
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is not in ``options``.
        """
        if value not in self.options:
            options = ", ".join(repr(choice) for choice in self.options)
            raise InvalidParameterError(f"{name} must be one of {options}, got {value!r}.")


class Bool(Constraint[bool]):
    """Constraint for a boolean flag.

    Python ``bool`` and ``numpy.bool_`` are accepted. Other values,
    including the integers 0 and 1, are rejected.
    """

    def check(self, name: str, value: bool) -> None:
        """Check that ``value`` is a boolean.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : bool
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is not a boolean.
        """
        if not isinstance(value, bool | np.bool_):
            raise InvalidParameterError(f"{name} must be a bool, got {value!r}.")


class OrNone[T](Constraint[T | None]):
    """Constraint that also allows None, otherwise defers to another one."""

    def __init__(self, inner: Constraint[T], /) -> None:
        """Initialize this constraint with the one applied to non-None values.

        Parameters
        ----------
        inner : Constraint
            Constraint applied when the value is not None.
        """
        self.inner: Constraint[T] = inner

    def check(self, name: str, value: T | None) -> None:
        """Accept None, otherwise check ``value`` with ``inner``.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : object or None
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If ``value`` is not None and violates ``inner``.
        """
        if value is None:
            return
        self.inner.check(name, value)


class AnyOf(Constraint[Any]):
    """Constraint that accepts a value if any one of several constraints does."""

    def __init__(self, *options: Constraint[Any]) -> None:
        """Initialize this constraint with the alternatives.

        Parameters
        ----------
        *options : Constraint
            Alternatives tried in order. The value is accepted as soon as one
            of them accepts it, so put the most common form first.

        Raises
        ------
        ValueError
            If no alternative is given.
        """
        if not options:
            raise ValueError("AnyOf needs at least one constraint.")
        self.options: tuple[Constraint[Any], ...] = options

    def check(self, name: str, value: Any) -> None:
        """Accept ``value`` if at least one alternative accepts it.

        Parameters
        ----------
        name : str
            Parameter name, used in the error message.
        value : object
            Parameter value to check.

        Raises
        ------
        InvalidParameterError
            If every alternative rejects ``value``. The message lists what
            each alternative requires.
        """
        reasons: list[str] = []
        for option in self.options:
            try:
                option.check(name, value)
            except InvalidParameterError as error:
                reasons.append(_requirement(str(error), name, value))
            else:
                return
        raise InvalidParameterError(
            f"{name} is invalid, got {value!r}. One of these must hold: {'; '.join(reasons)}."
        )


def _requirement(message: str, name: str, value: object) -> str:
    """Cut the parameter name and the received value out of an error message.

    Parameters
    ----------
    message : str
        Message raised by a constraint, normally ``"<name> must ..., got <value>."``.
    name : str
        Parameter name the message starts with.
    value : object
        Value the message ends with.

    Returns
    -------
    str
        The requirement alone, such as ``"must be an integer"``. A message
        that does not have the usual shape is returned unchanged.
    """
    return message.removeprefix(f"{name} ").removesuffix(f", got {value!r}.")
