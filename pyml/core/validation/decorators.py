"""Decorators that check values against constraints before a function runs.

``validate_params`` attaches a Constraint to each named argument of a function. The
arguments are checked on every call, before the function body runs, so the function
itself needs no checking code.

``validate_hyperparams`` decorates a method of an estimator, such as ``fit``. It checks
the ``__init__`` parameters of the estimator against the constraints that its class
declares in ``_param_constraints``.
"""

from __future__ import annotations

import inspect
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, Concatenate

    from ..protocols import SupportsParamConstraints
    from .constraints import Constraint


def validate_params[**P, R](
    **checks: Constraint[Any],
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Check the named arguments of a function against constraints before each call.

    The arguments are matched to parameter names with the signature of the function, so
    a value is checked the same way whether it is passed by position, by keyword or left
    to its default. The decorated function keeps its name, docstring and signature.

    Parameters
    ----------
    **checks : Constraint
        Maps the name of a parameter of the decorated function to the Constraint that
        its value must satisfy.

    Returns
    -------
    Callable
        A decorator that wraps a function with the checks.

    Raises
    ------
    TypeError
        When the decorator is applied, if a name in ``checks`` is not a parameter of the
        decorated function.
    InvalidParameterError
        When the decorated function is called, if an argument violates its constraint.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        """Wrap ``func`` so that its arguments are checked before it runs.

        Parameters
        ----------
        func : Callable
            Function to wrap.

        Returns
        -------
        Callable
            The wrapped function, with the signature of ``func``.

        Raises
        ------
        TypeError
            If a name in ``checks`` is not a parameter of ``func``.
        """
        signature = inspect.signature(func)
        for name in checks:
            if name not in signature.parameters:
                raise TypeError(f"{func.__name__} has no parameter {name!r}")

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            """Check the arguments of this call, then run the wrapped function.

            Parameters
            ----------
            *args : P.args
                Positional arguments of the call.
            **kwargs : P.kwargs
                Keyword arguments of the call.

            Returns
            -------
            R
                The value returned by the wrapped function.

            Raises
            ------
            InvalidParameterError
                If an argument violates its constraint.
            """
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for name, constraint in checks.items():
                constraint.check(name, bound.arguments[name])
            return func(*args, **kwargs)

        return wrapper

    return decorator


def validate_hyperparams[S: SupportsParamConstraints, **P, R](
    func: Callable[Concatenate[S, P], R],
) -> Callable[Concatenate[S, P], R]:
    """Check the hyper-parameters of an estimator before its method runs.

    On each call, every constraint in ``_param_constraints`` of the class of ``self`` is
    checked against the attribute of ``self`` with the same name, then the method runs.
    The table is read at call time, so one decorator on a base class serves each
    subclass with its own merged table. The decorated method keeps its name, docstring
    and signature.

    Parameters
    ----------
    func : Callable
        The method to wrap. Its first parameter is ``self``.

    Returns
    -------
    Callable
        The wrapped method, with the signature of ``func``.
    """

    @wraps(func)
    def wrapper(self: S, /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Check the hyper-parameters of ``self``, then run the wrapped method.

        Parameters
        ----------
        self : S
            The estimator.
        *args : P.args
            Positional arguments of the call, after ``self``.
        **kwargs : P.kwargs
            Keyword arguments of the call.

        Returns
        -------
        R
            The value returned by the wrapped method.

        Raises
        ------
        InvalidParameterError
            If a hyper-parameter violates its constraint.
        AttributeError
            If a name in ``_param_constraints`` is not an attribute of ``self``.
        """
        for name, constraint in type(self)._param_constraints.items():
            constraint.check(name, getattr(self, name))
        return func(self, *args, **kwargs)

    return wrapper
