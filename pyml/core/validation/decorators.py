"""Decorators that check arguments and the state of an estimator before a function runs.

``validate_params`` attaches a Constraint to each named argument of a function. The
arguments are checked on every call, before the function body runs, so the function
itself needs no checking code.

``validate_hyperparams`` decorates a method of an estimator, such as ``fit``. It checks
the ``__init__`` parameters of the estimator against the constraints that its class
declares in ``_param_constraints``.

``validate_data`` decorates a method of an estimator that takes ``X``, such as ``fit`` or
``predict``. It checks the state of the estimator and the arrays of the call, in the
functions of ``estimator_validator`` and ``data_validator``.
"""

from __future__ import annotations

import inspect
from functools import wraps
from typing import TYPE_CHECKING

from .data_validator import validate_feature_matrix, validate_sample_count, validate_target
from .estimator_validator import validate_is_fitted, validate_n_features

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, Concatenate, Literal

    from ..protocols import SupportsDataValidation, SupportsParamConstraints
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


def validate_data[S: SupportsDataValidation, **P, R](
    *,
    fit: bool = False,
    y: Literal["classifier", "regressor"] | None = None,
    n_features: bool = True,
) -> Callable[[Callable[Concatenate[S, P], R]], Callable[Concatenate[S, P], R]]:
    """Check the state of an estimator and the arrays of a call before a method runs.

    The arrays are found by the names of the parameters of the method, so a value is
    checked the same way whether it is passed by position or by keyword. The method must
    have a parameter ``X``, and a parameter ``y`` when ``y`` is given. The decorated
    method keeps its name, docstring and signature, and a call with missing or extra
    arguments raises the usual ``TypeError`` of Python.

    The checks run in this order, and the first problem is raised:

    1. The estimator is fitted, unless ``fit`` is True.
    2. X is a well-formed feature matrix.
    3. y is a well-formed target of the given kind, when ``y`` is given.
    4. X has the number of features seen during fit, unless ``fit`` is True or
       ``n_features`` is False.
    5. X and y have the same number of samples, when ``y`` is given.

    Parameters
    ----------
    fit : bool, default=False
        True for a method that fits the estimator, such as ``fit``. The estimator does not
        need to be fitted then, and the feature count of X is not compared, because a new
        fit may use other data. ``n_features`` has no effect when ``fit`` is True.
    y : {"classifier", "regressor"} or None, default=None
        The kind of the target ``y`` of the method: integer class labels for
        ``"classifier"``, finite floating-point values for ``"regressor"``. None for a
        method with no ``y``, which is then not checked.
    n_features : bool, default=True
        Whether to check that X has the number of features seen during fit. Set it to
        False for a method that may take another number, such as ``inverse_transform``.

    Returns
    -------
    Callable
        A decorator that wraps a method with the checks.

    Raises
    ------
    NotFittedError
        When the decorated method is called, if the estimator is not fitted and ``fit``
        is False.
    ValueError
        When the decorated method is called, if X or y has a wrong number of dimensions
        or contains NaN, infinite or out-of-range values.
    TypeError
        When the decorated method is called, if X or y has a wrong dtype, or if the
        arguments do not match the signature of the method.
    ShapeMismatchError
        When the decorated method is called, if X has another number of features than at
        fit, or X and y have a different number of samples.
    """

    def decorator(func: Callable[Concatenate[S, P], R]) -> Callable[Concatenate[S, P], R]:
        """Wrap ``func`` so that the state and the arrays are checked before it runs.

        Parameters
        ----------
        func : Callable
            The method to wrap. Its first parameter is ``self``.

        Returns
        -------
        Callable
            The wrapped method, with the signature of ``func``.
        """
        signature = inspect.signature(func)

        @wraps(func)
        def wrapper(self: S, /, *args: P.args, **kwargs: P.kwargs) -> R:
            """Check the state and the arrays of this call, then run the wrapped method.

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
            NotFittedError
                If the estimator is not fitted and ``fit`` is False.
            ValueError
                If X or y has a wrong number of dimensions or contains NaN, infinite or
                out-of-range values.
            TypeError
                If X or y has a wrong dtype, or the arguments do not match the signature.
            ShapeMismatchError
                If X has another number of features than at fit, or X and y have a
                different number of samples.
            """
            bound = signature.bind(self, *args, **kwargs)

            if not fit:
                validate_is_fitted(self)
            feature_matrix = bound.arguments["X"]
            validate_feature_matrix(feature_matrix)

            if y is not None:
                validate_target(bound.arguments["y"], y)

            if not fit and n_features:
                validate_n_features(self, feature_matrix)

            if y is not None:
                target = bound.arguments["y"]
                validate_sample_count(feature_matrix, target)

            return func(self, *args, **kwargs)

        return wrapper

    return decorator
