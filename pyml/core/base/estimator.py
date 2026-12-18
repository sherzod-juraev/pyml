"""Base estimator providing shared parameter management and fit-state tracking.

Supplies scikit-learn-style get_params/set_params via constructor
signature introspection, along with the is_fitted_ flag and the
n_features_in_ count that the fit methods record after a successful fit. The decorator
``validate_data`` reads both to guard predict/transform calls. Also merges
the parameter constraints that subclasses declare in ``_param_constraints``.
Not part of the public API — subclasses (Regressor, Classifier, Transformer,
Clusterer) provide the actual fit/predict contracts.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

from ..exceptions import InvalidParameterError

if TYPE_CHECKING:
    from typing import Any, ClassVar, Self

    from ..dtypes import FeatureMatrix
    from ..validation.constraints import Constraint


def _is_default(value: object, default: object) -> bool:
    """Tell whether a parameter value is the default of its constructor.

    The two values must have the same type, so ``1`` is not the default
    ``1.0`` and ``True`` is not the default ``1``. A value whose comparison
    has no single truth value, such as an array, counts as the default only
    when it is the very same object.

    Parameters
    ----------
    value : object
        The current value of the parameter.
    default : object
        The default value in the signature of the constructor.

    Returns
    -------
    bool
        True if the value is the default.
    """
    if value is default:
        return True
    if type(value) is not type(default):
        return False
    try:
        return bool(value == default)
    except ValueError:
        return False


class BaseEstimator:
    """Internal base class providing parameter introspection and fit-state tracking.

    Not exposed as part of pyml's public API. Subclasses are responsible
    for calling super().__init__() and for implementing their own
    fit/_fit contract.

    A subclass may declare ``_param_constraints``, a mapping from the name of
    an ``__init__`` parameter to the Constraint that describes its valid
    values. ``__init_subclass__`` merges the tables of all base classes, so a
    subclass lists only the parameters it adds or changes.

    Attributes
    ----------
    is_fitted_ : bool
        Whether the estimator's fit method has completed. A fit that raises
        does not change it.
    n_features_in_ : int
        The number of features seen during fit. It exists only after fit, and
        is stored after the model-specific ``_fit`` has succeeded.
    """

    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {}

    def __init__(self) -> None:
        """Initialize the estimator with is_fitted_ set to False."""
        self.is_fitted_: bool = False

    def get_params(self) -> dict[str, object]:
        """Return the estimator's constructor parameters and values.

        Parameter names are discovered via introspection of __init__, so
        subclasses do not need to override this method as long as
        constructor arguments are stored as same-named attributes.

        Returns
        -------
        dict[str, object]
            Mapping of parameter name to its current value.

        Notes
        -----
        Accessing self.__init__ for signature introspection is flagged by
        mypy as unsound in the general case (a subclass could theoretically
        override __init__ with an incompatible signature). This is
        suppressed here because the method only inspects the signature and
        never calls it.
        """
        signature = inspect.signature(self.__init__)  # type: ignore[misc]
        params = {}
        for p in signature.parameters.values():
            if p.name != "self" and p.kind != p.VAR_KEYWORD and p.kind != p.VAR_POSITIONAL:
                params[p.name] = getattr(self, p.name)
        return params

    def set_params(self, **params: object) -> Self:
        """Set one or more constructor parameters on this estimator.

        Parameters
        ----------
        **params : object
            Parameter names and values to set. Each name must match an
            existing constructor parameter.

        Returns
        -------
        Self
            This estimator instance, for method chaining.

        Raises
        ------
        InvalidParameterError
            If a given parameter name does not match any of the estimator's
            constructor arguments.
        """
        if not params:
            return self
        accepted_params = self.get_params()
        for key, val in params.items():
            if key not in accepted_params:
                raise InvalidParameterError(
                    f"Invalid parameter {key} for {type(self).__name__}. "
                    f"Valid parameters are: {', '.join(accepted_params.keys())}"
                )
            setattr(self, key, val)
        return self

    def __repr__(self) -> str:
        """Return the class name with the parameters that differ from their defaults.

        .. versionadded:: 0.9.5

        The parameters are listed in the order of the constructor signature and
        written with ``repr``, so a nested estimator is shown with its own
        representation. A parameter that has no default is always listed. The
        result is a single line, and ``str`` gives the same text.

        Returns
        -------
        str
            The constructor call that rebuilds the estimator, for example
            ``Ridge(alpha=0.5)``.

        Notes
        -----
        Accessing self.__init__ for signature introspection is flagged by
        mypy for the same reason as in ``get_params``, and is suppressed here
        because the method only reads the defaults and never calls it.
        """
        signature = inspect.signature(self.__init__)  # type: ignore[misc]
        shown = [
            f"{name}={value!r}"
            for name, value in self.get_params().items()
            if not _is_default(value, signature.parameters[name].default)
        ]
        return f"{type(self).__name__}({', '.join(shown)})"

    def _set_n_features(self, X: FeatureMatrix, /) -> None:
        """Record the number of features seen during fit.

        Called by the ``fit`` methods after ``_fit`` has returned, so a failed
        fit does not change it.

        Parameters
        ----------
        X : FeatureMatrix
            Training data of shape (n_samples, n_features).
        """
        self.n_features_in_: int = X.shape[1]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Merge the parameter constraints of the base classes into this subclass.

        Runs once, when the subclass is created. The ``_param_constraints``
        tables are merged from the most basic base class to the subclass, so
        the subclass overrides a constraint that a base class declared for the
        same parameter. The merged table is a new dict, so no two classes
        share one.

        Parameters
        ----------
        **kwargs : Any
            Passed on to ``super().__init_subclass__``.
        """
        super().__init_subclass__(**kwargs)
        param_constraints: dict[str, Constraint[Any]] = {}

        for base in reversed(cls.__mro__[1:]):
            param_constraints.update(getattr(base, "_param_constraints", {}))
        param_constraints.update(getattr(cls, "_param_constraints", {}))
        cls._param_constraints = param_constraints
