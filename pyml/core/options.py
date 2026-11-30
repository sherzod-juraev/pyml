"""Shared sets of allowed string values for hyper-parameters.

Each option is declared once and gives two names: a ``Literal`` type for
annotations and a ready ``Choice`` constraint for ``_param_constraints``
tables. Both come from the same ``Literal``, so the annotation and the
runtime check cannot drift apart. An option used by several model families
has a plain name (``DistanceMetric``); one used by a single family carries
the family prefix (``NeighborsWeights``).
"""

from typing import Literal, get_args

from .validation.constraints import Choice

DistanceMetric = Literal["euclidean", "cityblock", "chebyshev"]
"""Distance metric used by the neighbors models and DBSCAN."""

DISTANCE_METRIC = Choice(get_args(DistanceMetric))
"""Constraint allowing exactly the values of ``DistanceMetric``."""

NeighborsWeights = Literal["uniform", "distance"]
"""How the neighbors models weight the points they average or vote over."""

NEIGHBORS_WEIGHTS = Choice(get_args(NeighborsWeights))
"""Constraint allowing exactly the values of ``NeighborsWeights``."""
