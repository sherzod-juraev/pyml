"""Blocks of query points for the models that compute a distance matrix.

The distance-based models (the nearest neighbors models and DBSCAN) compare every query point with
every reference sample. The matrix of all the distances may not fit in memory, so the query points
are processed in blocks, and one block is a slice of the query points.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

MAX_BLOCK_ELEMENTS = 1 << 22  # distances computed at once: about 32 MB of float64


def block_slices(n_queries: int, n_reference: int, /) -> Iterator[slice]:
    """Split the query points into blocks whose distance matrix has a bounded size.

    A block of ``b`` query points has ``b * n_reference`` distances. The blocks are as large as
    possible while the distances of one block stay within ``MAX_BLOCK_ELEMENTS``, and a block holds
    at least one point, so a reference set larger than the limit is still processed.

    Parameters
    ----------
    n_queries : int
        Number of query points.
    n_reference : int
        Number of reference samples that each query point is compared with. At least 1.

    Yields
    ------
    slice
        Consecutive slices that together cover ``range(n_queries)`` without overlap. The last slice
        may reach beyond ``n_queries``, which a slice of an array allows. Nothing is yielded when
        ``n_queries`` is 0.
    """
    block_size = max(1, MAX_BLOCK_ELEMENTS // n_reference)
    for start in range(0, n_queries, block_size):
        yield slice(start, start + block_size)
