"""Tests for the blocks of query points of the distance-based models."""

import numpy as np
import pytest

from pyml.core import _blocks
from pyml.core._blocks import block_slices


class TestBlockSlices:
    @pytest.mark.parametrize("n_queries", [0, 1, 7, 10, 11, 100])
    def test_blocks_cover_every_query_point_once(self, monkeypatch, n_queries):
        monkeypatch.setattr(_blocks, "MAX_BLOCK_ELEMENTS", 30)
        points = np.arange(n_queries)

        covered = np.concatenate(
            [points[:0], *(points[block] for block in block_slices(n_queries, 5))]
        )

        np.testing.assert_array_equal(covered, points)

    def test_block_size_is_the_limit_divided_by_the_reference_size(self, monkeypatch):
        monkeypatch.setattr(_blocks, "MAX_BLOCK_ELEMENTS", 30)

        blocks = list(block_slices(14, 5))

        assert blocks == [slice(0, 6), slice(6, 12), slice(12, 18)]

    def test_a_block_holds_at_least_one_point(self, monkeypatch):
        monkeypatch.setattr(_blocks, "MAX_BLOCK_ELEMENTS", 4)

        blocks = list(block_slices(3, 100))

        assert blocks == [slice(0, 1), slice(1, 2), slice(2, 3)]

    def test_one_block_when_the_whole_matrix_fits(self, monkeypatch):
        monkeypatch.setattr(_blocks, "MAX_BLOCK_ELEMENTS", 1000)

        blocks = list(block_slices(10, 10))

        assert len(blocks) == 1
        assert np.arange(10)[blocks[0]].shape == (10,)

    def test_no_blocks_without_query_points(self):
        assert list(block_slices(0, 10)) == []

    def test_default_limit_is_about_32_megabytes_of_float64(self):
        assert _blocks.MAX_BLOCK_ELEMENTS * 8 == 32 * 2**20
