"""Tests for the shared hyper-parameter options in pyml.core.options."""

from typing import get_args

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from pyml.core.exceptions import InvalidParameterError
from pyml.core.options import (
    DISTANCE_METRIC,
    NEIGHBORS_WEIGHTS,
    DistanceMetric,
    NeighborsWeights,
)


class TestDistanceMetric:
    def test_constraint_allows_exactly_the_literal_values(self):
        assert tuple(DISTANCE_METRIC.options) == get_args(DistanceMetric)

    def test_literal_lists_the_supported_metrics_without_repeats(self):
        values = get_args(DistanceMetric)

        assert set(values) == {"euclidean", "cityblock", "chebyshev"}
        assert len(set(values)) == len(values)

    @pytest.mark.parametrize("metric", get_args(DistanceMetric))
    def test_accepts_each_supported_metric(self, metric):
        DISTANCE_METRIC.check("metric", metric)

    @pytest.mark.parametrize("metric", get_args(DistanceMetric))
    def test_every_metric_is_understood_by_scipy(self, metric):
        point = np.zeros((1, 2))

        assert cdist(point, point, metric=metric).shape == (1, 1)

    def test_rejects_an_unknown_metric_with_the_historical_message(self):
        with pytest.raises(InvalidParameterError) as info:
            DISTANCE_METRIC.check("metric", "manhattan")

        assert str(info.value) == (
            "metric must be one of 'euclidean', 'cityblock', 'chebyshev', got 'manhattan'."
        )


class TestNeighborsWeights:
    def test_constraint_allows_exactly_the_literal_values(self):
        assert tuple(NEIGHBORS_WEIGHTS.options) == get_args(NeighborsWeights)

    @pytest.mark.parametrize("weights", ["uniform", "distance"])
    def test_accepts_each_supported_weighting(self, weights):
        NEIGHBORS_WEIGHTS.check("weights", weights)

    def test_rejects_an_unknown_weighting_with_the_historical_message(self):
        with pytest.raises(InvalidParameterError) as info:
            NEIGHBORS_WEIGHTS.check("weights", "inverse")

        assert str(info.value) == "weights must be one of 'uniform', 'distance', got 'inverse'."
