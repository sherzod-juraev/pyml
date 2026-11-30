"""Tests for the array checks in pyml.core.validation.data_validator."""

import numpy as np
import pytest

from pyml.core.exceptions import ShapeMismatchError
from pyml.core.validation.data_validator import (
    validate_feature_matrix,
    validate_sample_count,
    validate_target,
)


class TestValidateFeatureMatrix:
    def test_accepts_valid_2d_float_array(self, rng):
        X = rng.random((10, 3))

        validate_feature_matrix(X)

    def test_accepts_float32(self, rng):
        X = rng.random((10, 3)).astype(np.float32)

        validate_feature_matrix(X)

    def test_rejects_1d_array(self, rng):
        X = rng.random(10)

        with pytest.raises(ValueError, match="X was expected 2D array, got 1D"):
            validate_feature_matrix(X)

    def test_rejects_3d_array(self, rng):
        X = rng.random((10, 3, 2))

        with pytest.raises(ValueError, match="X was expected 2D array, got 3D"):
            validate_feature_matrix(X)

    def test_rejects_0d_array(self):
        X = np.array(1.0)

        with pytest.raises(ValueError, match="got 0D"):
            validate_feature_matrix(X)

    def test_rejects_integer_dtype(self):
        X = np.array([[1, 2], [3, 4]], dtype=np.int64)

        with pytest.raises(TypeError, match="floating-point type, got int64"):
            validate_feature_matrix(X)  # type: ignore[arg-type]

    def test_rejects_nan(self, rng):
        X = rng.random((5, 2))
        X[0, 0] = np.nan

        with pytest.raises(ValueError, match="NaN"):
            validate_feature_matrix(X)

    def test_rejects_infinity(self, rng):
        X = rng.random((5, 2))
        X[0, 0] = -np.inf

        with pytest.raises(ValueError, match="infinity"):
            validate_feature_matrix(X)

    def test_checks_dimensions_before_dtype(self):
        X = np.array([1, 2, 3], dtype=np.int64)

        with pytest.raises(ValueError, match="2D"):
            validate_feature_matrix(X)  # type: ignore[arg-type]


class TestValidateTargetRegressor:
    def test_accepts_valid_1d_float_array(self, rng):
        y = rng.random(10)

        validate_target(y, "regressor")

    def test_rejects_2d_array(self, rng):
        y = rng.random((10, 1))

        with pytest.raises(ValueError, match="y was expected 1D array, got 2D"):
            validate_target(y, "regressor")

    def test_rejects_0d_array(self):
        y = np.array(1.0)

        with pytest.raises(ValueError, match="got 0D"):
            validate_target(y, "regressor")

    def test_rejects_integer_dtype(self):
        y = np.array([1, 2, 3], dtype=np.int64)

        with pytest.raises(TypeError, match="floating-point numbers, got int64"):
            validate_target(y, "regressor")

    def test_rejects_nan(self, rng):
        y = rng.random(5)
        y[0] = np.nan

        with pytest.raises(ValueError, match="Input y contains NaN"):
            validate_target(y, "regressor")

    def test_rejects_infinity(self, rng):
        y = rng.random(5)
        y[0] = np.inf

        with pytest.raises(ValueError, match="infinity"):
            validate_target(y, "regressor")


class TestValidateTargetClassifier:
    def test_accepts_valid_1d_integer_array(self):
        y = np.array([0, 1, 2, 1, 0], dtype=np.int64)

        validate_target(y, "classifier")

    def test_accepts_other_integer_widths(self):
        y = np.array([0, 1, 1], dtype=np.int8)

        validate_target(y, "classifier")

    def test_rejects_2d_array(self):
        y = np.array([[0, 1], [1, 0]], dtype=np.int64)

        with pytest.raises(ValueError, match="y labels expected 1D array, got 2D"):
            validate_target(y, "classifier")

    def test_rejects_0d_array(self):
        y = np.array(1, dtype=np.int64)

        with pytest.raises(ValueError, match="got 0D"):
            validate_target(y, "classifier")

    def test_rejects_float_dtype(self, rng):
        y = rng.random(5)

        with pytest.raises(TypeError, match="y labels must be integers, got float64"):
            validate_target(y, "classifier")

    def test_rejects_string_labels(self):
        y = np.array(["a", "b", "a"])

        with pytest.raises(TypeError, match="integers"):
            validate_target(y, "classifier")

    def test_does_not_look_for_nan_in_integer_labels(self):
        y = np.array([0, 1, 1], dtype=np.int64)

        validate_target(y, "classifier")


class TestValidateSampleCount:
    def test_accepts_matching_sample_counts(self, rng):
        X = rng.random((10, 3))
        y = rng.random(10)

        validate_sample_count(X, y)

    def test_rejects_mismatched_sample_counts(self, rng):
        X = rng.random((10, 3))
        y = rng.random(5)

        with pytest.raises(ShapeMismatchError, match=r"\[10, 5\]"):
            validate_sample_count(X, y)

    def test_compares_rows_not_features(self, rng):
        X = rng.random((5, 10))
        y = rng.random(5)

        validate_sample_count(X, y)
