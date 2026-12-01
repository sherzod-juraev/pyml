"""Tests for the pure functions shared by the linear and logistic bases."""

import numpy as np

from pyml.linear_model._functions import linear_output, positive_probability


class TestLinearOutput:
    def test_matches_an_explicit_sum(self, rng):
        X = rng.uniform(-5, 5, size=(6, 3))
        coef = np.array([2.0, -1.0, 0.5])
        intercept = 4.0

        result = linear_output(X, coef, intercept)

        expected = [sum(row[j] * coef[j] for j in range(3)) + intercept for row in X]
        assert np.allclose(result, expected)

    def test_returns_one_value_per_sample(self, rng):
        X = rng.random((7, 3))

        result = linear_output(X, np.zeros(3), 0.0)

        assert result.shape == (7,)

    def test_zero_coefficients_give_the_intercept(self, rng):
        X = rng.random((5, 2))

        result = linear_output(X, np.zeros(2), 3.5)

        assert np.array_equal(result, np.full(5, 3.5))

    def test_does_not_change_its_inputs(self, rng):
        X = rng.random((5, 2))
        coef = rng.random(2)
        X_before, coef_before = X.copy(), coef.copy()

        linear_output(X, coef, 1.0)

        assert np.array_equal(X, X_before)
        assert np.array_equal(coef, coef_before)


class TestPositiveProbability:
    def test_matches_the_sigmoid_of_the_linear_output(self, rng):
        X = rng.uniform(-3, 3, size=(8, 3))
        coef = np.array([1.5, -2.0, 0.5])
        intercept = -0.5

        result = positive_probability(X, coef, intercept)

        z = X @ coef + intercept
        assert np.allclose(result, 1 / (1 + np.exp(-z)))

    def test_zero_linear_output_gives_one_half(self):
        X = np.zeros((4, 2))

        result = positive_probability(X, np.array([1.0, -1.0]), 0.0)

        assert np.allclose(result, 0.5)

    def test_opposite_linear_outputs_give_complementary_probabilities(self, rng):
        X = rng.uniform(-3, 3, size=(6, 2))
        coef = np.array([0.7, -1.2])

        positive = positive_probability(X, coef, 0.3)
        negative = positive_probability(-X, coef, -0.3)

        assert np.allclose(positive + negative, 1.0)

    def test_extreme_values_stay_inside_the_open_unit_interval(self):
        X = np.array([[-1000.0], [1000.0], [1e6], [-1e6]])

        with np.errstate(all="raise"):
            result = positive_probability(X, np.array([1.0]), 0.0)

        assert np.all(result > 0.0)
        assert np.all(result < 1.0)
        assert np.all(np.isfinite(np.log(result)))
        assert np.all(np.isfinite(np.log(1 - result)))

    def test_returns_one_value_per_sample(self, rng):
        X = rng.random((7, 3))

        result = positive_probability(X, np.zeros(3), 0.0)

        assert result.shape == (7,)

    def test_does_not_change_its_inputs(self, rng):
        X = rng.random((5, 2))
        coef = rng.random(2)
        X_before, coef_before = X.copy(), coef.copy()

        positive_probability(X, coef, 1.0)

        assert np.array_equal(X, X_before)
        assert np.array_equal(coef, coef_before)
