"""Tests for RidgeClassifier."""

import numpy as np
import pytest

from pyml.core.exceptions import InvalidParameterError
from pyml.linear_model import LogisticRegression, RidgeClassifier


class TestInit:
    def test_defaults(self):
        params = RidgeClassifier().get_params()

        assert params == {
            "learning_rate": 0.01,
            "max_iter": 1000,
            "tol": 1e-4,
            "fit_intercept": True,
            "alpha": 1.0,
        }


class TestFit:
    def test_separates_linearly_separable_classes(self, two_blobs):
        X, y = two_blobs()

        model = RidgeClassifier(alpha=0.01, learning_rate=0.1, max_iter=5000).fit(X, y)

        assert model.score(X, y) > 0.95

    def test_higher_alpha_shrinks_coefficients_more(self, two_blobs):
        X, y = two_blobs()

        low_alpha = RidgeClassifier(alpha=0.1, learning_rate=0.05, max_iter=5000).fit(X, y)
        high_alpha = RidgeClassifier(alpha=5.0, learning_rate=0.05, max_iter=5000).fit(X, y)

        assert np.sum(high_alpha.coef_**2) < np.sum(low_alpha.coef_**2)

    def test_never_zeroes_out_coefficients(self, two_blobs):
        X, y = two_blobs()

        model = RidgeClassifier(alpha=5.0, learning_rate=0.01, max_iter=10000).fit(X, y)

        assert np.all(model.coef_ != 0.0)

    def test_zero_alpha_matches_logistic_regression(self, two_blobs):
        X, y = two_blobs(n_per_class=30)

        ridge = RidgeClassifier(alpha=0.0, learning_rate=0.05, max_iter=5000).fit(X, y)
        logistic = LogisticRegression(learning_rate=0.05, max_iter=5000).fit(X, y)

        assert np.allclose(ridge.coef_, logistic.coef_, atol=1e-6)

    def test_raises_when_the_fit_diverges(self, two_blobs):
        X, y = two_blobs()
        model = RidgeClassifier(alpha=10.0, learning_rate=1.0, max_iter=5000)

        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="NaN, infinity.*learning_rate"),
        ):
            model.fit(X, y)

    def test_diverging_refit_keeps_the_fitted_model(self, two_blobs):
        X, y = two_blobs()
        model = RidgeClassifier(alpha=0.1, learning_rate=0.05, max_iter=2000).fit(X, y)
        coef, intercept, n_iter = model.coef_.copy(), model.intercept_, model.n_iter_
        before = model.predict_proba(X)
        model.set_params(alpha=10.0, learning_rate=1.0, max_iter=5000)

        with (
            np.errstate(all="ignore"),
            pytest.raises(ValueError, match="NaN, infinity.*learning_rate"),
        ):
            model.fit(X, y)

        assert np.array_equal(model.coef_, coef)
        assert model.intercept_ == intercept
        assert model.n_iter_ == n_iter
        assert np.array_equal(model.predict_proba(X), before)

    def test_first_fit_that_diverges_leaves_the_model_unfitted(self, two_blobs):
        X, y = two_blobs()
        model = RidgeClassifier(alpha=10.0, learning_rate=1.0, max_iter=5000)

        with np.errstate(all="ignore"), pytest.raises(ValueError, match="NaN, infinity"):
            model.fit(X, y)

        assert model.is_fitted_ is False
        assert not hasattr(model, "coef_")
        assert not hasattr(model, "intercept_")
        assert not hasattr(model, "n_iter_")


class TestValidateParams:
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("alpha", -1.0),
            ("learning_rate", 0.0),
        ],
    )
    def test_error_message_names_the_parameter(self, two_blobs, name, value):
        X, y = two_blobs(n_per_class=20)

        with pytest.raises(InvalidParameterError, match=name):
            RidgeClassifier(**{name: value}).fit(X, y)

    @pytest.mark.parametrize("params", [{"alpha": 0.0}])
    def test_accepts_boundary_values(self, two_blobs, params):
        X, y = two_blobs(n_per_class=20)

        model = RidgeClassifier(**params).fit(X, y)

        assert model.is_fitted_ is True
