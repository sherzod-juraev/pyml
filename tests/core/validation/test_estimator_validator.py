"""Tests for the estimator-state checks in pyml.core.validation.estimator_validator."""

import numpy as np
import pytest

from pyml.core.exceptions import NotFittedError, ShapeMismatchError
from pyml.core.validation.estimator_validator import validate_is_fitted, validate_n_features


class _Estimator:
    def __init__(self, is_fitted: bool = False, n_features: int = 0) -> None:
        self.is_fitted_ = is_fitted
        self.n_features_in_ = n_features


class TestValidateIsFitted:
    def test_raises_not_fitted_error_when_not_fitted(self):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError):
            validate_is_fitted(estimator)

    def test_does_not_raise_when_fitted(self):
        estimator = _Estimator(is_fitted=True)

        validate_is_fitted(estimator)

    def test_message_mentions_class_name(self):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError, match="_Estimator"):
            validate_is_fitted(estimator)

    def test_message_asks_to_call_fit(self):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError, match="Call 'fit'"):
            validate_is_fitted(estimator)

    def test_message_separates_its_two_sentences(self):
        estimator = _Estimator(is_fitted=False)

        with pytest.raises(NotFittedError, match=r"fitted yet\. Call 'fit'"):
            validate_is_fitted(estimator)


class TestValidateNFeatures:
    def test_does_not_raise_when_feature_count_matches(self):
        estimator = _Estimator(is_fitted=True, n_features=4)

        validate_n_features(estimator, np.zeros((3, 4)))

    def test_raises_shape_mismatch_error_when_feature_count_differs(self):
        estimator = _Estimator(is_fitted=True, n_features=4)

        with pytest.raises(ShapeMismatchError):
            validate_n_features(estimator, np.zeros((3, 5)))

    def test_message_has_both_counts_and_class_name(self):
        estimator = _Estimator(is_fitted=True, n_features=4)

        with pytest.raises(
            ShapeMismatchError, match=r"_Estimator was fitted with 4 features"
        ) as info:
            validate_n_features(estimator, np.zeros((3, 5)))

        assert "X has 5 features" in str(info.value)

    def test_does_not_check_fitted_state(self):
        estimator = _Estimator(is_fitted=False, n_features=4)

        validate_n_features(estimator, np.zeros((3, 4)))
