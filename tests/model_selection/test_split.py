"""Tests for train_test_split, KFold and StratifiedKFold."""

import numpy as np
import pytest

from pyml.core.exceptions import InvalidParameterError, ShapeMismatchError
from pyml.model_selection import KFold, StratifiedKFold, train_test_split
from pyml.model_selection.split import _BaseKFold


class TestValidation:
    @pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 1.5, np.nan, np.inf])
    def test_rejects_test_size_outside_zero_and_one(self, rng, test_size):
        X = rng.uniform(0, 10, size=(10, 2))
        y = rng.uniform(0, 10, size=10)

        with pytest.raises(InvalidParameterError, match="test_size"):
            train_test_split(X, y, test_size=test_size)

    def test_rejects_test_size_given_by_position(self, rng):
        X = rng.uniform(0, 10, size=(10, 2))
        y = rng.uniform(0, 10, size=10)

        with pytest.raises(InvalidParameterError, match="test_size"):
            train_test_split(X, y, 1.0)

    @pytest.mark.parametrize("shuffle", [1, 0, "yes", None])
    def test_rejects_invalid_shuffle(self, rng, shuffle):
        X = rng.uniform(0, 10, size=(10, 2))
        y = rng.uniform(0, 10, size=10)

        with pytest.raises(InvalidParameterError, match="shuffle"):
            train_test_split(X, y, shuffle=shuffle)

    @pytest.mark.parametrize("random_state", [-1, 1.5, "7", True])
    def test_rejects_invalid_random_state(self, rng, random_state):
        X = rng.uniform(0, 10, size=(10, 2))
        y = rng.uniform(0, 10, size=10)

        with pytest.raises(InvalidParameterError, match="random_state"):
            train_test_split(X, y, random_state=random_state)

    def test_checks_the_parameters_before_the_data(self, rng):
        X_1d = rng.uniform(size=10)

        with pytest.raises(InvalidParameterError, match="test_size"):
            train_test_split(X_1d, rng.uniform(size=10), test_size=1.0)

    def test_rejects_test_size_that_yields_empty_test_set(self, rng):
        X = rng.uniform(0, 10, size=(3, 2))
        y = rng.uniform(0, 10, size=3)

        with pytest.raises(ValueError, match="empty"):
            train_test_split(X, y, test_size=0.1)

    def test_rejects_mismatched_samples(self, rng):
        X = rng.uniform(0, 10, size=(10, 2))
        y = rng.uniform(0, 10, size=5)

        with pytest.raises(ShapeMismatchError):
            train_test_split(X, y)

    def test_rejects_1d_X(self, rng):
        with pytest.raises(ValueError, match="2D"):
            train_test_split(rng.uniform(size=10), rng.uniform(size=10))

    def test_rejects_integer_X(self):
        with pytest.raises(TypeError, match="X must be"):
            train_test_split(np.arange(20).reshape(10, 2), np.arange(10))  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf])
    def test_rejects_non_finite_X(self, rng, bad_value):
        X = rng.uniform(0, 10, size=(10, 2))
        X[3, 1] = bad_value

        with pytest.raises(ValueError, match="NaN, infinity"):
            train_test_split(X, np.arange(10))

    def test_rejects_non_numeric_y(self, rng):
        X = rng.uniform(0, 10, size=(4, 2))

        with pytest.raises(TypeError, match="y must be"):
            train_test_split(X, np.array(["a", "b", "a", "b"]))

    def test_rejects_2d_y(self, rng):
        X = rng.uniform(0, 10, size=(10, 2))

        with pytest.raises(ValueError, match="1D"):
            train_test_split(X, rng.uniform(size=(10, 2)))


class TestSplit:
    def test_split_sizes_match_test_size(self, rng):
        X = rng.uniform(0, 10, size=(100, 2))
        y = rng.uniform(0, 10, size=100)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

        assert X_test.shape[0] == 25
        assert X_train.shape[0] == 75
        assert y_test.shape[0] == 25
        assert y_train.shape[0] == 75

    def test_no_samples_lost_or_duplicated(self, rng):
        X = rng.uniform(0, 10, size=(50, 2))
        y = np.arange(50)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        all_labels = np.concatenate([y_train, y_test])
        assert sorted(all_labels) == list(range(50))

    def test_reproducible_with_same_random_state(self, rng):
        X = rng.uniform(0, 10, size=(50, 2))
        y = np.arange(50)

        split1 = train_test_split(X, y, random_state=42)
        split2 = train_test_split(X, y, random_state=42)

        assert np.array_equal(split1[0], split2[0])
        assert np.array_equal(split1[2], split2[2])

    def test_shuffle_false_preserves_order(self):
        X = np.arange(20.0).reshape(10, 2)
        y = np.arange(10.0)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=False)

        assert np.array_equal(y_test, y[:3])
        assert np.array_equal(y_train, y[3:])


@pytest.fixture(params=[KFold, StratifiedKFold])
def splitter_cls(request):
    return request.param


class TestSplitterInit:
    def test_stores_the_parameters(self, splitter_cls):
        splitter = splitter_cls(3, shuffle=True, random_state=7)

        assert splitter.n_splits == 3
        assert splitter.shuffle is True
        assert splitter.random_state == 7

    def test_defaults(self, splitter_cls):
        splitter = splitter_cls()

        assert splitter.n_splits == 5
        assert splitter.shuffle is False
        assert splitter.random_state is None

    def test_accepts_the_smallest_n_splits_and_numpy_integers(self, splitter_cls):
        splitter_cls(2)
        splitter_cls(np.int64(3), random_state=np.int64(0))

    @pytest.mark.parametrize("n_splits", [1, 0, -2, 2.0, True, "3", None])
    def test_rejects_invalid_n_splits(self, splitter_cls, n_splits):
        with pytest.raises(InvalidParameterError, match="n_splits"):
            splitter_cls(n_splits)

    @pytest.mark.parametrize("shuffle", [1, 0, "yes", None])
    def test_rejects_invalid_shuffle(self, splitter_cls, shuffle):
        with pytest.raises(InvalidParameterError, match="shuffle"):
            splitter_cls(shuffle=shuffle)

    @pytest.mark.parametrize("random_state", [-1, 1.5, "7", True])
    def test_rejects_invalid_random_state(self, splitter_cls, random_state):
        with pytest.raises(InvalidParameterError, match="random_state"):
            splitter_cls(shuffle=True, random_state=random_state)


class TestKFoldSplit:
    @pytest.mark.parametrize("shuffle", [False, True])
    def test_yields_one_pair_per_fold(self, rng, shuffle):
        X = rng.uniform(size=(23, 2))

        folds = list(KFold(5, shuffle=shuffle, random_state=0).split(X))

        assert len(folds) == 5
        assert all(len(pair) == 2 for pair in folds)

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_every_sample_is_validated_exactly_once(self, rng, shuffle):
        X = rng.uniform(size=(23, 2))

        folds = list(KFold(5, shuffle=shuffle, random_state=0).split(X))

        validated = np.concatenate([val_idx for _, val_idx in folds])
        assert np.array_equal(np.sort(validated), np.arange(23))

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_train_is_the_complement_of_the_validation_fold(self, rng, shuffle):
        X = rng.uniform(size=(23, 2))

        for train_idx, val_idx in KFold(5, shuffle=shuffle, random_state=0).split(X):
            assert np.intersect1d(train_idx, val_idx).size == 0
            assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), np.arange(23))

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_indices_are_in_increasing_order(self, rng, shuffle):
        X = rng.uniform(size=(23, 2))

        for train_idx, val_idx in KFold(5, shuffle=shuffle, random_state=0).split(X):
            assert np.all(np.diff(train_idx) > 0)
            assert np.all(np.diff(val_idx) > 0)

    def test_indices_are_integer_arrays(self, rng):
        X = rng.uniform(size=(10, 2))

        train_idx, val_idx = next(KFold(5).split(X))

        assert train_idx.dtype == np.intp
        assert val_idx.dtype == np.intp

    def test_first_folds_get_the_extra_samples(self, rng):
        X = rng.uniform(size=(23, 2))

        sizes = [len(val_idx) for _, val_idx in KFold(5).split(X)]

        assert sizes == [5, 5, 5, 4, 4]

    def test_equal_folds_when_the_samples_divide_evenly(self, rng):
        X = rng.uniform(size=(20, 2))

        sizes = [len(val_idx) for _, val_idx in KFold(4).split(X)]

        assert sizes == [5, 5, 5, 5]

    def test_without_shuffle_the_folds_are_consecutive_blocks(self, rng):
        X = rng.uniform(size=(10, 2))

        folds = list(KFold(5).split(X))

        assert [val_idx.tolist() for _, val_idx in folds] == [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7],
            [8, 9],
        ]
        assert folds[0][0].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]
        assert folds[2][0].tolist() == [0, 1, 2, 3, 6, 7, 8, 9]

    def test_n_splits_equal_to_n_samples_validates_one_sample_at_a_time(self, rng):
        X = rng.uniform(size=(6, 2))

        folds = list(KFold(6).split(X))

        assert [val_idx.tolist() for _, val_idx in folds] == [[i] for i in range(6)]
        assert all(len(train_idx) == 5 for train_idx, _ in folds)

    def test_only_the_number_of_samples_matters(self, rng):
        X = rng.uniform(size=(12, 2))
        other = rng.uniform(size=(12, 7))
        y = rng.uniform(size=12)

        folds = list(KFold(4, shuffle=True, random_state=0).split(X, y))
        same = list(KFold(4, shuffle=True, random_state=0).split(other))

        for (train_a, val_a), (train_b, val_b) in zip(folds, same, strict=True):
            assert np.array_equal(train_a, train_b)
            assert np.array_equal(val_a, val_b)

    def test_rejects_more_folds_than_samples(self, rng):
        X = rng.uniform(size=(4, 2))

        with pytest.raises(InvalidParameterError, match="greater than the number of samples"):
            list(KFold(5).split(X))

    def test_rejects_mismatched_samples_in_y(self, rng):
        X = rng.uniform(size=(10, 2))
        y = rng.uniform(size=7)

        with pytest.raises(ShapeMismatchError):
            list(KFold(5).split(X, y))


class TestKFoldShuffle:
    def test_shuffle_changes_which_samples_form_a_fold(self, rng):
        X = rng.uniform(size=(20, 2))

        plain = [val_idx for _, val_idx in KFold(4).split(X)]
        shuffled = [val_idx for _, val_idx in KFold(4, shuffle=True, random_state=0).split(X)]

        assert any(not np.array_equal(a, b) for a, b in zip(plain, shuffled, strict=True))

    def test_same_random_state_gives_the_same_folds_on_every_call(self, rng):
        X = rng.uniform(size=(30, 2))
        kfold = KFold(5, shuffle=True, random_state=3)

        first = list(kfold.split(X))
        second = list(kfold.split(X))
        other_instance = list(KFold(5, shuffle=True, random_state=3).split(X))

        for a, b, c in zip(first, second, other_instance, strict=True):
            assert np.array_equal(a[1], b[1])
            assert np.array_equal(a[1], c[1])

    def test_different_random_states_give_different_folds(self, rng):
        X = rng.uniform(size=(50, 2))

        first = [val_idx for _, val_idx in KFold(5, shuffle=True, random_state=0).split(X)]
        second = [val_idx for _, val_idx in KFold(5, shuffle=True, random_state=1).split(X)]

        assert any(not np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    def test_folds_are_the_blocks_of_the_indices_shuffled_by_the_seed(self, rng):
        X = rng.uniform(size=(23, 2))
        indices = np.arange(23)
        np.random.default_rng(42).shuffle(indices)

        folds = [val_idx for _, val_idx in KFold(5, shuffle=True, random_state=42).split(X)]

        expected = [np.sort(block) for block in np.array_split(indices, 5)]
        for fold, block in zip(folds, expected, strict=True):
            assert np.array_equal(fold, block)

    def test_random_state_is_ignored_without_shuffle(self, rng):
        X = rng.uniform(size=(12, 2))

        with_seed = list(KFold(4, random_state=7).split(X))
        without = list(KFold(4).split(X))

        for (train_a, val_a), (train_b, val_b) in zip(with_seed, without, strict=True):
            assert np.array_equal(train_a, train_b)
            assert np.array_equal(val_a, val_b)


class TestBaseKFold:
    def test_cannot_be_instantiated(self):
        with pytest.raises(TypeError, match="abstract"):
            _BaseKFold(3)  # type: ignore[abstract]


# The sizes of the classes of the data of TestStratifiedKFold. The share of each class in each
# fold is worked out by hand from them: the labels sorted by class are dealt to the 5 folds in
# turn, so a class of n samples gives n // 5 samples to each fold and one more to some of them.
# Class 0 (59) has positions 0..58, class 1 (71) has 59..129, class 2 (48) has 130..177.
_CLASS_SIZES = [59, 71, 48]
_EXPECTED_SHARES = np.array(
    [
        [12, 14, 10],
        [12, 14, 10],
        [12, 14, 10],
        [12, 14, 9],
        [11, 15, 9],
    ]
)


@pytest.fixture
def three_classes(rng):
    y = rng.permutation(np.repeat(np.arange(3), _CLASS_SIZES))
    X = rng.uniform(size=(y.size, 2))
    return X, y


def _validation_class_counts(splitter: StratifiedKFold, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n_classes = np.unique(y).size
    return np.array(
        [np.bincount(y[val_idx], minlength=n_classes) for _, val_idx in splitter.split(X, y)]
    )


class TestStratifiedKFoldSplit:
    @pytest.mark.parametrize("shuffle", [False, True])
    def test_yields_one_pair_per_fold(self, three_classes, shuffle):
        X, y = three_classes

        folds = list(StratifiedKFold(5, shuffle=shuffle, random_state=0).split(X, y))

        assert len(folds) == 5
        assert all(len(pair) == 2 for pair in folds)

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_every_sample_is_validated_exactly_once(self, three_classes, shuffle):
        X, y = three_classes

        folds = list(StratifiedKFold(5, shuffle=shuffle, random_state=0).split(X, y))

        validated = np.concatenate([val_idx for _, val_idx in folds])
        assert np.array_equal(np.sort(validated), np.arange(y.size))

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_train_is_the_complement_of_the_validation_fold(self, three_classes, shuffle):
        X, y = three_classes

        for train_idx, val_idx in StratifiedKFold(5, shuffle=shuffle, random_state=0).split(X, y):
            assert np.intersect1d(train_idx, val_idx).size == 0
            assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), np.arange(y.size))

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_indices_are_in_increasing_order(self, three_classes, shuffle):
        X, y = three_classes

        for train_idx, val_idx in StratifiedKFold(5, shuffle=shuffle, random_state=0).split(X, y):
            assert np.all(np.diff(train_idx) > 0)
            assert np.all(np.diff(val_idx) > 0)

    def test_indices_are_integer_arrays(self, three_classes):
        X, y = three_classes

        train_idx, val_idx = next(StratifiedKFold(5).split(X, y))

        assert train_idx.dtype == np.intp
        assert val_idx.dtype == np.intp

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_every_fold_gets_its_share_of_every_class(self, three_classes, shuffle):
        X, y = three_classes

        counts = _validation_class_counts(StratifiedKFold(5, shuffle=shuffle, random_state=0), X, y)

        assert np.array_equal(counts, _EXPECTED_SHARES)

    def test_equal_shares_when_every_class_divides_evenly(self, rng):
        y = np.repeat([0, 1, 2], [30, 50, 20])
        X = rng.uniform(size=(100, 2))

        counts = _validation_class_counts(StratifiedKFold(5), X, y)

        assert np.array_equal(counts, np.tile([6, 10, 4], (5, 1)))

    @pytest.mark.parametrize(
        ("class_sizes", "n_splits"),
        [([59, 71, 48], 5), ([10, 10], 3), ([7, 5, 5, 13], 4), ([3, 3, 3], 3), ([2, 40], 2)],
    )
    @pytest.mark.parametrize("shuffle", [False, True])
    def test_classes_and_folds_are_balanced_to_within_one_sample(
        self, rng, class_sizes, n_splits, shuffle
    ):
        y = rng.permutation(np.repeat(np.arange(len(class_sizes)), class_sizes))
        X = rng.uniform(size=(y.size, 2))

        counts = _validation_class_counts(
            StratifiedKFold(n_splits, shuffle=shuffle, random_state=0), X, y
        )

        assert np.array_equal(counts.sum(axis=0), class_sizes)
        assert np.all(counts.max(axis=0) - counts.min(axis=0) <= 1)
        fold_sizes = counts.sum(axis=1)
        assert fold_sizes.max() - fold_sizes.min() <= 1

    def test_the_extra_samples_of_the_classes_do_not_all_go_to_the_first_folds(self, rng):
        # Dividing each class on its own, the first fold would get 3 + 2 samples and the
        # second 2 + 1. Here the classes of 5 and 3 samples give folds of 4 and 4.
        y = np.repeat([0, 1], [5, 3])
        X = rng.uniform(size=(8, 2))

        folds = list(StratifiedKFold(2).split(X, y))

        assert [val_idx.tolist() for _, val_idx in folds] == [[0, 1, 2, 5], [3, 4, 6, 7]]
        assert folds[0][0].tolist() == [3, 4, 6, 7]
        assert folds[1][0].tolist() == [0, 1, 2, 5]

    def test_without_shuffle_a_class_is_divided_in_the_order_of_its_samples(self, rng):
        y = np.array([0, 1] * 5)
        X = rng.uniform(size=(10, 2))

        folds = [val_idx.tolist() for _, val_idx in StratifiedKFold(2).split(X, y)]

        assert folds == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]

    def test_the_order_of_the_samples_does_not_change_the_shares(self, rng):
        y = np.repeat(np.arange(3), _CLASS_SIZES)
        X = rng.uniform(size=(y.size, 2))
        order = rng.permutation(y.size)

        sorted_counts = _validation_class_counts(StratifiedKFold(5), X, y)
        mixed_counts = _validation_class_counts(StratifiedKFold(5), X[order], y[order])

        assert np.array_equal(sorted_counts, mixed_counts)

    def test_the_labels_may_be_any_integers(self, rng):
        y = np.array([10, -3, 7, 10, -3, 7, 10, -3, 7, 10, -3, 7])
        relabelled = np.array([2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1])
        X = rng.uniform(size=(12, 2))

        folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, y))
        expected = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, relabelled))

        for (train_a, val_a), (train_b, val_b) in zip(folds, expected, strict=True):
            assert np.array_equal(train_a, train_b)
            assert np.array_equal(val_a, val_b)

    def test_n_splits_equal_to_the_smallest_class_puts_one_of_its_samples_in_each_fold(self, rng):
        y = np.repeat([0, 1], [4, 9])
        X = rng.uniform(size=(13, 2))

        counts = _validation_class_counts(StratifiedKFold(4), X, y)

        assert counts[:, 0].tolist() == [1, 1, 1, 1]
        assert counts[:, 1].sum() == 9

    def test_only_the_number_of_samples_of_X_matters(self, three_classes, rng):
        X, y = three_classes
        other = rng.uniform(size=(y.size, 7))

        folds = list(StratifiedKFold(4, shuffle=True, random_state=0).split(X, y))
        same = list(StratifiedKFold(4, shuffle=True, random_state=0).split(other, y))

        for (train_a, val_a), (train_b, val_b) in zip(folds, same, strict=True):
            assert np.array_equal(train_a, train_b)
            assert np.array_equal(val_a, val_b)

    def test_errors_are_raised_when_the_first_fold_is_requested(self, rng):
        X = rng.uniform(size=(6, 2))
        y = np.repeat([0, 1], [5, 1])

        folds = StratifiedKFold(3).split(X, y)

        with pytest.raises(InvalidParameterError):
            next(folds)

    def test_rejects_more_folds_than_samples(self, rng):
        X = rng.uniform(size=(4, 2))
        y = np.array([0, 0, 1, 1])

        with pytest.raises(InvalidParameterError, match=r"number of samples, 4\."):
            list(StratifiedKFold(5).split(X, y))

    def test_rejects_more_folds_than_the_smallest_class_has_samples(self, rng):
        X = rng.uniform(size=(10, 2))
        y = np.repeat([0, 1], [2, 8])

        with pytest.raises(InvalidParameterError, match=r"smallest class, 2\."):
            list(StratifiedKFold(3).split(X, y))

    def test_rejects_mismatched_samples_in_y(self, rng):
        X = rng.uniform(size=(10, 2))
        y = np.repeat([0, 1], 3)

        with pytest.raises(ShapeMismatchError):
            list(StratifiedKFold(2).split(X, y))

    def test_rejects_labels_that_are_not_integers(self, rng):
        X = rng.uniform(size=(10, 2))
        y = np.repeat([0.0, 1.0], 5)

        with pytest.raises(TypeError):
            list(StratifiedKFold(2).split(X, y))

    def test_rejects_labels_that_are_not_1d(self, rng):
        X = rng.uniform(size=(10, 2))
        y = np.repeat([0, 1], 5).reshape(10, 1)

        with pytest.raises(ValueError, match="1D"):
            list(StratifiedKFold(2).split(X, y))


class TestStratifiedKFoldShuffle:
    def test_shuffle_changes_which_samples_form_a_fold(self, three_classes):
        X, y = three_classes

        plain = [val_idx for _, val_idx in StratifiedKFold(5).split(X, y)]
        shuffled = [
            val_idx for _, val_idx in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)
        ]

        assert any(not np.array_equal(a, b) for a, b in zip(plain, shuffled, strict=True))

    def test_same_random_state_gives_the_same_folds_on_every_call(self, three_classes):
        X, y = three_classes
        splitter = StratifiedKFold(5, shuffle=True, random_state=3)

        first = list(splitter.split(X, y))
        second = list(splitter.split(X, y))
        other_instance = list(StratifiedKFold(5, shuffle=True, random_state=3).split(X, y))

        for a, b, c in zip(first, second, other_instance, strict=True):
            assert np.array_equal(a[1], b[1])
            assert np.array_equal(a[1], c[1])

    def test_different_random_states_give_different_folds(self, three_classes):
        X, y = three_classes

        first = [
            val_idx for _, val_idx in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)
        ]
        second = [
            val_idx for _, val_idx in StratifiedKFold(5, shuffle=True, random_state=1).split(X, y)
        ]

        assert any(not np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    def test_the_samples_of_each_class_are_shuffled_by_the_seed_one_class_after_another(
        self, three_classes
    ):
        X, y = three_classes
        generator = np.random.default_rng(42)
        expected: list[list[int]] = [[] for _ in range(5)]
        for label in range(3):
            members = np.flatnonzero(y == label)
            generator.shuffle(members)
            pieces = np.split(members, np.cumsum(_EXPECTED_SHARES[:, label])[:-1])
            for fold, piece in enumerate(pieces):
                expected[fold].extend(piece.tolist())

        folds = [
            val_idx for _, val_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)
        ]

        for val_idx, expected_fold in zip(folds, expected, strict=True):
            assert np.array_equal(val_idx, np.sort(expected_fold))

    def test_random_state_is_ignored_without_shuffle(self, three_classes):
        X, y = three_classes

        with_seed = list(StratifiedKFold(4, random_state=7).split(X, y))
        without = list(StratifiedKFold(4).split(X, y))

        for (train_a, val_a), (train_b, val_b) in zip(with_seed, without, strict=True):
            assert np.array_equal(train_a, train_b)
            assert np.array_equal(val_a, val_b)
