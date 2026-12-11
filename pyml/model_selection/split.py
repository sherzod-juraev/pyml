"""Utilities for splitting data into training, validation and test sets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ..core.exceptions import InvalidParameterError, ShapeMismatchError
from ..core.validation.constraints import Bool, InRange, Integer, OrNone
from ..core.validation.data_validator import validate_sample_count, validate_target
from ..core.validation.decorators import validate_params

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    import numpy.typing as npt

    from ..core.dtypes import ClassificationTarget, FeatureMatrix, RegressionTarget


def _validate_inputs(
    X: FeatureMatrix, y: ClassificationTarget | RegressionTarget, test_size: float, /
) -> None:
    """Validate X, y, and test_size for train_test_split.

    Parameters
    ----------
    X : FeatureMatrix
        Feature matrix to split.
    y : ClassificationTarget or RegressionTarget
        Target values to split.
    test_size : float
        Proportion of the data to allocate to the test set.

    Raises
    ------
    ValueError
        If X or y is not the expected number of dimensions, X contains
        NaN/infinite values, or the resulting test set would be empty.
    TypeError
        If X is not floating-point, or y is neither floating-point nor
        integer.
    ShapeMismatchError
        If X and y have a different number of samples.
    """
    if X.ndim != 2:
        raise ValueError(f"X was expected 2D array, got {X.ndim}D array.")
    if not np.issubdtype(X.dtype, np.floating):
        raise TypeError(f"X must be of floating-point type, got {X.dtype.name}")
    if np.any(~np.isfinite(X)):
        raise ValueError(
            f"Input X contains NaN, infinity or a value too large for dtype('{X.dtype.name}')"
        )
    if not np.issubdtype(y.dtype, np.integer) and not np.issubdtype(y.dtype, np.floating):
        raise TypeError(f"y must be floating-points numbers or integers, got {y.dtype.name}")
    if y.ndim != 1:
        raise ValueError(f"y expected 1D array, got {y.ndim}D array.")
    if X.shape[0] != y.shape[0]:
        raise ShapeMismatchError(
            "Found input variables with inconsistent numbers of samples: "
            f"[{X.shape[0]}, {y.shape[0]}]"
        )
    n_test = int(X.shape[0] * test_size)
    if n_test == 0:
        raise ValueError(
            f"With n_samples={X.shape[0]} and test_size={test_size}, "
            f"the resulting test set will be empty. Adjust test_size or provide more data."
        )


@validate_params(
    test_size=InRange(low=0.0, high=1.0, closed="neither"),
    shuffle=Bool(),
    random_state=OrNone(Integer(minimum=0)),
)
def train_test_split(
    X: FeatureMatrix,
    y: ClassificationTarget | RegressionTarget,
    test_size: float = 0.2,
    random_state: int | None = None,
    shuffle: bool = True,
) -> tuple[
    FeatureMatrix,
    FeatureMatrix,
    ClassificationTarget | RegressionTarget,
    ClassificationTarget | RegressionTarget,
]:
    """Split feature and target arrays into random train and test subsets.

    .. versionchanged:: 0.9.3
        A ``test_size`` outside ``(0, 1)`` raises ``InvalidParameterError``
        instead of ``ValueError``. ``shuffle`` and ``random_state`` are
        checked as well.

    Parameters
    ----------
    X : FeatureMatrix
        Feature matrix of shape (n_samples, n_features).
    y : ClassificationTarget or RegressionTarget
        Target values of shape (n_samples,).
    test_size : float, optional
        Proportion of the data to allocate to the test set, strictly
        between 0 and 1.
    random_state : int or None, optional
        Seed for the random number generator used to shuffle the data,
        for reproducible splits. If None, the split is not reproducible
        across calls.
    shuffle : bool, optional
        Whether to shuffle the data before splitting. If False, the
        first samples become the training set and the last become the
        test set, in their original order.

    Returns
    -------
    tuple[
        FeatureMatrix,
        FeatureMatrix,
        ClassificationTarget | RegressionTarget,
        ClassificationTarget | RegressionTarget,
    ]
        X_train, X_test, y_train, y_test, in that order.

    Raises
    ------
    InvalidParameterError
        If test_size is not strictly between 0 and 1, shuffle is not a
        bool, or random_state is neither None nor a non-negative
        integer.
    ValueError
        If X or y fail shape/finiteness validation, or the resulting
        test set would be empty.
    TypeError
        If X or y have an invalid dtype.
    ShapeMismatchError
        If X and y have a different number of samples.
    """
    _validate_inputs(X, y, test_size)
    n_test = int(X.shape[0] * test_size)
    indices = np.arange(X.shape[0])
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class _BaseKFold(ABC):
    """Base class of the K-fold splitters.

    It holds the parameters that ``KFold`` and ``StratifiedKFold`` share and the
    checks of ``split`` that do not depend on how the folds are made. A subclass
    implements ``split``. The splitters are not estimators, so this class does
    not inherit from ``BaseEstimator``.

    Attributes
    ----------
    n_splits : int
        The number of folds.
    shuffle : bool
        Whether the samples are shuffled before they are divided into folds.
    random_state : int or None
        The seed of the shuffling.
    """

    @validate_params(
        n_splits=Integer(minimum=2),
        shuffle=Bool(),
        random_state=OrNone(Integer(minimum=0)),
    )
    def __init__(
        self,
        n_splits: int = 5,
        *,
        shuffle: bool = False,
        random_state: int | None = None,
    ) -> None:
        """Check and store the parameters of the splitter.

        Parameters
        ----------
        n_splits : int, optional
            Number of folds, at least 2.
        shuffle : bool, optional
            Whether to shuffle the samples before dividing them into folds.
        random_state : int or None, optional
            Non-negative seed of the shuffling.

        Raises
        ------
        InvalidParameterError
            If n_splits is not an integer of at least 2, shuffle is not a bool,
            or random_state is not None and is not a non-negative integer.
        """
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _check_split_inputs(self, X: FeatureMatrix, y: npt.NDArray[Any] | None, /) -> None:
        """Check the number of samples of X and y against n_splits.

        Parameters
        ----------
        X : FeatureMatrix
            Feature matrix of shape (n_samples, n_features).
        y : ndarray or None
            Targets of shape (n_samples,), or None when there are none.

        Raises
        ------
        ShapeMismatchError
            If y is given and X and y have a different number of samples.
        InvalidParameterError
            If n_splits is greater than the number of samples.
        """
        if y is not None:
            validate_sample_count(X, y)
        if self.n_splits > X.shape[0]:
            raise InvalidParameterError(
                f"n_splits={self.n_splits} is greater than the number of samples, {X.shape[0]}."
            )

    @abstractmethod
    def split(
        self, X: FeatureMatrix, y: npt.NDArray[Any]
    ) -> Iterator[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
        """Yield the training and validation indices of each fold.

        Parameters
        ----------
        X : FeatureMatrix
            Feature matrix of shape (n_samples, n_features).
        y : ndarray
            Targets of shape (n_samples,).

        Yields
        ------
        train_idx : ndarray
            Indices of the training samples of the fold.
        val_idx : ndarray
            Indices of the validation samples of the fold.
        """


class KFold(_BaseKFold):
    """Split samples into consecutive train and validation folds.

    .. versionadded:: 0.8.0

    The samples are divided into ``n_splits`` groups, the folds. ``split`` yields
    one pair of index arrays per fold: the fold is the validation set and the
    other folds together are the training set. Every sample is in a validation
    set exactly once and in a training set ``n_splits - 1`` times, and the
    validation sets do not overlap.

    ``KFold`` only gives the indices. Fitting a model on them and scoring it is
    what ``cross_val_score`` does.

    Parameters
    ----------
    n_splits : int, optional
        Number of folds, at least 2. It must not be greater than the number of
        samples, which ``split`` checks.
    shuffle : bool, optional
        Whether to shuffle the samples before they are divided into folds. If
        False, the folds are consecutive blocks of the samples in their original
        order.
    random_state : int or None, optional
        Non-negative seed of the generator that shuffles the samples. It has an
        effect only when ``shuffle`` is True. If None, every call of ``split``
        shuffles differently.

    Attributes
    ----------
    n_splits : int
        The number of folds, as given.
    shuffle : bool
        Whether the samples are shuffled, as given.
    random_state : int or None
        The seed of the shuffling, as given.

    Raises
    ------
    InvalidParameterError
        If n_splits is not an integer of at least 2, shuffle is not a bool, or
        random_state is not None and is not a non-negative integer.

    Notes
    -----
    The folds are not stratified: a fold does not keep the proportions of the
    classes. For a classifier, ``StratifiedKFold`` does. When the labels are
    sorted by class and ``KFold`` is used, set ``shuffle=True``, because
    otherwise a training set can miss a whole class. The first
    ``n_samples % n_splits`` folds have one sample more than the others.
    """

    def split(
        self, X: FeatureMatrix, y: npt.NDArray[Any] | None = None
    ) -> Iterator[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
        """Yield the training and validation indices of each fold.

        Parameters
        ----------
        X : FeatureMatrix
            Feature matrix of shape (n_samples, n_features). Only its number of
            samples is used.
        y : ndarray or None, optional
            Targets of shape (n_samples,). Only its number of samples is
            checked.

        Yields
        ------
        train_idx : ndarray
            Indices of the training samples of the fold, in increasing order.
        val_idx : ndarray
            Indices of the validation samples of the fold, in increasing order.

        Raises
        ------
        InvalidParameterError
            If n_splits is greater than the number of samples.
        ShapeMismatchError
            If X and y have a different number of samples.

        Notes
        -----
        ``split`` is a generator, so the errors above are raised when the first
        fold is requested, not when ``split`` is called.
        """
        self._check_split_inputs(X, y)
        n_samples = X.shape[0]

        # The type is set, because the default integer is 32 bit on Windows with NumPy 1.x.
        indices = np.arange(n_samples, dtype=np.intp)
        if self.shuffle:
            # A new generator on every call, so a fixed random_state gives the same folds each time.
            np.random.default_rng(self.random_state).shuffle(indices)

        # The first n_samples % n_splits folds get one sample more than the others.
        for fold in np.array_split(indices, self.n_splits):
            val_idx = np.sort(fold)
            is_train = np.ones(n_samples, dtype=np.bool_)
            is_train[val_idx] = False
            yield np.flatnonzero(is_train), val_idx


class StratifiedKFold(_BaseKFold):
    """Split samples into folds that keep the proportions of the classes.

    .. versionadded:: 0.9.0

    As in ``KFold``, the samples are divided into ``n_splits`` groups, the
    folds, and ``split`` yields one pair of index arrays per fold: the fold is
    the validation set and the other folds together are the training set. The
    difference is that each class is divided among the folds on its own, so
    every fold has about the same share of each class as the whole data. The
    classes that ``KFold`` can leave out of a validation set, or even of a
    training set, are present in all of them.

    ``StratifiedKFold`` only gives the indices. Fitting a model on them and
    scoring it is what ``cross_val_score`` does.

    Parameters
    ----------
    n_splits : int, optional
        Number of folds, at least 2. It must not be greater than the number of
        samples in the smallest class, which ``split`` checks.
    shuffle : bool, optional
        Whether to shuffle the samples of each class before they are divided
        among the folds. If False, the samples of a class are divided in their
        original order, in consecutive blocks.
    random_state : int or None, optional
        Non-negative seed of the generator that shuffles the samples. It has an
        effect only when ``shuffle`` is True. If None, every call of ``split``
        shuffles differently.

    Attributes
    ----------
    n_splits : int
        The number of folds, as given.
    shuffle : bool
        Whether the samples are shuffled, as given.
    random_state : int or None
        The seed of the shuffling, as given.

    Raises
    ------
    InvalidParameterError
        If n_splits is not an integer of at least 2, shuffle is not a bool, or
        random_state is not None and is not a non-negative integer.

    Notes
    -----
    The folds differ in size by at most one sample, and so do the numbers of
    samples of one class in different folds. To get both, the labels are sorted
    by class and dealt to the folds in turn: the fold ``i`` takes the positions
    ``i``, ``i + n_splits``, ``i + 2 * n_splits`` and so on, which is a
    systematic selection of the sorted list. The number of labels of each class
    that the fold takes is the share of that class in the fold. Which samples of
    the class go to the fold is then decided by their original order, or by the
    shuffling. Which folds get the extra sample of a class changes from class to
    class, so the extra samples do not collect in the first folds.

    The samples of the smallest class must be at least ``n_splits``, otherwise
    a fold would have none of them.
    """

    def split(
        self, X: FeatureMatrix, y: ClassificationTarget
    ) -> Iterator[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
        """Yield the training and validation indices of each fold.

        Parameters
        ----------
        X : FeatureMatrix
            Feature matrix of shape (n_samples, n_features). Only its number of
            samples is used.
        y : ClassificationTarget
            Class labels of shape (n_samples,), integers. The folds keep the
            proportions of these classes.

        Yields
        ------
        train_idx : ndarray
            Indices of the training samples of the fold, in increasing order.
        val_idx : ndarray
            Indices of the validation samples of the fold, in increasing order.

        Raises
        ------
        InvalidParameterError
            If n_splits is greater than the number of samples, or greater than
            the number of samples in the smallest class.
        ShapeMismatchError
            If X and y have a different number of samples.
        ValueError
            If y is not a 1D array.
        TypeError
            If y does not have an integer dtype.

        Notes
        -----
        ``split`` is a generator, so the errors above are raised when the first
        fold is requested, not when ``split`` is called.
        """
        validate_target(y, "classifier")
        self._check_split_inputs(X, y)

        _, labels = np.unique(y, return_inverse=True)
        class_sizes = np.bincount(labels)
        n_classes = class_sizes.size
        if class_sizes.min() < self.n_splits:
            raise InvalidParameterError(
                f"n_splits={self.n_splits} is greater than the number of samples "
                f"in the smallest class, {class_sizes.min()}."
            )

        # Walking the labels sorted by class and dealing them to the folds in turn gives each
        # fold its share of every class, and the folds differ in size by at most one sample.
        sorted_labels = np.repeat(np.arange(n_classes), class_sizes)
        share = np.array(
            [
                np.bincount(sorted_labels[i :: self.n_splits], minlength=n_classes)
                for i in range(self.n_splits)
            ]
        )

        rng = np.random.default_rng(self.random_state)
        fold_of = np.empty(y.shape[0], dtype=np.intp)
        for label in range(n_classes):
            members = np.flatnonzero(labels == label)
            if self.shuffle:
                rng.shuffle(members)
            pieces = np.split(members, np.cumsum(share[:, label])[:-1])
            for fold, piece in enumerate(pieces):
                fold_of[piece] = fold

        for fold in range(self.n_splits):
            yield np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)
