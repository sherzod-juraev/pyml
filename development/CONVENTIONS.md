# Conventions

## Code

- Public imports have two levels only: `from pyml.linear_model import Ridge`, never
  `from pyml import Ridge`. Every package uses a lazy-loading `__init__.py` together with an
  `__init__.pyi` stub (`as` re-export style).
- `Regressor`, `Classifier`, `Transformer` and `Clusterer` each inherit `BaseEstimator`
  independently and declare their own abstract methods. Code shared by several models goes
  into a private base or a mixin (`_LinearRegressionBase`, `_DecisionTreeBase`), and a base is
  shared only when the algorithm really is shared.
- A private base or mixin that defines `__init__` calls `super().__init__()` first. It comes
  before `Classifier`/`Regressor` in the MRO, so without the call `BaseEstimator.__init__`
  never runs and `is_fitted_` is missing.
- Errors come from the hierarchy in `pyml/core/exceptions/`, starting at `PymlError`.
- The constructor only stores the hyper-parameters. They are validated in `fit`, see
  [Validating hyper-parameters](#validating-hyper-parameters).
- Everything is checked by mypy in strict mode, ruff (line length 100) and interrogate
  (100% docstring coverage, private members included).
- Files use LF line endings on every operating system. `.gitattributes` enforces this in Git,
  and `.editorconfig` makes editors save new files that way (PyCharm reads it out of the box,
  VS Code needs the EditorConfig extension).

> [!IMPORTANT]
> A failed `fit` must leave the estimator as it was. `_fit` reads and writes no attribute that
> ends in an underscore while it runs: it computes with local values and passes them to helper
> methods as arguments, then stores every fitted attribute together as its last step. The base
> classes record `n_features_in_` and `is_fitted_` only after `_fit` returns. Pure functions that
> both `_fit` and `_predict` need live in a module such as `pyml/linear_model/_functions.py`.
> `Pipeline` is the exception: it fits its steps in place, so when a step fails it marks itself
> as not fitted.

## Validating hyper-parameters

A model does not contain checking code. It declares what each hyper-parameter may hold in a
class-level table, `_param_constraints`, which maps the name of an `__init__` parameter to a
constraint from `pyml/core/validation/constraints.py`:

```python
class _DecisionTreeBase(ABC):
    _param_constraints: ClassVar[dict[str, Constraint[Any]]] = {
        "max_depth": Integer(minimum=0),
        "min_impurity_decrease": NonNegative(),
        "random_state": OrNone(Integer(minimum=0)),
    }
```

- **How it runs.** The `fit` of every family base class (`Regressor`, `Classifier`,
  `Transformer`, `Clusterer`) is decorated with `@validate_hyperparams`
  (`pyml/core/validation/decorators.py`). On each call it checks the attribute of `self` that
  has the name of each table entry, in table order, and raises `InvalidParameterError` at the
  first violation. This happens before the data is checked and before any state is stored. The
  table is read at call time, so one decorator on a base class serves every subclass.
- **Where the table goes.** In the class whose `__init__` takes the parameters. When a class is
  created, `BaseEstimator.__init_subclass__` merges the tables of all its bases over the MRO,
  plain `ABC` bases and mixins included, and lets the entries of the subclass override those of
  its bases. A subclass therefore declares only what it adds or changes. Do not copy an entry
  that a base already declares.
- **Constraints.** `Integer(minimum=...)` rejects floats such as `3.0` and `bool`.
  `NonNegative(finite=...)`, `Positive(finite=...)` and `InRange(low=..., high=...)` check a
  number, and `Choice(options)` a string from a fixed set. `Bool()` accepts Python and NumPy
  booleans. `OrNone(inner)` also allows `None`, and `AnyOf(*options)` accepts a value when any
  one of its options does, as in `AnyOf(OrNone(Integer(minimum=1)), Choice(...))` for a
  parameter that is an integer, `None` or a name. Every numeric constraint rejects NaN, because
  its comparison is written so that NaN fails it. A new kind of rule is a new `Constraint`
  subclass, with its tests in `tests/core/validation/test_constraints.py`.
- **Options shared by models.** A fixed set of strings that several models accept lives in
  `pyml/core/options.py` as a `Literal` alias for the annotation and a `Choice` built from it
  with `get_args`, for example `DistanceMetric` and `DISTANCE_METRIC`. Prefix the name with the
  family when only one family uses the option. Build the `Choice` from the `Literal` of the
  names alone: `get_args` of a union such as `Literal["sqrt"] | int | None` returns the members
  of the union, not the names.
- **Imports.** The constraints in a table are values that exist when the class is created, not
  annotations, so import them normally even in a module with
  `from __future__ import annotations`. Only the names used in annotations alone (`ClassVar`,
  `Any`, `Constraint`) may go under `if TYPE_CHECKING:`.
- **What goes in the table.** Only checks that do not need the data. A check that needs the data,
  such as `n_clusters` against `n_samples`, stays in `_fit`. Every parameter of `__init__` needs
  a constraint: the contract test fails when the table of an estimator does not match its
  constructor.
- **Functions.** A function or method that is not the `fit` of an estimator, such as the
  `__init__` of a splitter, uses `@validate_params(name=constraint, ...)` from the same module.
  It checks the named arguments on every call, whether they are passed by position, by keyword
  or left at their default.

## Validating data

The input arrays and the state of the estimator are not checked in the body of a method either.
The methods of the family base classes that take `X` are decorated with `@validate_data`
(`pyml/core/validation/decorators.py`), which checks before the method runs:

```python
@validate_hyperparams
@validate_data(fit=True, y="classifier")
def fit(self, X, y, /): ...

@validate_data()
def predict(self, X, /): ...
```

- **Order.** The checks run in this order and the first problem is raised: the estimator is
  fitted, X is a feature matrix, y is a target, X has the feature count of the fit, X and y have
  the same number of samples. `@validate_hyperparams` goes outside `@validate_data`, so the
  hyper-parameters are checked before the data, as before.
- **Arguments.** `fit=True` is for a method that fits: the estimator does not need to be fitted,
  and the feature count is not compared. `y="classifier"` checks integer labels and
  `y="regressor"` finite floating-point values, and leaves `y` out for a method with no `y`.
  `n_features=False` skips the feature count, for `inverse_transform`. The arrays are found by
  the names `X` and `y` of the parameters of the method.
- **Functions.** The checks themselves are functions: `validate_feature_matrix`,
  `validate_target` and `validate_sample_count` in `pyml/core/validation/data_validator.py`,
  `validate_is_fitted` and `validate_n_features` in
  `pyml/core/validation/estimator_validator.py`. Code that is not a method of a family base
  class calls them directly: the K-fold splitters, `Pipeline` and the `inverse_transform` of
  the scalers.
- **Not decorated.** `score`, `fit_predict` and `fit_transform` call the decorated methods, so
  they do not check again. The decorator does not check how it is used; a missing `y=` is caught
  by the contract test, which fits every estimator with an invalid `y`.

## Docstrings

- NumPy style. A docstring that contains `.. math::` is a raw string (`r"""`).
- The module docstring is short prose, without math.
- The class docstring is the single source of truth for the parameters, so `__init__` is not
  documented separately. It holds the math derivation, `Parameters`, `Attributes` and a
  `.. note::`.
- Do not write the default value of a parameter in its description. Sphinx adds "default: X" from
  the signature, so a sentence such as "Defaults to 5." would show the value twice and could
  disagree with the signature later. Say what the value means when that is not obvious, for
  example what `None` does.
- Concrete public models also get a `.. plot::` demo. Abstract bases do not.
- Version markers: a class, function or method that is added, changed or deprecated from now on
  gets `.. versionadded:: X.Y.Z`, `.. versionchanged:: X.Y.Z` or `.. deprecated:: X.Y.Z` in its
  docstring, directly after the one-line summary and before `Parameters`. `X.Y.Z` is the version
  being developed. Before a release, list the markers with
  `git grep -n -E "version(added|changed)|deprecated::" -- pyml` and check them. Models released
  before this rule have no marker, see the [changelog](../docs/source/changelog/index.rst).

## Tests

- `tests/` mirrors `pyml/`. `conftest.py` provides the `rng` fixture (seed 42) and two dataset
  builders that use it: `linear_data(n_samples, coef, intercept)` and
  `two_blobs(n_per_class, center, scale, n_features)`. Use them instead of repeating the data
  generation, and keep `rng` for tests that need noise or special data.
- Tests are grouped in classes by behavior (`TestFit`, `TestPredict`, `TestScore`). There is
  only a module docstring, no docstrings on the tests.
- A test file covers the behavior of its own layer and does not repeat what lower layers
  already guarantee. Abstract bases have no test file of their own, they are covered through
  small dummy subclasses in `tests/core/base/`.
- There is no `test_init.py` per package. `tests/test_lazy_imports.py` finds the lazy-loading
  packages from `pyml.__all__` and checks name resolution, `dir()` and the `.pyi` stub, so a
  new package only needs to be listed in `pyml.__all__`.
- `tests/registry.py` is the list of every public estimator: its class, family, default
  constructor arguments, a list of invalid parameter sets, and whether it can predict on new
  data. `tests/test_estimator_contract.py` runs the same checks over this list: `fit` returns
  `self`, `NotFittedError` before fit, feature-count mismatch, inputs are not modified, the
  `get_params`/`set_params` round trip, copy and pickle, and the hyper-parameter validation
  (an invalid value is rejected on `fit`, before the data is checked, and a failed refit keeps
  the previous fit). A test fails when a public estimator is missing from the registry.
- The `tests` and `tests-min` sessions measure the coverage of `pyml` with `pytest-cov`,
  branches included, and fail below `fail_under` in `[tool.coverage.report]` of
  `pyproject.toml`. The output lists the lines that no test reaches. The coverage is measured
  only when no arguments follow `--`, because a single test cannot reach the threshold of the
  whole package. To measure it by hand, run `uv run pytest --cov`. The coverage badge in
  `README.md` shows this threshold, not a measured value, so change it together with
  `fail_under`.

Where the tests for validation go:

| What                                                      | Where                                               |
|:----------------------------------------------------------|:----------------------------------------------------|
| An invalid value is rejected, before the data, state kept | the model's `invalid` list in `tests/registry.py`   |
| The message names the parameter, boundary values accepted | `TestValidateParams` in the model's test file       |
| A check that needs the data (`n_clusters > n_samples`)    | `TestFit` in the model's test file                  |
| A new constraint class                                    | `tests/core/validation/test_constraints.py`         |
| A new shared option in `options.py`                       | `tests/core/test_options.py`                        |
| The `validate_params` decorators                          | `tests/core/validation/test_decorators.py`          |
| The `validate_data` decorator                             | `tests/core/validation/test_decorators.py`          |
| The checks of arrays (X, y, sample count)                 | `tests/core/validation/test_data_validator.py`      |
| The checks of the state (fitted, feature count)           | `tests/core/validation/test_estimator_validator.py` |
| The table of a family base class                          | `tests/core/base/test_<family>.py`                  |

Do not repeat in `TestValidateParams` what the registry already proves.

## Third-party code

Code that is copied or adapted from another project is recorded and credited:

- Add a section for the project to `THIRD_PARTY_NOTICES.md`, with the sub-headings "What is
  adapted", "Why" and "What was changed". Say whether the code was taken as it is or changed, and
  what was changed.
- Add the license text to `third-party-licenses/` before the code is merged, as `<project>.txt` in
  lowercase. The file holds the copyright notice and the license text exactly as the project
  publishes them, taken from its repository, and nothing else.
- Put a comment above the code that names the origin and points to `THIRD_PARTY_NOTICES.md`, as
  `linkcode_resolve` in `docs/source/conf.py` does.
- Code that only calls a library, and an algorithm or a formula that is written independently,
  need no entry.
