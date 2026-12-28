<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/branding/logo.svg">
    <img alt="pyml" src="assets/branding/logo.svg" width="300">
  </picture>
</p>

| Project | Badges |
|:--------|:-------|
| **Package** | [![Release](https://img.shields.io/github/v/release/sherzod-juraev/pyml)](https://github.com/sherzod-juraev/pyml/releases) [![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/) [![License](https://img.shields.io/badge/license-BSD--3--Clause-green)](LICENSE) |
| **CI** | [![Pyml](https://github.com/sherzod-juraev/pyml/actions/workflows/pyml.yml/badge.svg)](https://github.com/sherzod-juraev/pyml/actions/workflows/pyml.yml) [![Tests](https://github.com/sherzod-juraev/pyml/actions/workflows/tests.yml/badge.svg)](https://github.com/sherzod-juraev/pyml/actions/workflows/tests.yml) [![Docs](https://github.com/sherzod-juraev/pyml/actions/workflows/docs.yml/badge.svg)](https://github.com/sherzod-juraev/pyml/actions/workflows/docs.yml) |
| **Docs** | [![Documentation](https://readthedocs.org/projects/pyml-edu/badge/?version=latest)](https://pyml-edu.readthedocs.io) |
| **Quality** | [![Ruff](https://img.shields.io/badge/Ruff-enabled-brightgreen)](https://docs.astral.sh/ruff/) [![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy.readthedocs.io/) [![Interrogate](https://img.shields.io/badge/Interrogate-100%25-brightgreen)](https://interrogate.readthedocs.io/) [![Coverage: 99%+](https://img.shields.io/badge/coverage-99%25%2B-brightgreen)](https://pytest-cov.readthedocs.io/) [![Nox](https://img.shields.io/badge/nox-sessions-blue)](https://nox.thea.codes/) |

> **A machine learning library written from scratch on NumPy and SciPy.**

Its estimators share one interface, and the API reference gives the formulas behind the models.
It does not depend on deep learning frameworks.

> [!NOTE]
> **Project status: paused.** pyml was built to learn machine learning by implementing it from
> scratch, and it has served that purpose. It is not archived: models may be added occasionally,
> but there is no schedule, and responses to issues and pull requests may be slow.

- **Documentation**: <https://pyml-edu.readthedocs.io>
- **Source code**: <https://github.com/sherzod-juraev/pyml>
- **Datasets**: [pyml-datasets](https://pyml-datasets.readthedocs.io/en/latest/), a companion
  package with the classic datasets used in the examples

## Quick example

Every model follows the same `fit` / `predict` / `score` convention, and a `Pipeline` chains
preprocessing and a model into one estimator. This example uses
[pyml-datasets](https://github.com/sherzod-juraev/pyml-datasets) for the data.

```python
from pyml.model_selection import train_test_split
from pyml.neighbors import KNNClassifier
from pyml.pipeline import Pipeline
from pyml.preprocessing import StandardScaler
from pyml_datasets import load_wine

X, y = load_wine()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline([("scaler", StandardScaler()), ("knn", KNNClassifier(n_neighbors=5))])
model.fit(X_train, y_train)  # the scaler learns from the training data only
print(model.score(X_test, y_test))  # accuracy on the test set
```

## Installation

> [!NOTE]
> pyml is a personal project and is not published on PyPI. It is installed directly from GitHub.

pyml requires Python 3.12 or newer and can be installed with pip or with
[uv](https://docs.astral.sh/uv/).

With pip:

```bash
pip install git+https://github.com/sherzod-juraev/pyml.git
```

With uv, which also records pyml in the `pyproject.toml` of your project:

```bash
uv add git+https://github.com/sherzod-juraev/pyml.git
```

To install a fixed release, replace `vX.Y.Z` with a tag from the
[Releases](https://github.com/sherzod-juraev/pyml/releases) page. Pinning a tag keeps your
results reproducible.

```bash
pip install git+https://github.com/sherzod-juraev/pyml.git@vX.Y.Z   # pip
uv add git+https://github.com/sherzod-juraev/pyml.git --tag vX.Y.Z  # uv
```

The quick example above also needs the datasets package:

```bash
pip install git+https://github.com/sherzod-juraev/pyml-datasets.git   # pip
uv add git+https://github.com/sherzod-juraev/pyml-datasets.git        # uv
```

## Features

| Category | Models and tools |
|:---------|:-----------------|
| Linear regression | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` |
| Linear classification | `LogisticRegression`, `RidgeClassifier`, `LassoClassifier`, `ElasticNetClassifier` |
| Naive Bayes | `GaussianNB`, `MultinomialNB` |
| Nearest neighbors | `KNNClassifier`, `KNNRegressor`, `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` |
| Decision trees | `DecisionTreeClassifier`, `DecisionTreeRegressor` |
| Ensemble | `RandomForestClassifier`, `RandomForestRegressor` |
| Clustering | `KMeans`, `DBSCAN` |
| Preprocessing | `StandardScaler`, `MinMaxScaler`, `RobustScaler` |
| Pipeline | `Pipeline` |
| Model selection | `train_test_split`, `KFold`, `StratifiedKFold`, `cross_val_score` |
| Utilities | `clone` |

## Documentation

| Page | Contents |
|:-----|:---------|
| [Getting Started](https://pyml-edu.readthedocs.io/en/latest/getting-started.html) | Installation and first steps |
| [Examples](https://pyml-edu.readthedocs.io/en/latest/examples/index.html) | Worked examples on real datasets |
| [API Reference](https://pyml-edu.readthedocs.io/en/latest/api-reference/index.html) | Classes, parameters and formulas |
| [Changelog](https://pyml-edu.readthedocs.io/en/latest/changelog/index.html) | Changes in each release |
| [About](https://pyml-edu.readthedocs.io/en/latest/about.html) | Motivation and goals of the project |

## Development

The project is managed with [uv](https://docs.astral.sh/uv/). From a clone of the repository:

```bash
uv sync --group nox
uv run nox          # lint, types, tests, ...
```

| Document | Contents |
|:---------|:---------|
| [CONTRIBUTING.md](CONTRIBUTING.md) | First steps, commits and versions |
| [development/](development/README.md) | Setup, conventions, adding a model, documentation, releasing |
| [benchmarks/README.md](benchmarks/README.md) | Profiling and speed comparison |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Standards of conduct |
| [SECURITY.md](SECURITY.md) | Private vulnerability reporting |

## External indexing

pyml is indexed, with the author's permission, as a reference corpus in the
[XERJ Corpus Hub](https://hub.xerj.org/corpus/sherzod-juraev--pyml), where AI coding agents can
search it. The hub keeps a copy pinned at one commit (`8b5e738f05`, 2026-10-25), so it may be
older than the latest release.

## License

BSD 3-Clause License. See [LICENSE](LICENSE) for details. Code adapted from other projects is
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
