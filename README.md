<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/branding/logo.svg">
    <img alt="pyml" src="assets/branding/logo.svg" width="300">
  </picture>
</p>

| Project | Badges |
|:--------|:-------|
| **Package** | [![Release](https://img.shields.io/github/v/release/sherzod-juraev/pyml)](https://github.com/sherzod-juraev/pyml/releases) [![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/) [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE) |
| **CI** | [![Pyml](https://github.com/sherzod-juraev/pyml/actions/workflows/pyml.yml/badge.svg)](https://github.com/sherzod-juraev/pyml/actions/workflows/pyml.yml) [![Tests](https://github.com/sherzod-juraev/pyml/actions/workflows/tests.yml/badge.svg)](https://github.com/sherzod-juraev/pyml/actions/workflows/tests.yml) [![Docs](https://github.com/sherzod-juraev/pyml/actions/workflows/docs.yml/badge.svg)](https://github.com/sherzod-juraev/pyml/actions/workflows/docs.yml) |
| **Docs** | [![Documentation](https://readthedocs.org/projects/pyml-edu/badge/?version=latest)](https://pyml-edu.readthedocs.io) |
| **Quality** | [![Ruff](https://img.shields.io/badge/Ruff-enabled-brightgreen)](https://docs.astral.sh/ruff/) [![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy.readthedocs.io/) [![Interrogate](https://img.shields.io/badge/Interrogate-100%25-brightgreen)](https://interrogate.readthedocs.io/) [![Coverage: 99%+](https://img.shields.io/badge/coverage-99%25%2B-brightgreen)](https://pytest-cov.readthedocs.io/) [![Nox](https://img.shields.io/badge/nox-sessions-blue)](https://nox.thea.codes/) |

A from-scratch machine learning library built on NumPy and SciPy, with
a shared estimator architecture, manual gradient derivations, and full
mathematical documentation. No TensorFlow, no PyTorch — just the math.

- **Documentation**: <https://pyml-edu.readthedocs.io>
- **Source code**: <https://github.com/sherzod-juraev/pyml>
- **Datasets**: [pyml-datasets](https://pyml-datasets.readthedocs.io/en/latest/), a companion
  package with the classic datasets used in the examples

Curious why this project exists, not just what it does? See
[About](https://pyml-edu.readthedocs.io/en/latest/about.html).

## Quick example

Every model follows the same `fit` / `predict` / `score` convention. This example uses
[pyml-datasets](https://github.com/sherzod-juraev/pyml-datasets) for the data.

```python
from pyml.model_selection import train_test_split
from pyml.neighbors import KNNClassifier
from pyml_datasets import load_iris

X, y = load_iris()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = KNNClassifier(n_neighbors=5)
model.fit(X_train, y_train)
print(model.score(X_test, y_test))  # accuracy on the test set
```

## Installation

pyml is a personal project and is not published on PyPI. It requires Python 3.12 or newer
and is installed directly from GitHub, with pip or with [uv](https://docs.astral.sh/uv/).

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

## What's inside

| Category              |                                Models and tools                                 |
|:----------------------|:-------------------------------------------------------------------------------:|
| Linear regression     |                  Linear Regression, Ridge, Lasso, Elastic Net                   |
| Linear classification | Logistic Regression, Ridge Classifier, Lasso Classifier, Elastic Net Classifier |
| Naive Bayes           |                            GaussianNB, MultinomialNB                            |
| Nearest neighbors     |       KNN Classifier, KNN Regressor, Radius Classifier, Radius Regressor        |
| Decision tree         |                Decision Tree Classifier, Decision Tree Regressor                |
| Ensemble              |                Random Forest Classifier, Random Forest Regressor                |
| Clustering            |                                 KMeans, DBSCAN                                  |
| Preprocessing         |                  Standard Scaler, MinMax Scaler, Robust Scaler                  |
| Pipeline              |                                    Pipeline                                     |
| Model selection       |       Train/test split, K-fold, Stratified K-fold, Cross-validation score       |
| Utilities             |                                      Clone                                      |

## Documentation

- [Getting Started](https://pyml-edu.readthedocs.io/en/latest/getting-started.html)
- [Examples](https://pyml-edu.readthedocs.io/en/latest/examples/index.html)
- [API Reference](https://pyml-edu.readthedocs.io/en/latest/api-reference/index.html)
- [Changelog](https://pyml-edu.readthedocs.io/en/latest/changelog/index.html)
- [About](https://pyml-edu.readthedocs.io/en/latest/about.html)

## Development

The development setup, the Nox sessions and the project conventions are described in
[CONTRIBUTING.md](CONTRIBUTING.md). Where to read what:

- [CONTRIBUTING.md](CONTRIBUTING.md): development setup, dependency groups, Nox sessions,
  conventions, adding a model, releasing.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md): how everyone is expected to behave in the issues and
  the pull requests.
- [SECURITY.md](SECURITY.md): how to report a vulnerability privately.
- [docs/README.md](docs/README.md): how the documentation is built, and what breaks quietly.
- [docs/AUTHORING.md](docs/AUTHORING.md): how to add a page, an API entry or an example.
- [benchmarks/README.md](benchmarks/README.md): profiling a script and comparing the speed of two
  versions with `asv`.

## Elsewhere

pyml is indexed, with the author's permission, as a reference corpus in the
[XERJ Corpus Hub](https://hub.xerj.org/corpus/sherzod-juraev--pyml), where AI coding agents can
search it. The hub keeps a copy pinned at one commit (`8b5e738f05`, 2026-10-25), so it may be
older than the latest release.

## License

MIT License. See [LICENSE](LICENSE) for details.
