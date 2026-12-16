# Contributing

> [!NOTE]
> pyml is a personal project, and contributions are not actively sought at this time.

The project is open source under the [BSD 3-Clause License](LICENSE), so it may be forked,
modified and developed independently.

Everyone who takes part in the issues and pull requests of this repository is expected to
follow the [Code of Conduct](CODE_OF_CONDUCT.md). A security problem is reported privately, as
described in the [Security Policy](SECURITY.md), not in a public issue.

This file covers the first steps and the rules for commits and versions. The detailed guides are
listed in [development/README.md](development/README.md).

## Quick start

The project is managed with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sherzod-juraev/pyml.git
cd pyml
uv sync --group nox
uv run nox
```

`uv sync` creates `.venv` and installs pyml together with the exact versions from `uv.lock`.
`nox` runs every default session (see [Nox sessions](development/SETUP.md#nox-sessions)) in isolated virtual
environments, the same way as the CI.

## Commits and versions

- Commits follow [Conventional Commits](https://www.conventionalcommits.org/): `feat`, `fix`,
  `perf`, `docs`, `test`, `build`, `refactor` and `chore`, with a body that explains what
  changed and why.
- Every change is made on its own short-lived branch cut from `main`, named after the work
  (`feat/pca`, `fix/kmeans-identical-points`, `docs/branch-workflow`), and goes into `main`
  through a pull request. `main` receives a merge only when all checks pass, and the branch is
  deleted after the merge. There is no long-lived development branch.
- `__version__` in `pyml/__init__.py` is the single source of truth, `pyproject.toml` and the
  docs read it. A new model family or a breaking change is a MINOR bump while the version is
  0.x. A bug fix that changes behavior, a performance change that users notice (for example a
  lower time complexity), and a new parameter or method on an existing model whose default
  keeps the old behavior are PATCH bumps. Other housekeeping commits, such as tooling, small
  optimizations and documentation changes, do not change it.
- Versions before 0.4.2 predate these rules, see the
  [changelog](docs/source/changelog/index.rst).

The kind of change decides the bump and the section of the changelog page:

| Change                                             | Version | Section                        |
|:---------------------------------------------------|:--------|:-------------------------------|
| A new model or family                              | MINOR   | `Added`                        |
| A new parameter or method on an existing model     | PATCH   | `Added`                        |
| A bug fix that changes behavior                    | PATCH   | `Fixed`                        |
| A performance change that users notice             | PATCH   | `Performance`                  |
| A breaking change                                  | MINOR   | `Changed`, `**Breaking:**`     |
| Tests, tooling, documentation, small optimizations | none    | `Development`, `Documentation` |

A change that does not bump the version has no release of its own. Its entry goes to the page
of the next release.

The format of a changelog page is described in
[RELEASING.md](development/RELEASING.md#changelog).
