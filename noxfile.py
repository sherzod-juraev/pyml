"""Nox sessions: the quality checks that run locally and in the CI.

Run ``nox -l`` to list the sessions and ``nox`` to run the default ones.
"""

import shutil
import tomllib
import zipfile
from pathlib import Path

import nox

PYTHON_VERSIONS = ["3.12", "3.13", "3.14"]
DEFAULT_PYTHON = "3.13"

_SOURCE_PATHS = ["pyml", "tests", "examples", "benchmarks", "noxfile.py"]
_DOCS_SOURCE = "docs/source"
_DOCS_HTML = "docs/build/html"
_DOCS_LINKCHECK = "docs/build/linkcheck"

_WHEEL_REQUIRED = ["pyml/py.typed", "pyml/__init__.py", "pyml/__init__.pyi"]
_WHEEL_FORBIDDEN_PREFIXES = ("tests/", "docs/", "examples/", "benchmarks/")

# Runs inside the session, from a folder outside the repository, against the installed wheel.
_SMOKE_TEST = """
from pathlib import Path

import pyml
from pyml.linear_model import Ridge

location = Path(pyml.__file__).resolve()
assert "site-packages" in location.parts, f"pyml was not imported from site-packages: {location}"
assert isinstance(pyml.__version__, str)
assert Ridge(alpha=1.0).get_params()["alpha"] == 1.0
print("pyml", pyml.__version__, "imported from", location.parent)
"""

nox.options.sessions = ["lint", "types", "docstrings", "tests", "tests-min", "docs", "package"]
nox.options.default_venv_backend = "uv"
nox.options.error_on_external_run = True


def sync(session: nox.Session, *flags: str) -> None:
    """Install the locked environment into the session's own venv."""
    session.run_install(
        "uv",
        "sync",
        "--locked",
        "--no-default-groups",
        *flags,
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
        external=True,
    )


def _pytest(session: nox.Session) -> None:
    """Run pytest and check the coverage of the package.

    The coverage is measured, with the settings of ``[tool.coverage]`` in ``pyproject.toml``,
    only when no arguments follow ``--``. A single test or a selection of tests cannot reach the
    threshold of the whole package, so with arguments the session runs plain pytest.

    Parameters
    ----------
    session : nox.Session
        Session that runs pytest. Its arguments after ``--`` are passed to pytest.
    """
    coverage = [] if session.posargs else ["--cov"]
    session.run("pytest", *coverage, *session.posargs)


def _clean_docs(session: nox.Session) -> None:
    """Delete what an earlier build of the documentation left on the disk.

    There are two kinds of leftovers, and neither is in git (see .gitignore). One is the folders
    that sphinx-gallery writes into the documentation during a build: one for every family of
    examples, and one for the back references. The style tools cannot be told to skip a folder
    (sphinx-lint reads no configuration file, and rstcheck has no setting for paths), and
    sphinx-gallery writes the folders with the line endings of the operating system, so the tools
    must not find them. The other is the build folder, which holds the saved environment of Sphinx
    and would hide the warnings of the pages that did not change.
    Both are deleted, so the checks and the build always start from nothing, with the same code on
    every system. The ``index.rst`` of the examples is in git and stays, and so does the folder
    of the ``linkcheck`` session. ``make clean`` of ``docs/Makefile`` and ``docs/make.bat`` follows
    the same rule for the generated folders.

    Parameters
    ----------
    session : nox.Session
        Session that reports the error when a folder cannot be deleted.
    """
    examples = Path(_DOCS_SOURCE, "examples")
    generated = [path for path in examples.iterdir() if path.is_dir()] if examples.is_dir() else []
    for folder in (*generated, Path(_DOCS_HTML)):
        if not folder.is_dir():
            continue
        try:
            shutil.rmtree(folder)
        except OSError as error:
            session.error(f"could not delete {folder}: {error}. Close the programs that use it.")


def _minimum_requirements() -> list[str]:
    """Return the runtime dependencies of pyml with every lower bound pinned exactly.

    The dependencies are read from ``pyproject.toml``, so the lowest supported versions are
    written in one place only. Only simple ``name>=version`` requirements are supported.
    """
    with Path("pyproject.toml").open("rb") as file:
        dependencies: list[str] = tomllib.load(file)["project"]["dependencies"]
    return [requirement.replace(">=", "==") for requirement in dependencies]


def _check_wheel_contents(session: nox.Session, wheel: Path) -> None:
    """Fail the session if the wheel lacks files users need or ships files they do not.

    Parameters
    ----------
    session : nox.Session
        Session that reports the error.
    wheel : Path
        Wheel file to inspect.
    """
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()

    problems = [f"missing {name}" for name in _WHEEL_REQUIRED if name not in names]
    if sum(name.endswith(".pyi") for name in names) < 2:
        problems.append("the stub files of the subpackages are missing")
    if not any(name.endswith(".dist-info/licenses/LICENSE") for name in names):
        problems.append("missing the LICENSE file in the metadata")
    problems += [
        f"unexpected {name}" for name in names if name.startswith(_WHEEL_FORBIDDEN_PREFIXES)
    ]

    if problems:
        session.error(f"{wheel.name}: " + "; ".join(problems))


@nox.session(python=DEFAULT_PYTHON)
def lint(session: nox.Session) -> None:
    """Check the code style and the formatting with ruff and the Markdown files with rumdl."""
    sync(session, "--only-group", "dev-lint")
    session.run("ruff", "check", *_SOURCE_PATHS)
    session.run("ruff", "format", "--check", *_SOURCE_PATHS)
    session.run("rumdl", "check", "--no-cache", ".")


@nox.session(python=DEFAULT_PYTHON)
def types(session: nox.Session) -> None:
    """Check the types with mypy in strict mode."""
    sync(
        session,
        "--group",
        "dev-types",
        "--group",
        "dev-test",
        "--group",
        "dev-profile",
        "--group",
        "examples",
    )
    session.run("mypy", "pyml")
    session.run("mypy", "tests")
    session.run("mypy", "examples")
    session.run("mypy", "benchmarks")


@nox.session(python=DEFAULT_PYTHON)
def docstrings(session: nox.Session) -> None:
    """Check that the docstring coverage of the package is 100%."""
    sync(session, "--only-group", "dev-docstring")
    session.run("interrogate", "pyml")


@nox.session(python=PYTHON_VERSIONS)
def tests(session: nox.Session) -> None:
    """Run the test suite on every supported Python version and check the coverage.

    Arguments after ``--`` are passed to pytest, for example ``nox -s tests -- -k tree``. The
    coverage is not measured then, see ``_pytest``.
    """
    sync(session, "--group", "dev-test")
    _pytest(session)


@nox.session(name="tests-min", python=PYTHON_VERSIONS[0])
def tests_min(session: nox.Session) -> None:
    """Run the test suite with the oldest NumPy and SciPy that pyml claims to support."""
    sync(session, "--group", "dev-test")
    session.install(*_minimum_requirements())
    session.run(
        "python",
        "-c",
        "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)",
    )
    _pytest(session)


@nox.session(python=DEFAULT_PYTHON)
def docs(session: nox.Session) -> None:
    """Check the style of the documentation and build it with warnings as errors.

    The old build is deleted first (see ``_clean_docs``), so every example runs again.
    """
    sync(session, "--group", "docs")
    _clean_docs(session)
    # The checker `line-too-long` is off by default. 100 is the maximum line length of Ruff.
    session.run(
        "sphinx-lint", "--enable", "line-too-long", "--max-line-length", "100", _DOCS_SOURCE
    )
    session.run("rstcheck", "--recursive", _DOCS_SOURCE)
    session.run("sphinx-build", "-b", "html", "-W", "--keep-going", _DOCS_SOURCE, _DOCS_HTML)


@nox.session(python=DEFAULT_PYTHON)
def linkcheck(session: nox.Session) -> None:
    """Check that every link in the documentation is valid (needs the network, so it is slow)."""
    sync(session, "--group", "docs-build")
    session.run("sphinx-build", "-b", "linkcheck", "-E", _DOCS_SOURCE, _DOCS_LINKCHECK)


@nox.session(name="linkcheck-md", python=DEFAULT_PYTHON)
def linkcheck_md(session: nox.Session) -> None:
    """Check that every link in the Markdown files is valid (needs the network, so it is slow).

    lychee reads its settings from ``.config/lychee.toml``, which the session passes with
    ``--config``. Set the ``GITHUB_TOKEN`` environment variable so that the links to GitHub are
    not rate limited.
    """
    sync(session, "--only-group", "docs-links")
    session.run("lychee", "--config", ".config/lychee.toml", "--no-progress", ".")


@nox.session(python=DEFAULT_PYTHON)
def package(session: nox.Session) -> None:
    """Build the wheel, check its contents and import an installed copy of it."""
    session.install("build")
    dist = Path(session.create_tmp()) / "dist"
    # Leftovers of an earlier build would be packed into the new wheel as they are.
    for leftover in (dist, Path("build"), *Path().glob("*.egg-info")):
        shutil.rmtree(leftover, ignore_errors=True)
    session.run("python", "-m", "build", "--wheel", "--outdir", str(dist))

    wheels = list(dist.glob("*.whl"))
    if len(wheels) != 1:
        session.error(f"expected exactly one wheel, found {len(wheels)}.")
    _check_wheel_contents(session, wheels[0])

    session.install(str(wheels[0]))
    session.chdir(session.create_tmp())
    session.run("python", "-c", _SMOKE_TEST)
