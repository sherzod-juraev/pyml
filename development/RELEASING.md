# Releasing

A release is a pull request that carries the version bump, so there is no separate release
branch. A change that does not bump the version (see
[Commits and versions](../CONTRIBUTING.md#commits-and-versions)) is merged the same way, without steps 2 to 5 and
7.

1. Run `uv run nox` on the branch of the change, and make sure the CI is green.
2. Bump `__version__` in `pyml/__init__.py`.
3. Take the newest datasets for the examples: `uv lock --upgrade-package pyml-datasets` (its
   source is the `main` branch and `uv.lock` pins the commit) and build the docs with
   `uv run nox -s docs`, which deletes the generated folders in `docs/source/examples/` first,
   so the examples show the current data. Commit `uv.lock`.
4. Check the version markers: every `versionadded`, `versionchanged` and `deprecated` marker
   that was added for this release must carry the new version (see
   [Docstrings](CONVENTIONS.md#docstrings)).
5. Add `docs/source/changelog/X.Y.Z.rst` (copy the previous page) and put it at the top of the
   toctree in `docs/source/changelog/index.rst`.
6. Open a pull request from the branch into `main`, check that the CI is green, merge it and
   delete the branch.
7. Update the local `main`, create the signed tag `vX.Y.Z` on it and a GitHub release titled
   `vX.Y.Z — <short name>`, both as described in [Release notes](#release-notes).
8. Check that the Read the Docs build is green.

## Changelog

Each release has its own page, `docs/source/changelog/X.Y.Z.rst`, listed in the toctree of
`docs/source/changelog/index.rst` (newest first). The format follows
[Keep a Changelog](https://keepachangelog.com/).

- **Title:** `X.Y.Z` (`=` underline), also while the release is not merged yet. No dates,
  because the page shows no years.

- **Sections** (`-` underline), always in this order, and only the ones that have entries:

  | Section         | What goes in                              | Commit types             |
  |:----------------|:------------------------------------------|:-------------------------|
  | `Added`         | new models, parameters, public functions  | `feat`                   |
  | `Changed`       | behavior changes of existing public API   | `feat`, `refactor`       |
  | `Deprecated`    | features that will be removed             | -                        |
  | `Removed`       | removed features                          | -                        |
  | `Fixed`         | bug fixes                                 | `fix`                    |
  | `Performance`   | speed and memory improvements             | `perf`                   |
  | `Documentation` | user-visible documentation changes        | `docs`                   |
  | `Development`   | tests, tooling, dependencies, CI          | `test`, `build`, `chore` |

- **Entries:** one bullet per change, written for the user, not as a commit message. Start with
  the affected class or module in double backticks, say what was wrong or new, and say what
  happens now. Keep it to one or two sentences.

- **Breaking changes** are marked with `**Breaking:**` at the start of the bullet, under `Changed`
  or `Removed`.

- Pages of past releases are not edited after the release, except for typos.

## Release notes

The GitHub release of `vX.Y.Z` is written by hand from the changelog page `X.Y.Z.rst`.

- **Title:** `vX.Y.Z — <short name>`. A release with a new model family is named after the
  family (`v0.5.0 — Random Forests`), any other release after its main topic
  (`v0.4.6 — Decision tree class probabilities`).
- **Tag:** annotated and signed, with the `v` in front: `git tag -s vX.Y.Z -m "pyml vX.Y.Z"`.
- **Text:** one sentence that says what the release is about, then the sections of the
  changelog page in the same order, as `##` headings, only the ones that have entries.
  `Development` is left out. Each bullet is the one of the changelog page, with the
  reStructuredText double backticks turned into single ones and the `(#N)` references left
  out. `**Breaking:**` marks stay. The last line links to the full page of the changelog.

```markdown
<One sentence about the release.>

## Fixed

- `Class` does this now. It used to do that.

**Full changelog:** https://pyml-edu.readthedocs.io/en/latest/changelog/X.Y.Z.html
```
