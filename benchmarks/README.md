# Benchmarks and profiling

Tools for measuring where the run time of `pyml` is spent and how a change affects it, so that
decisions about performance rest on measurements. They are intended for the maintainers: nothing
here is part of the package, and nothing here runs in the CI.

| Question | Tool |
|:--|:--|
| Which parts of a script take the most time? | `run.py profile` (below) |
| How does the speed differ between two versions? | `asv` ([Compare versions with asv](#compare-versions-with-asv)) |

The dependency groups and the Nox sessions are described in
[SETUP.md](../development/SETUP.md).

## Setup

```bash
uv sync --group dev-profile
```

This group installs `pyinstrument`. The plain `dev` group includes it too.

## Profile a script

```bash
python benchmarks/run.py profile examples/tree/decision-tree-classifier.py
```

The path can be any Python file: an example, a script of your own. Run the command by the
path of `run.py`, from any folder.

> [!WARNING]
> Do not use `python -m benchmarks`. The `-m` and `-c` options put the current folder first on
> `sys.path`, so from the repository root they could import the source tree instead of the
> installed `pyml`.

| Option | Meaning |
|:--|:--|
| `--html` | Also write the interactive `pyinstrument` report to `benchmarks/results/<name>-pyinstrument.html`. |
| `--top N` | Rows in each `cProfile` table (default 20). |
| `--interval SECONDS` | Time between two `pyinstrument` samples (default 0.001). |

The script runs twice, once per profiler. They never run together, because each one slows
the other down and distorts its measurements. Unless `MPLBACKEND` is already set, the
`matplotlib` backend is `Agg`, so examples do not open windows.

## Reading the output

1. **`pyinstrument` tree.** The share of the wall-clock time in each call, from the script
   down to the function. It shows where the time is spent. Start here.
2. **`cProfile` by cumulative time.** The same question from exact call counting, with the
   number of calls (`ncalls`) next to each function.
3. **`cProfile` by number of calls.** It shows how often each function is called. A function with a
   huge `ncalls` and a tiny time per call is overhead of the loop around it, not of the function
   itself.

Limits to keep in mind:

- `pyinstrument` samples, so a call shorter than the interval can be missed. A hot loop of tiny
  calls still shows up, because the samples add up.
- `cProfile` adds a cost to every call. Compare its shares and its counts, not its seconds with
  the seconds of `pyinstrument`.
- The first run pays for the imports (scipy, matplotlib), the second does not.
- Read the numbers of one machine against the numbers of the same machine. Do not copy numbers
  into issues as if they were facts about the library.

## Past findings

Profiling v0.5.1 led to the two findings below, which started this folder. Both have been
optimized since, so the current code no longer shows them.

- **Loop overhead in the logistic models.** `_compute_loss`, `_compute_gradient` and
  `_predict_proba` had the same `ncalls`, hundreds of thousands: one call per iteration of the
  training loop, on small arrays. The time was the overhead of many tiny NumPy calls.
- **Validation inside the loss of the regression models.** `_compute_loss` was about half of
  `_fit`, because it called the public `mean_squared_error`, which validated the input again on
  every iteration.

## Compare versions with asv

`asv` (airspeed velocity) builds `pyml` of any revision in its own virtual environment, runs the
suite of `benchmarks/asv/` against it and prints two revisions side by side. It is configured by
`.config/asv.conf.json`. `asv` looks for `asv.conf.json` in the current folder, so every command
below passes the file with `--config .config/asv.conf.json`, and `asv` runs in `.config/` while it
works, which is why the paths in the file start with `..`. Profile first to find *where* the time
goes, then use `asv` to show *how much* a change affected it.

### Setup

```bash
uv sync --group dev-bench
asv machine --yes --config .config/asv.conf.json
```

`asv machine --yes` runs once per computer. It stores the name and the hardware of this machine
in `~/.asv-machine.json` and accepts the defaults without asking. `asv` needs `uv` on the `PATH`,
because the configuration uses `uv` to create the environments.

### Compare two releases

```bash
asv run "v0.5.1^!" --config .config/asv.conf.json
asv run "v0.5.2^!" --config .config/asv.conf.json
asv compare v0.5.1 v0.5.2 --config .config/asv.conf.json
```

- `<revision>^!` means "this commit only". Without it, `asv run v0.5.2` would measure every
  commit back to the start of the history. A tag, a branch name or a hash all work.
- The first `asv run` of a revision creates its environment, which takes a minute. A result is
  stored in `.asv/results/`, in the repository root (not in `benchmarks/`), so a revision is
  measured once and `asv compare` is instant.
- To compare your branch with `main`, commit first: `asv` builds a committed revision, not
  the files of the working tree. The suite itself is read from the working tree.

| Option of `asv compare` | Meaning |
|:--|:--|
| `--only-changed` | Hide the rows that did not change. |
| `--factor 1.2` | Call a row "changed" from 20% (default 1.1, that is 10%). |
| `--split` | Three tables: improved, same, worse. |
| `--sort ratio` | Sort by the size of the change. |

### Reading the table

- **Ratio** is `After / Before`. Below 1 is faster, above 1 is slower.
- **`±`** is the spread of the repeated measurements. A ratio smaller than the spread is noise.
- A `~` before a ratio means that `asv` found the difference not significant. Treat the two
  revisions as equal in that row.
- The first column marks a significant change: `-` improved, `+` got worse.
- The numbers belong to this machine. Do not run two revisions on a loaded computer, and never
  compare a number from one machine with a number from another.

### Compare your changes with the old code in one session

`asv run` of a committed revision builds a new environment. For a quick answer while the code is
still being written, run the suite in the current environment instead:

```bash
# New code (the working tree).
asv run --python=same --bench LogisticFamilyFit --config .config/asv.conf.json
# Old code; benchmarks/ stays.
git stash push -- pyml/linear_model
asv run --python=same --bench LogisticFamilyFit --config .config/asv.conf.json
git stash pop
# New code again.
asv run --python=same --bench LogisticFamilyFit --config .config/asv.conf.json
```

- `--python=same` uses the Python that is running `asv` and the `pyml` installed in it. `uv sync`
  installs `pyml` in editable mode, so the working tree is what is measured. The results are
  printed, not saved.
- `--bench` takes a regular expression of the benchmark names.
- Stash only the folder of the change. A plain `git stash` would also take the benchmarks away.
- The "new, old, new" order shows the drift of the machine: if the two runs of the same code
  differ by more than the change, the change is lost in the noise. A step of 2-4% cannot be
  resolved on its own; measure the sum of several steps.

### Look at the history in a graph

```bash
asv publish --config .config/asv.conf.json
asv preview --config .config/asv.conf.json
```

`asv publish` collects the stored results into `.asv/html/`, and `asv preview` serves it at
`http://127.0.0.1:8080` (`--port` changes the port). `asv publish` plots only the commits that
are in the `branches` of `.config/asv.conf.json` (`main`) or have a tag. For a commit on another
branch, add the branch to `branches` for the time of the work, and do not commit that change.

### Check that the results stay identical

A speed-up that changes the result is a change of the model, not an optimization. Before the
change, save what the old code produces, and compare after it:

1. Fix the data sets and the seeds, and save the results of the old code (`git stash push --
   pyml/<family>` gives the old code; `np.savez` keeps the arrays): the fitted attributes
   (`coef_`, `intercept_`, `n_iter_`) and the predictions, for several data sets and settings
   (with and without the intercept, `tol=0.0` and `tol > 0`).
2. Save also the intermediate values the change touches (the loss, the gradient). The loss only
   steers the stop of the loop, so the coefficients and `n_iter_` can stay equal while the loss
   changes in the last digit.
3. After the change, compare byte for byte (`tobytes()`, or `np.array_equal` with
   `equal_nan=True`). The expected number of differences is 0.
4. Break the behaviour on purpose (for example, replace `sum` by `mean`) and see that the check
   fails. A check that was never seen to fail proves nothing.

The check depends on the change, so it is not kept in the repository.

### Add a benchmark

A benchmark is added only when existing code is made faster than in an earlier version, for
example by optimizing a model or moving it to Cython. A new model does not get one with its
first version, which is why the suite covers only some families.

A benchmark is a class in a file `benchmarks/asv/bench_<family>.py`. The files follow the
folders of `pyml/` (`linear_model`, `tree`, ...).

- **One class per model and behaviour:** `<Model>Fit` with `time_fit`, `<Model>Predict` with
  `time_predict` (and `time_predict_proba`). When one change touches several models, a family
  class takes the model as a parameter (`RegressorFamilyFit`, `LogisticFamilyFit`).
  `DecisionTreeRegressorBench` times both `fit` and `predict`.
- `params` and `param_names` are always given. A parameter that is a size takes it from
  `benchmarks/asv/_data.py` (`N_SMALL`, `N_LARGE`).
- **The data comes from `_data.py`**, from a fixed seed, so that two revisions are timed on the
  same data. Add a builder there instead of creating data in the class.
- `setup(self, ...)` prepares the data. It is run before each measurement and is not timed.
  Data is never created inside a `time_*` method.
- A method whose name starts with `time_` is timed.
- **Fix the amount of work** (`tol=0.0` with a fixed `max_iter` for the gradient descent
  models), so that two revisions do the same work and the ratio shows the cost of one step. Then
  check that `n_iter_` equals `max_iter`: a model that stops early (a loss that repeats exactly)
  measures a fraction of the work.
- **Write the benchmark before the optimization** and measure the baseline on the old code.
- Use only the public API of `pyml` that exists in the revisions you want to compare. `asv`
  reports a benchmark that raises as failed for that revision.
- `asv check --config .config/asv.conf.json` imports the suite and reports the errors without
  running it.

> [!IMPORTANT]
> Do not rename a benchmark or change its parameters. Results are stored under the name and the
> parameters, so a change drops the old results out of the comparison. Add a new benchmark next
> to the old one instead.

## Conventions

- `benchmarks/results/` holds the reports of `run.py profile`. It is ignored by git.
- `.asv/` in the repository root holds the environments, results and HTML report of `asv` (see
  `.config/asv.conf.json`). It is ignored by git.
- No measured numbers are committed.
- A file in this folder must not have the name of a standard library module (`profile.py`,
  `random.py`, ...). Running `run.py` puts this folder first on `sys.path`, so such a file
  would hide the real module.
- The folder is checked by `ruff` and `mypy` (strict), like the rest of the repository.
