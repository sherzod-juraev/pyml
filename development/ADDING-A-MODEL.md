# Adding a model

1. Decide the math and the architecture first: which base class, and whether a shared
   private base is justified.
2. Implement it in `pyml/<family>/` with a lazy-loading `__init__.py` and `__init__.pyi`.
3. If the model has hyper-parameters, declare `_param_constraints` as described in
   [Validating hyper-parameters](CONVENTIONS.md#validating-hyper-parameters). Reuse a constraint from
   `pyml/core/validation/constraints.py` or an option from `pyml/core/options.py` when one fits.
4. Write the docstrings following the [docstring conventions](CONVENTIONS.md#docstrings).
5. Write the tests in `tests/<family>/`: add the model to `tests/registry.py` with its defaults
   and its invalid parameter sets, and add a `TestValidateParams` class only for what the
   registry does not prove (messages, boundary values). A new package must be listed in
   `pyml.__all__`, which is how `tests/test_lazy_imports.py` finds it.
6. Add the documentation: an API page in `docs/source/api-reference/<family>/` and an example
   script in `examples/<family>/<model>.py`, both as described in
   [AUTHORING.md](AUTHORING.md), and a row in the README table. A new family also
   needs a card and a toctree entry in `docs/source/api-reference/index.rst` and in
   `docs/source/examples/index.rst`.
7. Run `uv run nox` until every session passes.
