# Third-party notices

pyml is licensed as stated in [LICENSE](LICENSE). Some code in this repository is adapted from
other projects. Each of them has a section below that says what was taken, why it was taken and
what was changed in it, or that it was taken as it is. The license text of each project is kept
in the folder `third-party-licenses/`. A library that pyml only uses as a dependency is not
listed, because none of its code is included.

## NumPy

[NumPy](https://github.com/numpy/numpy) is licensed under the BSD 3-Clause License. The license
text, in the wording that NumPy publishes, is in
[third-party-licenses/numpy.txt](third-party-licenses/numpy.txt).

### What is adapted

The function `linkcode_resolve` in `docs/source/conf.py`. Sphinx calls it for every documented
object, and it returns the GitHub URL of the lines where the object is defined. It is adapted
from the function of the same name in NumPy's `doc/source/conf.py`.

### Why

Every page of the API reference has a `[source]` link to the code. NumPy's documentation builds
the same kind of link with `sphinx.ext.linkcode`, so its function was the reference for the
approach, and pyml's function was written by studying it and changing it to fit this project.

### What was changed

Kept from NumPy, in the same order of steps:

- The check that the object belongs to the Python domain.
- The lookup of the module in `sys.modules` and the walk along the dotted name with `getattr`.
- `inspect.unwrap`, so that a decorated function does not resolve to the source of its decorator.
- `inspect.getsourcefile` and `inspect.getsourcelines` for the file and the lines, the path
  relative to the package folder, and the `#L<first>-L<last>` anchor in the URL.
- The rule that an object re-exported from another library gets no link, because its source is
  not in this repository. NumPy tests the module name against `numpy`, pyml against `pyml`.

Some lines, such as the domain check and the call of `inspect.unwrap`, are the same as in NumPy.

Removed or changed:

- The handling of C extension types (`_get_c_source_file`) and the workaround for `_module_source`
  are removed, because pyml has neither.
- The URL points to the pyml repository and the folder `pyml/`. NumPy chooses between a release
  tag and the git revision by looking at the version string. pyml always pins the commit of the
  build (`_source_ref`: the commit that Read the Docs gives, else `git rev-parse HEAD`, else
  `main`), so the line numbers stay valid.
- A failed lookup returns no link. NumPy catches every exception with `except Exception`
  and, when only the line numbers are missing, still returns a link to the file. pyml reads
  attributes with a default and catches only `TypeError` and `OSError`.
