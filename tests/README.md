# type-testing `scipy-stubs`

The `scipy-stubs` annotations are tested through the use of `.pyi` stubs.
These can be "run" (i.e. type-checked with mypy and pyright) with:

```shell
uv run mypy tests && uv run basedpyright tests
```

## A simple example

To illustrate, consider the following (Python 3.12+) function implementation:

```py
# example/__init__.py
def add_one(x, /):
    return x + 1
```

The stubs for the `example` package are as follows:

```pyi
# example-stubs/__init__.pyi
from typing import Literal, Protocol

class CanAdd[T, R](Protocol):
    def __add__(self, x: T, /) -> R: ...

def add_one[R](x: CanAdd[Literal[1], R]: , /) -> R: ...
```

A type-equivalent Python 3.10+ implementation of this `CanAdd` Protocol can be found in the
[`optype`][optype] package as [`optype.CanAdd`][optype-binops], a global dependency of `scipy-stubs`

### Positive tests

The type-test equivalent of `assert` in `pytest` unit-tests is [`typing.assert_type`][assert_type].
We can use it to validate whether certain input to `add_one` produces output we expect:

```pyi
# tests/test_example.pyi
from typing_extensions import assert_type
from example import add_one

assert_type(add_one(False), int)
assert_type(add_one(42), int)
assert_type(add_one(3.14), float)
assert_type(add_one(1 - 1j), complex)
```

### Negative tests

To validate that `add_one` rejects invalid input, we use `# type: ignore` to "assert"
a specific mypy error code, and likewise `# type: error` for pyright:

```pyi
# tests/test_example.pyi (continued)

add_one()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]
add_one(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
add_one("")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
add_one([])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
```

If the input is accepted, mypy will report that there's an unused ignore comment, because
[`warn_unused_ignores = true`][mypy-warn-ignore] has been set in the mypy configuration.
In the same way, pyright requires that the ignored error is actually reported because it
is configured with [`reportUnnecessaryTypeIgnoreComment = true`][bpr-rules] and
[`enableTypeIgnoreComments = false`][bpr-rules].

### Helper variables

Input values are declared at the top of the file. Their names start with an underscore, so that IDEs won't
suggest them for auto-import, and describe the type:

```pyi
_f64: np.float64
_f64_1d: onp.Array1D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
```

### At runtime

The `assert_type` calls only show that the type-checkers agree with the stubs. To also compare the
stubs with what SciPy actually returns, run

```shell
just runtime-typetest [PYTEST_ARG...]
```

For example, `-k stats/test_entropy` only evaluates that file, and `-n 4` uses 4 processes instead of 1.

This evaluates the assertions with [`optype.test`][optype] and [beartype][beartype], for input values
that are generated from the annotations of the test variables. Known mismatches are listed in
`scripts/runtime_typetest.ignore`, and are reported as `xfailed`. Patterns that aren't needed anymore are
reported as failures. Assertions that can't be evaluated are skipped (use `-rs` to see why). Array ranks,
the dtypes of masked arrays, and the type arguments of most SciPy classes aren't checked.

This also runs in CI, against the SciPy version in `uv.lock`.

[assert_type]: https://docs.python.org/3/library/typing.html#typing.assert_type
[beartype]: https://github.com/beartype/beartype
[bpr-rules]: https://docs.basedpyright.com/latest/configuration/config-files/#type-check-rule-overrides
[mypy-warn-ignore]: https://mypy.readthedocs.io/en/stable/config_file.html#confval-warn_unused_ignores
[optype]: https://github.com/jorenham/optype
[optype-binops]: https://github.com/jorenham/optype?tab=readme-ov-file#binary-operations
