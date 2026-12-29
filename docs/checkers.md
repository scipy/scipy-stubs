# Type checkers

`scipy-stubs` is tested with the latest stable versions of these type checkers:

| type checker                                               | stubs checked | type tests | notes                          |
| ---------------------------------------------------------- | ------------- | ---------- | ------------------------------ |
| [mypy](https://github.com/python/mypy)                     | yes           | yes        | also runs `stubtest`           |
| [Pyright](https://github.com/microsoft/pyright)            | yes           | yes        | also used by Pylance (VS Code) |
| [basedpyright](https://github.com/detachhead/basedpyright) | yes           | yes        |                                |
| [Pyrefly](https://github.com/facebook/pyrefly)             | yes           | yes        |                                |
| [ty](https://github.com/astral-sh/ty)                      | yes           | no         |                                |
| [basedpython](https://github.com/kotlinisland/basedpython) | yes           | no         | beta                           |
| [Zuban](https://github.com/zubanls/zuban)                  | yes           | no         | beta; not tested on NumPy 2.6  |

*Stubs checked* means that the type checker reports no errors in the stubs themselves.
*Type tests* means that we also check the types it infers for calls to every public SciPy function and class.
Without type tests, results can be less precise, or valid calls can be rejected.

## Known limitations

### mypy: `bool` flags

Some functions return something else depending on a boolean flag.
Mypy [doesn't try both values](https://github.com/python/mypy/issues/14764) of a `bool` variable, and rejects the call:

```python
import numpy as np
import numpy.typing as npt
from scipy import linalg


def f(a: npt.Array2D[np.float64], compute_uv: bool) -> None:
    linalg.svd(a, compute_uv=compute_uv)  # mypy error: No overload variant matches
```

Use `if compute_uv:` with a separate `compute_uv=True` and `compute_uv=False` call.
The other type checkers return the union of both types.

### mypy: slow with NumPy 2.6

Mypy can be several times slower on array code with NumPy 2.6 than with 2.5.
Nested NumPy calls such as `np.abs(np.maximum(a[i], 0))` are the main cause.
See [python/mypy#22770](https://github.com/python/mypy/issues/22770).

### ty: `complex` input

ty [doesn't match `complex` input](https://github.com/astral-sh/ty/issues/5404) with some overloads.
The result is then less precise, or `Unknown`.

## Reporting problems

If a type checker rejects a valid SciPy call, or infers a wrong type, please
[open an issue](https://github.com/scipy/scipy-stubs/issues).
Mention the type checker and its version, and the output of `reveal_type` for the arguments.
