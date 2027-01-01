# Array API

Many SciPy functions
[accept arrays from other libraries](https://docs.scipy.org/doc/scipy/dev/api-dev/array_api.html), such as PyTorch
tensors, and return the same kind of array.
`scipy-stubs` supports this for most of those functions.
Before SciPy 2.0, you also have to set the environment variable `SCIPY_ARRAY_API=1` before importing SciPy.

```python
import torch
from scipy import signal


def envelope(x: torch.Tensor) -> torch.Tensor:
    return signal.hilbert(x).abs()
```

## Supported libraries

| library                                                     | result for array input                                         |
| ----------------------------------------------------------- | -------------------------------------------------------------- |
| [NumPy](https://numpy.org/)                                 | NumPy array, with its dtype and often its number of dimensions |
| [PyTorch](https://pytorch.org/)                             | `torch.Tensor`                                                 |
| [JAX](https://docs.jax.dev/)                                | `jax.Array`                                                    |
| [array-api-strict](https://data-apis.org/array-api-strict/) | its `Array` type                                               |
| [CuPy](https://cupy.dev/)                                   | `Any`, because CuPy has no type annotations                    |
| [Dask](https://docs.dask.org/)                              | not supported yet: an error, or incorrectly a NumPy array      |

Other libraries usually work if their array type has annotated `__array_namespace__` and `__array__` methods, or a
`__dlpack_device__` method that returns a `tuple[Enum, int]`.
Dask will be supported once [dask/dask#13040](https://github.com/dask/dask/pull/13040) is released.
With [cupy-stubs](https://github.com/scverse/cupy-stubs) installed, results for CuPy arrays are incorrectly NumPy arrays.

SciPy doesn't support every library in every function.
The stubs don't know about this, so check the notes in the SciPy documentation of the function.

## Limitations

- Only the type of the array is known, not its dtype, number of dimensions, or device.
- Annotations of classes with an [array type parameter](generics.md), such as `Rotation` and `CubicSpline`, mean NumPy by
  default.
  For PyTorch, write `Rotation[Any, torch.Tensor]`, and for any library `Rotation[Any, Any]`.
- Most other classes, such as `LinearOperator` and `RegularGridInterpolator`, are only annotated for NumPy.
  The same goes for some functions, such as `optimize.rosen`.
- Mixing libraries, as in `linalg.solve(tensor, ndarray)`, raises an error at runtime, but isn't reported by type
  checkers.
