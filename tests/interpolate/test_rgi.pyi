from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.interpolate import RegularGridInterpolator, interpn
from scipy.sparse.linalg import gcrotmk

# regression test for https://github.com/scipy/scipy-stubs/issues/497
RegularGridInterpolator(np.array([], dtype=np.float64), np.array([], dtype=np.float64))

###
# interpn

_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_c128_1d: onp.Array1D[np.float64 | np.complex128]
_py_c_2d: list[list[complex]]
_solver_args: dict[str, float]
_rgi_c: RegularGridInterpolator[np.complex128]

assert_type(interpn((_f64_1d,), _f64_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(interpn((_f64_1d, _f64_1d), _py_c_2d, _f64_1d), onp.ArrayND[np.complex128])
assert_type(interpn((_f64_1d,), _f64_1d, _f64_1d, "cubic_legacy"), onp.ArrayND[np.float64])
assert_type(interpn((_f64_1d, _f64_1d), _py_c_2d, _f64_1d, "splinef2d"), onp.ArrayND[Any])
assert_type(interpn((_f64_1d,), _f32_1d, _f64_1d, "nearest"), onp.ArrayND[np.float32])
assert_type(interpn((xp.arange(5.0),), xp.arange(5.0), xp.arange(3.0)), Array)

###
# RegularGridInterpolator

assert_type(
    RegularGridInterpolator((_f64_1d,), _f64_1d, "cubic", solver=gcrotmk, solver_args=_solver_args),
    RegularGridInterpolator[np.float64],
)
assert_type(
    RegularGridInterpolator((_f64_1d, _f64_1d), _py_c_2d, "cubic", solver=gcrotmk, solver_args=_solver_args),
    RegularGridInterpolator[np.complex128],
)
assert_type(
    RegularGridInterpolator((_f64_1d,), _f64_c128_1d, "cubic", solver=gcrotmk, solver_args=_solver_args),
    RegularGridInterpolator[Any],
)
assert_type(RegularGridInterpolator((_f64_1d,), _f64_1d, "cubic_legacy"), RegularGridInterpolator[np.float64])
assert_type(RegularGridInterpolator((_f64_1d,), _f32_1d, "nearest"), RegularGridInterpolator[np.float32])
assert_type(RegularGridInterpolator((_f64_1d,), _f32_1d, "nearest")(_f64_1d), onp.ArrayND[np.float32])
assert_type(RegularGridInterpolator((_f64_1d,), _f32_1d, "nearest")(_f64_1d, "linear"), onp.ArrayND[Any])
assert_type(RegularGridInterpolator((_f64_1d,), _f64_1d)(_f64_1d, "cubic"), onp.ArrayND[np.float64])
assert_type(_rgi_c.fill_value, float | Any | None)
