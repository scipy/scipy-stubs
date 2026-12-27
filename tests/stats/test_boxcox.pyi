# type-tests for `boxcox*` from `stats/_morestats.pyi`

from collections.abc import Callable
from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from matplotlib.axes import Axes

from scipy.optimize import OptimizeResult
from scipy.stats import boxcox, boxcox_llf, boxcox_normmax, boxcox_normplot

###

_i64_0d: np.int64
_f64_0d: np.float64

_py_f_1d: list[float]
_i8_1d: onp.Array1D[np.int8]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_floating_1d: onp.Array1D[npc.floating]

_py_f_2d: list[list[float]]
_i8_2d: onp.Array2D[np.int8]
_f16_2d: onp.Array2D[np.float16]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]

_i8_nd: onp.ArrayND[np.int8]
_f32_nd: onp.ArrayND[np.float32]

_ax: Axes

class _CustomResult:
    x: float

_optimizer: Callable[[Callable[[float], float]], OptimizeResult]
_custom_optimizer: Callable[[Callable[[float], Any]], _CustomResult]

###

# boxcox_llf

assert_type(boxcox_llf(0.5, _py_f_1d), np.float64)
assert_type(boxcox_llf(0.5, _i8_1d), np.float64)
assert_type(boxcox_llf(0.5, _f16_1d), np.float16)
assert_type(boxcox_llf(0.5, _f32_1d), np.float32)
assert_type(boxcox_llf(0.5, _f64_1d), np.float64)
assert_type(boxcox_llf(0.5, _floating_1d), npc.floating)

assert_type(boxcox_llf(0.5, _py_f_1d, axis=None), np.float64)
assert_type(boxcox_llf(0.5, _i8_1d, axis=None), np.float64)
assert_type(boxcox_llf(0.5, _f16_1d, axis=None), np.float16)
assert_type(boxcox_llf(0.5, _f32_1d, axis=None), np.float32)
assert_type(boxcox_llf(0.5, _f64_1d, axis=None), np.float64)

assert_type(boxcox_llf(0.5, _py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(boxcox_llf(0.5, _i8_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(boxcox_llf(0.5, _f16_1d, keepdims=True), onp.ArrayND[np.float16])
assert_type(boxcox_llf(0.5, _f32_1d, keepdims=True), onp.ArrayND[np.float32])
assert_type(boxcox_llf(0.5, _f64_1d, keepdims=True), onp.ArrayND[np.float64])

assert_type(boxcox_llf(0.5, _py_f_2d), onp.Array1D[np.float64])
assert_type(boxcox_llf(0.5, _i8_2d), onp.Array1D[np.float64])
assert_type(boxcox_llf(0.5, _f16_2d), onp.Array1D[np.float16])
assert_type(boxcox_llf(0.5, _f32_2d), onp.Array1D[np.float32])
assert_type(boxcox_llf(0.5, _f64_2d), onp.Array1D[np.float64])

assert_type(boxcox_llf(0.5, _py_f_2d, axis=None), np.float64)
assert_type(boxcox_llf(0.5, _i8_2d, axis=None), np.float64)
assert_type(boxcox_llf(0.5, _f16_2d, axis=None), np.float16)
assert_type(boxcox_llf(0.5, _f32_2d, axis=None), np.float32)
assert_type(boxcox_llf(0.5, _f64_2d, axis=None), np.float64)

assert_type(boxcox_llf(0.5, _py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(boxcox_llf(0.5, _i8_2d, axis=(0, 1), keepdims=True), onp.ArrayND[np.float64])
assert_type(boxcox_llf(0.5, _f16_2d, keepdims=True), onp.ArrayND[np.float16])
assert_type(boxcox_llf(0.5, _f32_2d, keepdims=True), onp.ArrayND[np.float32])
assert_type(boxcox_llf(0.5, _f64_2d, axis=(0, 1), keepdims=True), onp.ArrayND[np.float64])
assert_type(boxcox_llf(0.5, _f64_2d, axis=(0, 1)), onp.ArrayND[np.float64 | Any] | Any)

assert_type(boxcox_llf(0.5, _i8_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(boxcox_llf(0.5, _f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]

assert_type(boxcox_llf(_i64_0d, _f64_1d), np.float64)
assert_type(boxcox_llf(_f64_0d, _f64_1d), np.float64)
assert_type(boxcox_llf(_f64_0d, _f32_1d), np.float64 | Any)
assert_type(boxcox_llf(1, xp.ones(3)), Array)
assert_type(boxcox_llf(_f64_0d, _f32_2d, axis=None), np.float64 | Any)
assert_type(boxcox_llf(_f64_0d, _f32_nd, keepdims=True), onp.ArrayND[np.float64 | Any])

# boxcox

assert_type(boxcox(_i8_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(boxcox(_f16_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(boxcox(_f32_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(boxcox(_f64_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(boxcox(_i8_1d, alpha=0.1), tuple[onp.Array1D[np.float64], np.float64, tuple[float, float]])
assert_type(boxcox(_f16_1d, alpha=0.1), tuple[onp.Array1D[np.float64], np.float64, tuple[float, float]])
assert_type(boxcox(_f32_1d, alpha=0.1), tuple[onp.Array1D[np.float64], np.float64, tuple[float, float]])
assert_type(boxcox(_f64_1d, alpha=0.1), tuple[onp.Array1D[np.float64], np.float64, tuple[float, float]])
assert_type(boxcox(_f64_2d, 0.5), onp.Array2D[np.float64])
assert_type(boxcox(_py_f_2d, 0.5), onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]])
assert_type(boxcox(_f32_2d, 0.5), onp.Array2D[np.float32 | Any])
assert_type(boxcox(_f32_2d, np.float64(0.5)), onp.Array2D[np.float64])
assert_type(boxcox(_f64_1d, None, 0.05), tuple[onp.Array1D[np.float64], np.float64, tuple[float, float]])

# boxcox_normmax

assert_type(boxcox_normmax(_i8_1d), np.float64)
assert_type(boxcox_normmax(_f16_1d), np.float64)
assert_type(boxcox_normmax(_f32_1d), np.float64)
assert_type(boxcox_normmax(_f64_1d), np.float64)
assert_type(boxcox_normmax(_i8_1d, method="all"), onp.Array1D[np.float64])
assert_type(boxcox_normmax(_f16_1d, method="all"), onp.Array1D[np.float64])
assert_type(boxcox_normmax(_f32_1d, method="all"), onp.Array1D[np.float64])
assert_type(boxcox_normmax(_f64_1d, method="all"), onp.Array1D[np.float64])
assert_type(boxcox_normmax(_f64_1d, optimizer=_custom_optimizer), np.float64)
assert_type(boxcox_normmax(_f64_1d, optimizer=_optimizer), np.float64)
assert_type(boxcox_normmax(_f64_1d, None, "all"), onp.Array1D[np.float64])

# boxcox_plot

assert_type(boxcox_normplot(_i8_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(boxcox_normplot(_f16_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(boxcox_normplot(_f32_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(boxcox_normplot(_f64_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(boxcox_normplot(_f64_1d, 0.0, 1.0, plot=_ax), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(boxcox_normplot(_f64_1d, 0.0, 1.0, N=_i64_0d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(boxcox_normplot(_f64_1d, _i64_0d, 2.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
