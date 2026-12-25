# type-tests for `yeojohnson*` from `stats/_morestats.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes

from scipy.stats import yeojohnson, yeojohnson_llf, yeojohnson_normmax, yeojohnson_normplot

###

_i64_0d: np.int64
_f32_0d: np.float32
_f64_0d: np.float64

_py_float_1d: list[float]
_i8_1d: onp.Array1D[np.int8]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_floating_1d: onp.Array1D[npc.floating]
_f80_1d: onp.Array1D[np.float128]

_py_float_2d: list[list[float]]
_i8_2d: onp.Array2D[np.int8]
_f16_2d: onp.Array2D[np.float16]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_f80_2d: onp.Array2D[np.float128]

_i8_nd: onp.ArrayND[np.int8]
_f16_nd: onp.ArrayND[np.float16]
_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_f80_nd: onp.ArrayND[np.float128]

_ax: Axes

###

# yeojohnson_llf

assert_type(yeojohnson_llf(0.5, _py_float_1d), np.float64)
assert_type(yeojohnson_llf(0.5, _i8_1d), np.float64)
assert_type(yeojohnson_llf(0.5, _f16_1d), np.float16)
assert_type(yeojohnson_llf(0.5, _f32_1d), np.float32)
assert_type(yeojohnson_llf(0.5, _f64_1d), np.float64)
assert_type(yeojohnson_llf(0.5, _floating_1d), npc.floating)
assert_type(yeojohnson_llf(0.5, _f80_1d), np.float128)

assert_type(yeojohnson_llf(0.5, _py_float_1d, axis=None), np.float64)
assert_type(yeojohnson_llf(0.5, _i8_1d, axis=None), np.float64)
assert_type(yeojohnson_llf(0.5, _f16_1d, axis=None), np.float16)
assert_type(yeojohnson_llf(0.5, _f32_1d, axis=None), np.float32)
assert_type(yeojohnson_llf(0.5, _f64_1d, axis=None), np.float64)

assert_type(yeojohnson_llf(0.5, _py_float_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(yeojohnson_llf(0.5, _i8_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(yeojohnson_llf(0.5, _f16_1d, keepdims=True), onp.ArrayND[np.float16])
assert_type(yeojohnson_llf(0.5, _f32_1d, keepdims=True), onp.ArrayND[np.float32])
assert_type(yeojohnson_llf(0.5, _f64_1d, keepdims=True), onp.ArrayND[np.float64])

assert_type(yeojohnson_llf(0.5, _py_float_2d), onp.Array1D[np.float64])
assert_type(yeojohnson_llf(0.5, _i8_2d), onp.Array1D[np.float64])
assert_type(yeojohnson_llf(0.5, _f16_2d), onp.Array1D[np.float16])
assert_type(yeojohnson_llf(0.5, _f32_2d), onp.Array1D[np.float32])
assert_type(yeojohnson_llf(0.5, _f64_2d), onp.Array1D[np.float64])

assert_type(yeojohnson_llf(0.5, _py_float_2d, axis=None), np.float64)
assert_type(yeojohnson_llf(0.5, _i8_2d, axis=None), np.float64)
assert_type(yeojohnson_llf(0.5, _f16_2d, axis=None), np.float16)
assert_type(yeojohnson_llf(0.5, _f32_2d, axis=None), np.float32)
assert_type(yeojohnson_llf(0.5, _f64_2d, axis=None), np.float64)

assert_type(yeojohnson_llf(0.5, _py_float_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(yeojohnson_llf(0.5, _i8_2d, axis=(0, 1), keepdims=True), onp.ArrayND[np.float64])
assert_type(yeojohnson_llf(0.5, _f16_2d, keepdims=True), onp.ArrayND[np.float16])
assert_type(yeojohnson_llf(0.5, _f32_2d, keepdims=True), onp.ArrayND[np.float32])
assert_type(yeojohnson_llf(0.5, _f64_2d, axis=(0, 1), keepdims=True), onp.ArrayND[np.float64])
assert_type(yeojohnson_llf(0.5, _f64_2d, axis=(0, 1)), onp.ArrayND[np.float64 | Any] | Any)

assert_type(yeojohnson_llf(0.5, _i8_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(yeojohnson_llf(0.5, _f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]

assert_type(yeojohnson_llf(_i64_0d, _f64_1d), np.float64)
assert_type(yeojohnson_llf(_f64_0d, _f64_1d), np.float64)
assert_type(yeojohnson_llf(_f64_0d, _f32_1d), np.float64 | Any)

# yeojohnson

assert_type(yeojohnson(_i8_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(yeojohnson(_f16_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(yeojohnson(_f32_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(yeojohnson(_f64_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_type(yeojohnson(_i8_2d, 0.1), onp.Array2D[np.float64])
assert_type(yeojohnson(_f16_1d, 0.1), onp.Array1D[np.float16])
assert_type(yeojohnson(_f32_2d, 0.1), onp.Array2D[np.float32])
assert_type(yeojohnson(_f64_1d, 0.1), onp.Array1D[np.float64])
assert_type(yeojohnson(_f32_0d, 0.1), onp.Array0D[np.float32])
assert_type(yeojohnson(_f32_1d, _f64_0d), onp.Array1D[np.float64])
assert_type(yeojohnson(2.0, 0.1), onp.Array0D[np.float64])
assert_type(yeojohnson(_py_float_2d, 0.1), onp.ArrayND[np.float64, tuple[int] | tuple[Any, ...]])

assert_type(yeojohnson(_f80_1d), tuple[onp.Array1D[np.longdouble], np.longdouble])
assert_type(yeojohnson(_f80_1d, 0.1), onp.Array1D[np.float128])

# yeojohnson_normmax

assert_type(yeojohnson_normmax(_py_float_1d), np.float64)
assert_type(yeojohnson_normmax(_i8_1d), np.float64)
assert_type(yeojohnson_normmax(_f16_1d), np.float64)
assert_type(yeojohnson_normmax(_f32_1d), np.float64)
assert_type(yeojohnson_normmax(_f64_1d), np.float64)
assert_type(yeojohnson_normmax(_f80_1d), np.longdouble)

assert_type(yeojohnson_normmax(_py_float_2d), onp.Array1D[np.float64])
assert_type(yeojohnson_normmax(_i8_2d), onp.Array1D[np.float64])
assert_type(yeojohnson_normmax(_f16_2d), onp.Array1D[np.float64])
assert_type(yeojohnson_normmax(_f32_2d), onp.Array1D[np.float64])
assert_type(yeojohnson_normmax(_f64_2d), onp.Array1D[np.float64])
assert_type(yeojohnson_normmax(_f80_2d), onp.Array1D[np.longdouble])

# https://github.com/facebook/pyrefly/issues/4910
assert_type(yeojohnson_normmax(_i8_nd), onp.Array1D[np.float64] | np.float64)  # pyrefly:ignore[assert-type]
assert_type(yeojohnson_normmax(_f16_nd), onp.Array1D[np.float64] | np.float64)  # pyrefly:ignore[assert-type]
assert_type(yeojohnson_normmax(_f32_nd), onp.Array1D[np.float64] | np.float64)  # pyrefly:ignore[assert-type]
assert_type(yeojohnson_normmax(_f64_nd), onp.Array1D[np.float64] | np.float64)  # pyrefly:ignore[assert-type]
assert_type(yeojohnson_normmax(_f80_nd), onp.Array1D[np.longdouble] | np.longdouble)  # pyrefly:ignore[assert-type]

# yeojohnson_plot

assert_type(yeojohnson_normplot(_i8_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(yeojohnson_normplot(_f16_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(yeojohnson_normplot(_f32_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(yeojohnson_normplot(_f64_1d, 0.0, 1.0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(yeojohnson_normplot(_f64_1d, 0.0, 1.0, plot=_ax), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
