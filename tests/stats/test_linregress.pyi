# type-tests for `linregress` from `stats/_stats_py.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import linregress
from scipy.stats._stats_py import LinregressResult

###

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
_py_i_3d: list[list[list[int]]]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

_i8_1d: onp.Array1D[np.int8]
_i8_2d: onp.Array2D[np.int8]
_i8_3d: onp.Array3D[np.int8]
_i8_nd: onp.ArrayND[np.int8]

_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_3d: onp.Array3D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

###

assert_type(linregress(_py_i_1d, _py_i_1d).slope, np.float64)
assert_type(linregress(_py_f_1d, _py_f_1d).slope, np.float64)
assert_type(linregress(_i8_1d, _i8_1d).slope, np.float64)
assert_type(linregress(_f16_1d, _f16_1d).slope, np.float64 | Any)
assert_type(linregress(_f64_1d, _f64_1d).slope, np.float64)

assert_type(linregress(_py_i_2d, _py_i_2d).slope, onp.Array1D[np.float64])
assert_type(linregress(_py_f_2d, _py_f_2d).slope, onp.Array1D[np.float64])
assert_type(linregress(_i8_2d, _i8_2d).slope, onp.Array1D[np.float64])
assert_type(linregress(_f16_2d, _f16_2d).slope, onp.ArrayND[np.float64 | Any])
assert_type(linregress(_f64_2d, _f64_2d).slope, onp.Array1D[np.float64])

assert_type(linregress(_py_i_3d, _py_i_3d).slope, onp.Array2D[np.float64])
assert_type(linregress(_py_f_3d, _py_f_3d).slope, onp.Array2D[np.float64])
assert_type(linregress(_i8_3d, _i8_3d).slope, onp.Array2D[np.float64])
assert_type(linregress(_f16_3d, _f16_3d).slope, onp.ArrayND[np.float64 | Any])
assert_type(linregress(_f64_3d, _f64_3d).slope, onp.Array2D[np.float64])
assert_type(linregress(_f64_3d, _f64_3d, axis=(1, 2)).slope, np.float64 | Any)

# https://github.com/facebook/pyrefly/issues/4910
assert_type(linregress(_i8_nd, _i8_nd).slope, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(linregress(_f16_nd, _f16_nd).slope, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(linregress(_f64_nd, _f64_nd).slope, np.float64 | Any)  # pyrefly:ignore[assert-type]

assert_type(linregress(_f32_1d, _f32_1d).slope, np.float32)
assert_type(linregress(_f32_2d, _f32_2d).slope, onp.Array1D[np.float32])
assert_type(linregress(_f32_3d, _f32_3d).slope, onp.Array2D[np.float32])
assert_type(linregress(_f32_nd, _f32_nd, axis=(1, 2), keepdims=True).slope, onp.ArrayND[np.float32])
assert_type(linregress(_f32_nd, _f32_nd, axis=None).slope, np.float32)

assert_type(linregress(_f32_1d, _f64_1d).slope, np.float64 | Any)
assert_type(linregress(_f32_2d, _f64_2d).slope, onp.ArrayND[np.float64 | Any])
assert_type(linregress(_f32_2d, _f64_2d, axis=None).slope, np.float64 | Any)
assert_type(linregress(_f32_2d, _f64_2d, keepdims=True).slope, onp.ArrayND[np.float64 | Any])

_slope, _intercept, _rvalue, _pvalue, _stderr = linregress(_f64_1d, _f64_1d)
assert_type(linregress(xp.arange(8.0), xp.arange(8.0)), LinregressResult[Array])
assert_type(linregress(_py_i_1d, _py_i_1d, keepdims=True).slope, onp.ArrayND[np.float64])
assert_type(linregress(_py_i_1d, _py_i_1d, axis=None).slope, np.float64)
assert_type(_stderr, np.float64)
