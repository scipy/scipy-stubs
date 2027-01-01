# type-tests for `moment` from `stats/_stats_py.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import moment

_i64: np.int64
_f32: np.float32
_f64: np.float64

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
_py_i_3d: list[list[list[int]]]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

_i16_1d: onp.Array1D[np.int16]
_i16_2d: onp.Array2D[np.int16]
_i16_3d: onp.Array3D[np.int16]
_i16_nd: onp.ArrayND[np.int16]

_f16_nd: onp.ArrayND[np.float16]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_f80_nd: onp.ArrayND[np.float128]

###

# 1d

assert_type(moment(_py_i_1d), np.float64)
assert_type(moment(_py_f_1d), np.float64)
assert_type(moment(_i16_1d), np.float64)
assert_type(moment(_f32_1d), np.float32)
assert_type(moment(_f64_1d), np.float64)
assert_type(moment(_f64_1d, _i64), np.float64)
assert_type(moment(_f32_1d, 2, center=0.5), np.float32)
assert_type(moment(_f32_1d, 2, center=_f32), np.float32)
assert_type(moment(_f32_1d, 2, center=_f64), np.float64 | Any)
assert_type(moment(_f64_1d, 2, center=_i64), np.float64)
assert_type(moment(_py_i_1d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_py_f_1d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_i16_1d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f32_1d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f64_1d, [1, 2]), onp.ArrayND[np.float64])

assert_type(moment(_py_i_1d, axis=None), np.float64)
assert_type(moment(_py_f_1d, axis=None), np.float64)
assert_type(moment(_i16_1d, axis=None), np.float64)
assert_type(moment(_f32_1d, axis=None), np.float32)
assert_type(moment(_f64_1d, axis=None), np.float64)
assert_type(moment(_f32_1d, _i64, axis=None), np.float64 | Any)
assert_type(moment(_py_i_1d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_py_f_1d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_i16_1d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f32_1d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f64_1d, [1, 2], axis=None), onp.ArrayND[np.float64])

assert_type(moment(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_i16_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_1d, keepdims=True), onp.ArrayND[np.float32])
assert_type(moment(_f64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f64_1d, _i64, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_i_1d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_f_1d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_i16_1d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_1d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f64_1d, [1, 2], keepdims=True), onp.ArrayND[np.float64])

# 2d

assert_type(moment(_py_i_2d), onp.Array1D[np.float64])
assert_type(moment(_py_f_2d), onp.Array1D[np.float64])
assert_type(moment(_i16_2d), onp.Array1D[np.float64])
assert_type(moment(_f32_2d), onp.Array1D[np.float32])
assert_type(moment(_f64_2d), onp.Array1D[np.float64])
assert_type(moment(_f32_2d, 2, center=_f64), onp.ArrayND[np.float64 | Any] | Any)
assert_type(moment(_f32_2d, 2, axis=None, center=_f64), np.float64 | Any)
assert_type(moment(_py_i_2d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_py_f_2d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_i16_2d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f32_2d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f64_2d, [1, 2]), onp.ArrayND[np.float64])

assert_type(moment(_py_i_2d, axis=None), np.float64)
assert_type(moment(_py_f_2d, axis=None), np.float64)
assert_type(moment(_i16_2d, axis=None), np.float64)
assert_type(moment(_f32_2d, axis=None), np.float32)
assert_type(moment(_f64_2d, axis=None), np.float64)
assert_type(moment(_py_i_2d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_py_f_2d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_i16_2d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f32_2d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f64_2d, [1, 2], axis=None), onp.ArrayND[np.float64])

assert_type(moment(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_i16_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_2d, keepdims=True), onp.ArrayND[np.float32])
assert_type(moment(_f64_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_i_2d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_f_2d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_i16_2d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_2d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f64_2d, [1, 2], keepdims=True), onp.ArrayND[np.float64])

# 3d

assert_type(moment(_py_i_3d), onp.Array2D[np.float64])
assert_type(moment(_py_f_3d), onp.Array2D[np.float64])
assert_type(moment(_i16_3d), onp.Array2D[np.float64])
assert_type(moment(_f32_3d), onp.Array2D[np.float32])
assert_type(moment(_f64_3d), onp.Array2D[np.float64])
assert_type(moment(_f64_3d, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(moment(_py_i_3d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_py_f_3d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_i16_3d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f32_3d, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f64_3d, [1, 2]), onp.ArrayND[np.float64])

assert_type(moment(_py_i_3d, axis=None), np.float64)
assert_type(moment(_py_f_3d, axis=None), np.float64)
assert_type(moment(_i16_3d, axis=None), np.float64)
assert_type(moment(_f32_3d, axis=None), np.float32)
assert_type(moment(_f64_3d, axis=None), np.float64)
assert_type(moment(_py_i_3d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_py_f_3d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_i16_3d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f32_3d, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f64_3d, [1, 2], axis=None), onp.ArrayND[np.float64])

assert_type(moment(_py_i_3d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_f_3d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_i16_3d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_3d, keepdims=True), onp.ArrayND[np.float32])
assert_type(moment(_f64_3d, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_i_3d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_py_f_3d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_i16_3d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_3d, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f64_3d, [1, 2], keepdims=True), onp.ArrayND[np.float64])

# nd
# NOTE: Pyrefly doesn't seem to be able to intersect the return types in case of multiple matching overloads
assert_type(moment(_i16_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(moment(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(moment(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(moment(_f32_nd, 2, center=_f64), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(moment(_i16_nd, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f16_nd, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f32_nd, [1, 2]), onp.ArrayND[np.float64])
assert_type(moment(_f64_nd, [1, 2], axis=(1, 2)), onp.ArrayND[np.float64])
assert_type(moment(_f80_nd, [1, 2]), onp.ArrayND[np.longdouble])

assert_type(moment(_i16_nd, axis=None), np.float64)
assert_type(moment(_f32_nd, axis=None), np.float32)
assert_type(moment(_f64_nd, axis=None), np.float64)
assert_type(moment(_i16_nd, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f32_nd, [1, 2], axis=None), onp.ArrayND[np.float64])
assert_type(moment(_f64_nd, [1, 2], axis=None), onp.ArrayND[np.float64])

assert_type(moment(_i16_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(moment(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f80_nd, keepdims=True), onp.ArrayND[np.float128])
assert_type(moment(_i16_nd, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f16_nd, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f32_nd, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f64_nd, [1, 2], keepdims=True), onp.ArrayND[np.float64])
assert_type(moment(_f80_nd, [1, 2], keepdims=True), onp.ArrayND[np.longdouble])
assert_type(moment(xp.ones(3)), Array)
assert_type(moment(_f64_1d, _i64, axis=None), np.float64)
assert_type(moment(_f32_1d, 2, center=0.5, axis=None), np.float32)
assert_type(moment(_f32_2d, _i64, keepdims=True), onp.ArrayND[np.float64 | Any])
assert_type(moment(_f64_1d, moment=3), np.float64 | Any)
