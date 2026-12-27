from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import lmoment

###

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_nd: list[list[list[list[float]]]]

_i64_0d: np.int64
_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_i64_nd: onp.ArrayND[np.int64]

_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

###

# 1d, 0d

assert_type(lmoment(_py_f_1d, 4), np.float64)
assert_type(lmoment(_i64_1d, 4), np.float64)
assert_type(lmoment(_f64_1d, 4), np.float64)
assert_type(lmoment(_f32_1d, 4), np.float32)
assert_type(lmoment(_f16_1d, 4), np.float32)
assert_type(lmoment(_f64_1d, _i64_0d), np.float64)
assert_type(lmoment(_f32_1d, _i64_0d), np.float32)
assert_type(lmoment(_py_f_1d, 4, axis=None), np.float64)
assert_type(lmoment(_i64_1d, 4, axis=None), np.float64)
assert_type(lmoment(_f64_1d, 4, axis=None), np.float64)
assert_type(lmoment(_f32_1d, 4, axis=None), np.float32)
assert_type(lmoment(_f16_1d, 4, axis=None), np.float32)
assert_type(lmoment(_py_f_1d, 4, keepdims=True), onp.Array1D[np.float64])
assert_type(lmoment(_i64_1d, 4, keepdims=True), onp.Array1D[np.float64])
assert_type(lmoment(_f64_1d, 4, keepdims=True), onp.Array1D[np.float64])
assert_type(lmoment(_f32_1d, 4, keepdims=True), onp.Array1D[np.float32])
assert_type(lmoment(_f16_1d, 4, keepdims=True), onp.Array1D[np.float32])

# 1d, 1d

assert_type(lmoment(_py_f_1d), onp.Array1D[np.float64])
assert_type(lmoment(_i64_1d), onp.Array1D[np.float64])
assert_type(lmoment(_f64_1d), onp.Array1D[np.float64])
assert_type(lmoment(_f32_1d), onp.Array1D[np.float32])
assert_type(lmoment(_f16_1d), onp.Array1D[np.float32])
assert_type(lmoment(_py_f_1d, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_i64_1d, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_f64_1d, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_f32_1d, axis=None), onp.Array1D[np.float32])
assert_type(lmoment(_f16_1d, axis=None), onp.Array1D[np.float32])
assert_type(lmoment(_py_f_1d, keepdims=True), onp.Array2D[np.float64])
assert_type(lmoment(_i64_1d, keepdims=True), onp.Array2D[np.float64])
assert_type(lmoment(_f64_1d, keepdims=True), onp.Array2D[np.float64])
assert_type(lmoment(_f32_1d, keepdims=True), onp.Array2D[np.float32])
assert_type(lmoment(_f16_1d, keepdims=True), onp.Array2D[np.float32])

# 2d, 0d

assert_type(lmoment(_py_f_2d, 4), onp.Array1D[np.float64])
assert_type(lmoment(_i64_2d, 4), onp.Array1D[np.float64])
assert_type(lmoment(_f64_2d, 4), onp.Array1D[np.float64])
assert_type(lmoment(_f32_2d, 4), onp.Array1D[np.float32])
assert_type(lmoment(_f16_2d, 4), onp.Array1D[np.float32])
assert_type(lmoment(_py_f_2d, 4, axis=None), np.float64)
assert_type(lmoment(_i64_2d, 4, axis=None), np.float64)
assert_type(lmoment(_f64_2d, 4, axis=None), np.float64)
assert_type(lmoment(_f32_2d, 4, axis=None), np.float32)
assert_type(lmoment(_f16_2d, 4, axis=None), np.float32)
assert_type(lmoment(_py_f_2d, 4, keepdims=True), onp.Array2D[np.float64])
assert_type(lmoment(_i64_2d, 4, keepdims=True), onp.Array2D[np.float64])
assert_type(lmoment(_f64_2d, 4, keepdims=True), onp.Array2D[np.float64])
assert_type(lmoment(_f32_2d, 4, keepdims=True), onp.Array2D[np.float32])
assert_type(lmoment(_f16_2d, 4, keepdims=True), onp.Array2D[np.float32])

# 2d, 1d

assert_type(lmoment(_py_f_2d), onp.Array2D[np.float64])
assert_type(lmoment(_i64_2d), onp.Array2D[np.float64])
assert_type(lmoment(_f64_2d), onp.Array2D[np.float64])
assert_type(lmoment(_f32_2d), onp.Array2D[np.float32])
assert_type(lmoment(_f16_2d), onp.Array2D[np.float32])
assert_type(lmoment(_py_f_2d, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_i64_2d, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_f64_2d, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_f32_2d, axis=None), onp.Array1D[np.float32])
assert_type(lmoment(_f16_2d, axis=None), onp.Array1D[np.float32])
assert_type(lmoment(_py_f_2d, keepdims=True), onp.Array3D[np.float64])
assert_type(lmoment(_i64_2d, keepdims=True), onp.Array3D[np.float64])
assert_type(lmoment(_f64_2d, keepdims=True), onp.Array3D[np.float64])
assert_type(lmoment(_f32_2d, keepdims=True), onp.Array3D[np.float32])
assert_type(lmoment(_f16_2d, keepdims=True), onp.Array3D[np.float32])

# nd, 0d

assert_type(lmoment(_py_f_nd, 4), onp.ArrayND[np.float64] | Any)
# https://github.com/facebook/pyrefly/issues/4910
assert_type(lmoment(_i64_nd, 4), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(lmoment(_f64_nd, 4), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(lmoment(_f64_nd, 4, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(lmoment(_f32_nd, 4), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(lmoment(_f16_nd, 4), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(lmoment(_py_f_nd, 4, axis=None), np.float64)
assert_type(lmoment(_i64_nd, 4, axis=None), np.float64)
assert_type(lmoment(_f64_nd, 4, axis=None), np.float64)
assert_type(lmoment(_f32_nd, 4, axis=None), np.float32)
assert_type(lmoment(_f16_nd, 4, axis=None), np.float32)
assert_type(lmoment(_py_f_nd, 4, keepdims=True), onp.ArrayND[np.float64])
assert_type(lmoment(_i64_nd, 4, keepdims=True), onp.ArrayND[np.float64])
assert_type(lmoment(_f64_nd, 4, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(lmoment(_f32_nd, 4, keepdims=True), onp.ArrayND[np.float32])
assert_type(lmoment(_f16_nd, 4, keepdims=True), onp.ArrayND[np.float32])

# nd, 1d

assert_type(lmoment(_py_f_nd), onp.ArrayND[np.float64])
assert_type(lmoment(_i64_nd), onp.ArrayND[np.float64])
assert_type(lmoment(_f64_nd), onp.ArrayND[np.float64])
assert_type(lmoment(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64])
assert_type(lmoment(_f32_nd), onp.ArrayND[np.float32])
assert_type(lmoment(_f16_nd), onp.ArrayND[np.float32])
assert_type(lmoment(_py_f_nd, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_i64_nd, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_f64_nd, axis=None), onp.Array1D[np.float64])
assert_type(lmoment(_f32_nd, axis=None), onp.Array1D[np.float32])
assert_type(lmoment(_f16_nd, axis=None), onp.Array1D[np.float32])
assert_type(lmoment(_py_f_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(lmoment(_i64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(lmoment(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(lmoment(_py_f_nd, axis=None, keepdims=True), onp.ArrayND[np.float64])
assert_type(lmoment(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(lmoment(_f16_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(lmoment(_f32_3d, axis=None, keepdims=True), onp.ArrayND[np.float32])
assert_type(lmoment(xp.ones(3)), Array)
assert_type(lmoment(_f32_3d, 4), onp.ArrayND[np.float32] | Any)
assert_type(lmoment(_f32_3d, 4, keepdims=True), onp.ArrayND[np.float32])
