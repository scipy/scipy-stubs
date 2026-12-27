# type-tests for `stats/_quantile.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.stats import estimated_cdf, quantile

###

_f64_0d: np.float64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_i64_0d: np.int64
_i64_1d: onp.Array1D[np.int64]
_i64_nd: onp.ArrayND[np.int64]

_f16_1d: onp.Array1D[np.float16]

_f32_0d: np.float32
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

###
# quantile

assert_type(quantile(_py_f_1d, 0.5), np.float64)
assert_type(quantile(_py_f_2d, 0.5), onp.Array1D[np.float64])
assert_type(quantile(_py_f_3d, 0.5), onp.Array2D[np.float64])
assert_type(quantile(_f64_1d, 0.5), np.float64)
assert_type(quantile(_f64_2d, 0.5), onp.Array1D[np.float64])
assert_type(quantile(_f64_3d, 0.5), onp.Array2D[np.float64])
assert_type(quantile(_f64_1d, 0.5, axis=None), np.float64)
assert_type(quantile(_f64_2d, 0.5, axis=None), np.float64)
assert_type(quantile(_f64_3d, 0.5, axis=None), np.float64)
assert_type(quantile(_f64_1d, 0.5, keepdims=True), onp.Array1D[np.float64])
assert_type(quantile(_f64_2d, 0.5, keepdims=True), onp.Array2D[np.float64])
assert_type(quantile(_f64_3d, 0.5, keepdims=True), onp.Array3D[np.float64])

# https://github.com/scipy/scipy-stubs/issues/1897
assert_type(quantile(_f32_1d, 0.5), np.float32)
assert_type(quantile(_f32_2d, 0.5), onp.Array1D[np.float32])
assert_type(quantile(_f32_3d, 0.5), onp.Array2D[np.float32])
assert_type(quantile(_f32_1d, 0.5, axis=None), np.float32)
assert_type(quantile(_f32_2d, 0.5, axis=None), np.float32)
assert_type(quantile(_f32_1d, 0.5, keepdims=True), onp.Array1D[np.float32])
assert_type(quantile(_f32_2d, 0.5, keepdims=True), onp.Array2D[np.float32])
assert_type(quantile(_f32_3d, 0.5, keepdims=True), onp.Array3D[np.float32])
assert_type(quantile(_f32_nd, 0.5), np.float32 | Any)  # pyrefly:ignore[assert-type]

# a *sequence* `p` is `float64`, and so co-promotes; only a `float` scalar `p` propagates
assert_type(quantile(_f32_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(quantile(_f32_1d, _f64_1d), onp.ArrayND[np.float64])
# `weights` co-promotes with `x` as well, so a weighted float32 `x` falls back to the gradual overload
assert_subtype[onp.ArrayND[np.float64] | np.float64 | Any](quantile(_f32_1d, 0.5, weights=_f64_1d))
assert_type(quantile(_py_f_1d, 0.5, weights=_f64_1d), np.float64)
assert_type(quantile(_f64_1d, 0.5, weights=_i64_1d), np.float64)
assert_type(quantile(_f64_2d, 0.5, weights=_i64_1d), onp.Array1D[np.float64])
assert_type(quantile(_f64_1d, 0.5, axis=None, weights=_f64_1d), np.float64)
assert_type(quantile(_f32_1d, 0.5, axis=None, weights=_f32_1d), np.float64 | Any)
assert_type(quantile(_f64_1d, 0.5, keepdims=True, weights=_f64_1d), onp.ArrayND[np.float64])
assert_type(quantile(_f32_1d, 0.5, keepdims=True, weights=_f32_1d), onp.ArrayND[np.float64 | Any])

assert_type(quantile(_py_f_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(quantile(_py_f_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(quantile(_py_f_3d, _f64_1d), onp.ArrayND[np.float64])
assert_type(quantile(_f64_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(quantile(_f64_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(quantile(_f64_3d, _f64_1d), onp.ArrayND[np.float64])
assert_type(quantile(_f64_1d, _f64_1d, axis=None), onp.ArrayND[np.float64])
assert_type(quantile(_f64_2d, _f64_1d, axis=None), onp.ArrayND[np.float64])
assert_type(quantile(_f64_3d, _f64_1d, axis=None), onp.ArrayND[np.float64])
assert_type(quantile(_f64_1d, _f64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(quantile(_f64_2d, _f64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(quantile(_f64_3d, _f64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(quantile(_f64_1d, 0.5, method="harrell-davis"), np.float64)
assert_type(quantile(_f64_1d, _f64_0d), np.float64)
assert_type(quantile(_f64_2d, _f64_0d), onp.Array1D[np.float64])
assert_type(quantile(_f64_3d, _f64_0d), onp.Array2D[np.float64])
assert_type(quantile(_py_f_2d, 0.5, axis=None), np.float64)
assert_type(quantile(_f64_2d, _f64_0d, axis=None), np.float64)
assert_type(quantile(_i64_nd, 0.5), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(quantile(_f64_nd, _f64_0d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(quantile(_f64_nd, 0.5, axis=None), np.float64)
assert_type(quantile(xp.ones(3), 0.5), Array)

###
# estimated_cdf

assert_type(estimated_cdf(_py_f_1d, 0.5), np.float64)
assert_type(estimated_cdf(_f64_1d, 0.5), np.float64)
assert_type(estimated_cdf(_f32_1d, 0.5), np.float32)
assert_type(estimated_cdf(_py_f_2d, 0.5), onp.Array1D[np.float64])
assert_type(estimated_cdf(_f64_2d, 0.5), onp.Array1D[np.float64])
assert_type(estimated_cdf(_f32_2d, 0.5), onp.Array1D[np.float32])
assert_type(estimated_cdf(_py_f_3d, 0.5), onp.Array2D[np.float64])
assert_type(estimated_cdf(_f64_3d, 0.5), onp.Array2D[np.float64])
assert_type(estimated_cdf(_f32_3d, 0.5), onp.Array2D[np.float32])
assert_type(estimated_cdf(_py_f_2d, 0.5, axis=None), np.float64 | Any)
assert_type(estimated_cdf(_f32_3d, 0.5, axis=None), np.float64 | Any)
assert_type(estimated_cdf(_f64_nd, 0.5), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(estimated_cdf(_f32_nd, 0.5), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(estimated_cdf(_i64_nd, 0.5), np.float64 | Any)  # pyrefly:ignore[assert-type]

assert_type(estimated_cdf(_py_f_1d, 0.5, keepdims=True), onp.Array1D[np.float64])
assert_type(estimated_cdf(_f64_1d, 0.5, keepdims=True), onp.Array1D[np.float64])
assert_type(estimated_cdf(_f32_1d, 0.5, keepdims=True), onp.Array1D[np.float32])
assert_type(estimated_cdf(_py_f_2d, 0.5, keepdims=True), onp.Array2D[np.float64])
assert_type(estimated_cdf(_f64_2d, 0.5, keepdims=True), onp.Array2D[np.float64])
assert_type(estimated_cdf(_f32_2d, 0.5, keepdims=True), onp.Array2D[np.float32])
assert_type(estimated_cdf(_py_f_3d, 0.5, keepdims=True), onp.Array3D[np.float64])
assert_type(estimated_cdf(_f64_3d, 0.5, keepdims=True), onp.Array3D[np.float64])
assert_type(estimated_cdf(_f32_3d, 0.5, keepdims=True), onp.Array3D[np.float32])
assert_type(estimated_cdf(_f64_nd, 0.5, keepdims=True), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_nd, 0.5, keepdims=True), onp.ArrayND[np.float32])

assert_type(estimated_cdf(_py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(estimated_cdf(_py_f_2d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_2d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_2d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_py_f_3d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_3d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_3d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_nd, _py_f_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_nd, _py_f_1d), onp.ArrayND[np.float64])

assert_type(estimated_cdf(_py_f_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_py_f_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_py_f_3d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_3d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_3d, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_nd, _f64_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_nd, _f64_1d), onp.ArrayND[np.float64])

assert_type(estimated_cdf(_py_f_1d, _f32_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_1d, _f32_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_py_f_2d, _f32_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_2d, _f32_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_2d, _f32_1d), onp.ArrayND[np.float32])
assert_type(estimated_cdf(_py_f_3d, _f32_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f64_3d, _f32_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_3d, _f32_1d), onp.ArrayND[np.float32])
assert_type(estimated_cdf(_f64_nd, _f32_1d), onp.ArrayND[np.float64])
assert_type(estimated_cdf(_f32_nd, _f32_1d), onp.ArrayND[np.float32])
assert_type(estimated_cdf(_f32_1d, _f16_1d), onp.ArrayND[np.float64 | Any])
assert_type(estimated_cdf(_f16_1d, _f32_1d), onp.ArrayND[np.float64 | Any])

assert_type(estimated_cdf(_py_f_1d, _i64_0d), np.float64)
assert_type(estimated_cdf(_i64_1d, _i64_0d), np.float64)
assert_type(estimated_cdf(_f64_1d, _i64_0d), np.float64)
assert_type(estimated_cdf(_f64_2d, _i64_0d), onp.Array1D[np.float64])
assert_type(estimated_cdf(_f64_3d, _i64_0d), onp.Array2D[np.float64])
assert_subtype[onp.ArrayND[np.float64] | Any](estimated_cdf(_f64_nd, _i64_0d))
assert_type(estimated_cdf(_f32_1d, _f32_0d), np.float64 | Any)
assert_type(estimated_cdf(xp.ones(3), 0.5), Array)
assert_type(estimated_cdf(_f64_2d, _i64_0d, axis=None), onp.ArrayND[np.float64] | Any)
