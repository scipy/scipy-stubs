# type-tests for `stats/_circstats.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.stats import circmean, circmedian, circstd, circvar, directional_stats
from scipy.stats._circstats import DirectionalStats

###

_i16_2d: onp.Array2D[np.int16]
_i16_3d: onp.Array3D[np.int16]
_i16_nd: onp.ArrayND[np.int16]
_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_i64_4d: onp.ArrayND[np.int64, tuple[int, int, int, int]]
_i64_nd: onp.ArrayND[np.int64]

_f16: np.float16
_f32: np.float32
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64: np.float64
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_4d: onp.ArrayND[np.float64, tuple[int, int, int, int]]
_f64_nd: onp.ArrayND[np.float64]

_list_i16_nd: list[onp.ArrayND[np.int16]]
_list_f32_1d: list[onp.Array1D[np.float32]]
_list_f64_1d: list[onp.Array1D[np.float64]]
_list_f64_2d: list[onp.Array2D[np.float64]]
_list_f64_nd: list[onp.ArrayND[np.float64]]

_c64_2d: onp.Array2D[np.complex64]
_c64_3d: onp.Array3D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64]

_c128_2d: onp.Array2D[np.complex128]
_c128_3d: onp.Array3D[np.complex128]
_c128_4d: onp.ArrayND[np.complex128, tuple[int, int, int, int]]
_c128_nd: onp.ArrayND[np.complex128]

_c160_2d: onp.Array2D[np.complex256]
_c160_3d: onp.Array3D[np.complex256]
_c160_nd: onp.ArrayND[np.complex256]

###
# circmedian

assert_type(circmedian(_f64_nd), np.float64)
assert_type(circmedian(_i16_2d), np.float64)
assert_type(circmedian(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(circmedian(_i16_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(circmedian(_f32_2d, axis=0, keepdims=True), onp.ArrayND[np.float32])
assert_type(circmedian(_f32_1d), np.float32)
assert_type(circmedian(_f32), np.float32)
assert_type(circmedian(_f64), np.float64)
assert_type(circmedian(xp.ones(3)), Array)
assert_type(circmedian(_f16), np.float64 | Any)
assert_type(circmedian(_f32_1d, high=_f64), np.float64 | Any)
assert_type(circmedian(_f32, keepdims=True), onp.ArrayND[np.float32])
assert_type(circmedian(1.0, keepdims=True), onp.ArrayND[np.float64])

###
# circmean

assert_type(circmean(_f64_nd), np.float64)
assert_type(circmean(_f64_nd, axis=None), np.float64)
assert_type(circmean(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(circmean(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(circmean(_f32_1d), np.float32)
assert_type(circmean(_f32), np.float32)
assert_type(circmean(_f64), np.float64)
assert_type(circmean(xp.ones(3)), Array)
assert_type(circmean(_i64_1d), np.float64)
assert_type(circmean(_i64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(circmean(_f16), np.float64 | Any)
assert_type(circmean(_f32_1d, high=_f64), np.float64 | Any)
assert_type(circmean(_f32, keepdims=True), onp.ArrayND[np.float32])
assert_type(circmean(1.0, keepdims=True), onp.ArrayND[np.float64])

###
# circvar

assert_type(circvar(_f64_nd), np.float64)
assert_type(circvar(_f64_nd, axis=None), np.float64)
assert_type(circvar(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(circvar(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(circvar(_f32_1d), np.float32)
assert_type(circvar(_f32), np.float32)
assert_type(circvar(_f64), np.float64)
assert_type(circvar(xp.ones(3)), Array)
assert_type(circvar(_i64_2d), np.float64)
assert_type(circvar(_i64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(circvar(_f16), np.float64 | Any)
assert_type(circvar(_f32_1d, high=_f64), np.float64 | Any)
assert_type(circvar(_f32, keepdims=True), onp.ArrayND[np.float32])
assert_type(circvar(1.0, keepdims=True), onp.ArrayND[np.float64])

###
# circstd

assert_type(circstd(_f64_nd), np.float64)
assert_type(circstd(_f64_nd, axis=None), np.float64)
assert_type(circstd(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(circstd(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(circstd(_f32_1d), np.float32)
assert_type(circstd(_f32), np.float32)
assert_type(circstd(_f64), np.float64)
assert_type(circstd(xp.ones(3)), Array)
assert_type(circstd(_i64_1d), np.float64)
assert_type(circstd(_i64_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(circstd(_f16), np.float64 | Any)
assert_type(circstd(_f32_1d, high=_f64), np.float64 | Any)
assert_type(circstd(_f32, keepdims=True), onp.ArrayND[np.float32])
assert_type(circstd(1.0, keepdims=True), onp.ArrayND[np.float64])

###
# directional_stats

assert_type(directional_stats(_i16_2d), DirectionalStats[onp.Array1D[np.float64], np.float64])
assert_type(directional_stats(_f32_2d), DirectionalStats[onp.Array1D[np.float32], np.float32])
assert_type(directional_stats(_f64_2d), DirectionalStats[onp.Array1D[np.float64], np.float64])
assert_type(directional_stats(_c64_2d), DirectionalStats[onp.Array1D[np.complex64], np.float32])
assert_type(directional_stats(_c128_2d), DirectionalStats[onp.Array1D[np.complex128], np.float64])
assert_type(directional_stats(_c160_2d), DirectionalStats[onp.Array1D[np.clongdouble], np.longdouble])
assert_type(directional_stats(_list_f32_1d), DirectionalStats[onp.Array1D[np.float32], np.float32])
assert_type(directional_stats(_list_f64_1d), DirectionalStats[onp.Array1D[np.float64], np.float64])

assert_type(directional_stats(_i16_3d), DirectionalStats[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(directional_stats(_f32_3d), DirectionalStats[onp.Array2D[np.float32], onp.Array1D[np.float32]])
assert_type(directional_stats(_f64_3d), DirectionalStats[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(directional_stats(_c64_3d), DirectionalStats[onp.Array2D[np.complex64], onp.Array1D[np.float32]])
assert_type(directional_stats(_c128_3d), DirectionalStats[onp.Array2D[np.complex128], onp.Array1D[np.float64]])
assert_type(directional_stats(_c160_3d), DirectionalStats[onp.Array2D[np.clongdouble], onp.Array1D[np.longdouble]])
assert_type(directional_stats(_list_f64_2d), DirectionalStats[onp.Array2D[np.float64], onp.Array1D[np.float64]])

assert_type(directional_stats(_f64_4d), DirectionalStats[onp.ArrayND[np.float64], onp.ArrayND[np.float64] | Any])

# https://github.com/facebook/pyrefly/issues/4910
assert_type(directional_stats(_i16_nd), DirectionalStats[onp.ArrayND[np.float64], np.float64 | Any])  # pyrefly:ignore[assert-type]
# pyright 1.1.412 regression workaround on numpy<2.1
assert_subtype[DirectionalStats[onp.ArrayND[np.float32], np.float32 | Any]](directional_stats(_f32_nd))
assert_subtype[DirectionalStats[onp.ArrayND[np.float64], np.float64 | Any]](directional_stats(_f64_nd))
assert_type(directional_stats(_c64_nd), DirectionalStats[onp.ArrayND[np.complex64], np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(directional_stats(_c128_nd), DirectionalStats[onp.ArrayND[np.complex128], np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(directional_stats(_list_i16_nd), DirectionalStats[onp.ArrayND[np.float64], np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(directional_stats(_list_f64_nd), DirectionalStats[onp.ArrayND[np.float64], np.float64 | Any])  # pyrefly:ignore[assert-type]
# pyrefly:ignore[assert-type]
assert_type(directional_stats(_c160_nd), DirectionalStats[onp.ArrayND[np.clongdouble], np.longdouble | Any])
assert_type(directional_stats(xp.ones((3, 2))), DirectionalStats[Array, Array])
assert_type(directional_stats(_i64_4d), DirectionalStats[onp.ArrayND[np.float64], onp.ArrayND[np.float64] | Any])
assert_type(directional_stats(_c128_4d), DirectionalStats[onp.ArrayND[np.complex128], onp.ArrayND[np.float64] | Any])
