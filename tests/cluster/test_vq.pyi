from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.cluster import vq

###

_i64: np.int64

_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_f32_2d: onp.Array2D[np.float32]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_f32_f64_2d: onp.Array2D[np.float32 | np.float64]
_f80_2d: onp.Array2D[np.float128]
_c128_2d: onp.Array2D[np.complex128]

_f64_Nd: np.ndarray[tuple[int, ...], np.dtype[np.float64]]
_any_nd: onp.ArrayND[Any]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f32_f64_1d: list[np.float32 | np.float64]

###

# whiten
assert_type(vq.whiten(_i64_2d), onp.Array2D[np.float64])
assert_type(vq.whiten(_f64_2d), onp.Array2D[np.float64])
assert_type(vq.whiten(_c128_2d), onp.Array2D[np.complex128])
assert_type(vq.whiten(_i64_1d), onp.Array1D[np.float64])
assert_type(vq.whiten(_f64_1d), onp.Array1D[np.float64])
assert_subtype[onp.ArrayND[np.float64]](vq.whiten(_f64_nd))
assert_type(vq.whiten(xp.ones((3, 2))), Array)

# vq
assert_type(vq.vq(_f32_2d, _f32_2d), tuple[onp.Array1D[np.int32], onp.Array1D[np.float32]])
assert_type(vq.vq(_f64_2d, _f64_2d), tuple[onp.Array1D[np.int32], onp.Array1D[np.float64]])
assert_type(vq.vq(_f64_2d, _f32_2d), tuple[onp.Array1D[np.int32], onp.Array1D[np.float64]])
assert_type(vq.vq(_f80_2d, _f80_2d), tuple[onp.Array1D[np.int32], onp.Array1D[np.float64 | Any]])
assert_type(vq.vq(_i64_2d, _i64_2d), tuple[onp.Array1D[np.int32 | Any], onp.Array1D[np.float64 | Any]])
assert_type(vq.vq(_i64_2d, _f64_2d), tuple[onp.Array1D[np.int32 | Any], onp.Array1D[np.float64 | Any]])
assert_subtype[tuple[onp.Array1D[np.int32], onp.Array1D[np.float64]]](vq.vq(_any_nd, _any_nd))
assert_type(vq.vq(xp.ones((3, 2)), xp.ones((3, 2))), tuple[Array, Array])

# py_vq
assert_type(vq.py_vq(_i64_2d, _i64_2d), tuple[onp.Array1D[np.intp], onp.Array1D[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(vq.py_vq(_f32_2d, _f32_2d), tuple[onp.Array1D[np.intp], onp.Array1D[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(vq.py_vq(_f64_2d, _f64_2d), tuple[onp.Array1D[np.intp], onp.Array1D[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(vq.py_vq(_f80_2d, _f80_2d), tuple[onp.Array1D[np.intp], onp.Array1D[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# kmeans
assert_type(vq.kmeans(_f32_2d, 2), tuple[onp.Array2D[np.float32], np.float32])
assert_type(vq.kmeans(_f64_2d, 2), tuple[onp.Array2D[np.float64], np.float64])
assert_type(vq.kmeans(_f32_1d, 2), tuple[onp.Array1D[np.float32], np.float32])
assert_type(vq.kmeans(_f64_1d, 2), tuple[onp.Array1D[np.float64], np.float64])
assert_type(vq.kmeans(_f64_2d, _i64), tuple[onp.Array2D[np.float64], np.float64])
assert_type(vq.kmeans(_f32_1d, _py_f_1d), tuple[onp.Array1D[np.float32], np.float32])
assert_type(vq.kmeans(_f64_1d, _py_f_1d), tuple[onp.Array1D[np.float64], np.float64])
assert_subtype[tuple[onp.ArrayND[np.float64], np.float64]](vq.kmeans(_f64_nd, 2))
assert_subtype[tuple[onp.ArrayND[np.float64], np.float64]](vq.kmeans(_any_nd, 2))
assert_type(vq.kmeans(_f64_Nd, 2), tuple[np.ndarray[tuple[int, ...], np.dtype[np.float64]], np.float64])
assert_type(vq.kmeans(_f32_f64_2d, 2), tuple[onp.Array2D[np.float32 | np.float64], np.float32 | np.float64])
assert_type(vq.kmeans(_py_f32_f64_1d, 2), tuple[onp.Array1D[np.float64 | Any], np.float64 | Any])
assert_type(vq.kmeans(_f64_2d, 2, seed=0), tuple[onp.ArrayND[np.float64 | Any], np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(vq.kmeans(_f64_1d, _py_f_1d, seed=0), tuple[onp.ArrayND[np.float64 | Any], np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(vq.kmeans(_py_f_1d, 2), tuple[onp.Array1D[np.float64], np.float64])
assert_type(vq.kmeans(_py_f_2d, 2), tuple[onp.Array2D[np.float64], np.float64])
assert_type(vq.kmeans(xp.ones((3, 2)), 2), tuple[Array, Array])

# kmeans2
assert_type(vq.kmeans2(_f32_2d, 2), tuple[onp.Array2D[np.float32], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f64_2d, 2), tuple[onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f32_1d, 2), tuple[onp.Array1D[np.float32], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f64_1d, 2), tuple[onp.Array1D[np.float64], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f64_2d, _i64), tuple[onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_py_f_1d, 2), tuple[onp.Array1D[np.float64], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f32_1d, _py_f_1d), tuple[onp.Array1D[np.float32], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f64_1d, _py_f_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.int32]])
assert_subtype[tuple[onp.ArrayND[np.float64], onp.Array1D[np.int32]]](vq.kmeans2(_f64_nd, 2))
assert_subtype[tuple[onp.ArrayND[np.float64], onp.Array1D[np.int32]]](vq.kmeans2(_any_nd, 2))
assert_type(vq.kmeans2(_f64_Nd, 2), tuple[np.ndarray[tuple[int, ...], np.dtype[np.float64]], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f32_f64_2d, 2), tuple[onp.Array2D[np.float32 | np.float64], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_py_f32_f64_1d, 2), tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(_f64_2d, 2, seed=0), tuple[onp.ArrayND[np.float64 | Any], onp.Array1D[np.int32]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(vq.kmeans2(_f64_1d, _py_f_1d, seed=0), tuple[onp.ArrayND[np.float64 | Any], onp.Array1D[np.int32]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(vq.kmeans2(_py_f_2d, 2), tuple[onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(vq.kmeans2(xp.ones((3, 2)), 2, minit="points"), tuple[Array, Array])
