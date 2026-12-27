# type-tests for `linalg/_misc.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import bandwidth, norm

###

_py_i: int
_py_f: float
_py_c: complex

_i64: np.int64
_f32: np.float32
_f80: np.float128

_f32_1d: onp.Array1D[np.float32]

_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_c128_2d: onp.Array2D[np.complex128]

_f64_3d: onp.Array3D[np.float64]
_c128_3d: onp.Array3D[np.complex128]

_bool_nd: onp.ArrayND[np.bool]
_f16_nd: onp.ArrayND[np.float16]
_f64_nd: onp.ArrayND[np.float64]
_f32_nd: onp.ArrayND[np.float32]
_f80_nd: onp.ArrayND[np.float128]
_i32_nd: onp.ArrayND[np.int32]
_c64_nd: onp.ArrayND[np.complex64]
_c128_nd: onp.ArrayND[np.complex128]
_c160_nd: onp.ArrayND[np.complex256]
_any_nd: onp.ArrayND[Any]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]

###
# bandwidth

assert_type(bandwidth(_f64_2d), tuple[int, int])
assert_type(bandwidth(_f64_3d), tuple[onp.Array1D[np.int64], onp.Array1D[np.int64]])
assert_type(bandwidth(_c128_2d), tuple[int, int])
assert_type(bandwidth(_c128_3d), tuple[onp.Array1D[np.int64], onp.Array1D[np.int64]])
assert_type(bandwidth(xp.eye(3)), tuple[Array, Array])

###
# norm

assert_type(norm(_py_i), np.float64)
assert_type(norm(_py_f), np.float64)
assert_type(norm(_py_c), np.float64)
assert_type(norm(_f32), np.float32)
assert_type(norm(_f80), np.float64 | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(norm(_i32_nd), np.float64)
assert_type(norm(_f64_nd), float)
assert_type(norm(_c128_nd), float)
assert_type(norm(_py_f_1d), float)
assert_type(norm(_py_f_2d), float)
assert_type(norm(_f64_2d, _i64), float)
assert_type(norm([3.0, 4.0]), float)
assert_subtype[float](norm(_any_nd))
assert_type(norm(_f32_nd), float | np.float32)
assert_type(norm(_c64_nd), float | np.float32)
assert_type(norm(_bool_nd), np.float64 | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_f16_nd), np.float64 | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_f80_nd), np.float64 | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_c160_nd), np.float64 | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(norm(_f64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(norm(_f64_nd, None, 0, keepdims=True), onp.ArrayND[np.float64])
assert_type(norm(_i32_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(norm(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(norm(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(norm(_c64_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(norm(_f80_nd, keepdims=True), onp.ArrayND[np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_c160_nd, keepdims=True), onp.ArrayND[np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(norm(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(norm(_f32_2d, keepdims=True), onp.Array2D[np.float32])

assert_type(norm(_f64_2d, axis=0), onp.Array1D[np.float64])
assert_type(norm([_f64_nd, _f64_nd], axis=0), onp.ArrayND[np.float64])
assert_type(norm(_f64_3d, axis=(0, 1)), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float64]](norm(_i32_nd, axis=0))
assert_subtype[onp.ArrayND[np.float64]](norm(_c128_nd, axis=0))
assert_type(norm(_py_f_2d, axis=0), onp.Array1D[np.float64])
assert_type(norm(_f32_2d, axis=0), onp.ArrayND[np.float32])
assert_subtype[onp.ArrayND[np.float32]](norm(_c64_nd, axis=0))
assert_type(norm(_bool_nd, axis=0), onp.ArrayND[np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_f16_nd, axis=0), onp.ArrayND[np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_f80_nd, axis=0), onp.ArrayND[np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_c160_nd, axis=0), onp.ArrayND[np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(norm(_py_f_1d, axis=0), np.float64)
assert_type(norm(_f64_2d, axis=(0, 1)), np.float64)
assert_type(norm(_f32_1d, axis=0), np.float32)
assert_type(norm(_f32_2d, axis=(0, 1)), np.float32)
assert_type(norm(xp.eye(3)), Array)
