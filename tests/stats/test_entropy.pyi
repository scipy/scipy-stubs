# type-tests for `stats/_entropy.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import differential_entropy, entropy

_i8_0d: np.int8
_i8_1d: onp.Array1D[np.int8]
_i8_2d: onp.Array2D[np.int8]
_i8_3d: onp.Array3D[np.int8]
_i8_nd: onp.ArrayND[np.int8, tuple[int, ...]]
_i8_any: onp.ArrayND[np.int8]

_f16_0d: np.float16
_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_3d: onp.Array3D[np.float16]
_f16_nd: onp.ArrayND[np.float16, tuple[int, ...]]

_f32_0d: np.float32
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32, tuple[int, ...]]
_f32_any: onp.ArrayND[np.float32]

_f64_0d: np.float64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64, tuple[int, ...]]
_f64_any: onp.ArrayND[np.float64]

_f80_0d: np.float128
_f80_1d: onp.Array1D[np.float128]
_f80_2d: onp.Array2D[np.float128]
_f80_3d: onp.Array3D[np.float128]
_f80_nd: onp.ArrayND[np.float128, tuple[int, ...]]

_c64_0d: np.complex64
_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c64_3d: onp.Array3D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64, tuple[int, ...]]

_py_f_0d: float
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]
_py_f_nd: list[list[list[list[list[list[float]]]]]]

_py_c_0d: complex
_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]
_py_c_3d: list[list[list[complex]]]
_py_c_nd: list[list[list[list[list[list[complex]]]]]]

###
# entropy

assert_type(entropy(_i8_0d), np.float64)
assert_type(entropy(_i8_1d), np.float64)
assert_type(entropy(_i8_2d), onp.Array1D[np.float64])
assert_type(entropy(_i8_3d), onp.Array2D[np.float64])
assert_type(entropy(_i8_nd), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_i8_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_i8_nd, axis=None), np.float64)
assert_type(entropy(_f16_0d), np.float32)
assert_type(entropy(_f16_1d), np.float32)
assert_type(entropy(_f16_2d), onp.Array1D[np.float32])
assert_type(entropy(_f16_3d), onp.Array2D[np.float32])
assert_type(entropy(_f16_nd), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_f16_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(entropy(_f16_nd, axis=None), np.float32)
assert_type(entropy(_f32_0d), np.float32)
assert_type(entropy(_f32_1d), np.float32)
assert_type(entropy(_f32_2d), onp.Array1D[np.float32])
assert_type(entropy(_f32_3d), onp.Array2D[np.float32])
assert_type(entropy(_f32_nd, axis=(1, 2)), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_f32_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float32])
assert_type(entropy(_f32_nd, axis=None), np.float32)
assert_type(entropy(_f64_0d), np.float64)
assert_type(entropy(_f64_1d), np.float64)
assert_type(entropy(_f64_2d), onp.Array1D[np.float64])
assert_type(entropy(_f64_3d), onp.Array2D[np.float64])
assert_type(entropy(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_f64_nd, axis=None), np.float64)
assert_type(entropy(_py_f_0d), np.float64)
assert_type(entropy(_py_f_1d), np.float64)
assert_type(entropy(_py_f_2d), onp.Array1D[np.float64])
assert_type(entropy(_py_f_3d), onp.Array2D[np.float64])
assert_type(entropy(_py_f_nd), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_py_f_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_py_f_nd, axis=None), np.float64)

assert_type(entropy(_i8_1d, _f16_0d), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_i8_nd, _f16_0d), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_f16_0d, _f16_0d), np.float32)
assert_type(entropy(_f16_1d, _f16_0d), np.float32)
assert_type(entropy(_f16_2d, _f16_0d), onp.Array1D[np.float32])
assert_type(entropy(_f16_3d, _f16_0d), onp.Array2D[np.float32])
assert_type(entropy(_f16_nd, _f16_0d), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_f16_nd, _f16_0d, keepdims=True), onp.ArrayND[np.float32])
assert_type(entropy(_f16_nd, _f16_0d, axis=None), np.float32)
assert_type(entropy(_f32_0d, _f16_0d), np.float32)
assert_type(entropy(_f32_1d, _f16_0d), np.float32)
assert_type(entropy(_f32_2d, _f16_0d), onp.Array1D[np.float32])
assert_type(entropy(_f32_3d, _f16_0d), onp.Array2D[np.float32])
assert_type(entropy(_f32_nd, _f16_0d), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_f32_nd, _f16_0d, keepdims=True), onp.ArrayND[np.float32])
assert_type(entropy(_f32_nd, _f16_0d, axis=None), np.float32)
assert_type(entropy(_f64_0d, _f16_0d), np.float64)
assert_type(entropy(_f64_1d, _f16_0d), np.float64)
assert_type(entropy(_f64_2d, _f16_0d), onp.Array1D[np.float64])
assert_type(entropy(_f64_3d, _f16_0d), onp.Array2D[np.float64])
assert_type(entropy(_f64_nd, _f16_0d), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_f64_nd, _f16_0d, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_f64_nd, _f16_0d, axis=None), np.float64)
assert_type(entropy(_py_f_1d, _f16_0d), np.float64)
assert_type(entropy(_py_f_2d, _f16_0d), onp.Array1D[np.float64])
assert_type(entropy(_py_f_3d, _f16_0d), onp.Array2D[np.float64])
assert_type(entropy(_py_f_nd, _f16_0d), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_py_f_nd, _f16_0d, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_py_f_nd, _f16_0d, axis=None), np.float64)

assert_type(entropy(_i8_0d, _py_f_0d), np.float64)
assert_type(entropy(_i8_1d, _py_f_0d), np.float64)
assert_type(entropy(_i8_2d, _py_f_0d), onp.Array1D[np.float64])
assert_type(entropy(_i8_3d, _py_f_0d), onp.Array2D[np.float64])
assert_type(entropy(_i8_nd, _py_f_0d), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_i8_nd, _py_f_0d, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_i8_nd, _py_f_0d, axis=None), np.float64)
assert_type(entropy(_f16_0d, _py_f_0d), np.float32)
assert_type(entropy(_f16_1d, _py_f_0d), np.float32)
assert_type(entropy(_f16_2d, _py_f_0d), onp.Array1D[np.float32])
assert_type(entropy(_f16_3d, _py_f_0d), onp.Array2D[np.float32])
assert_type(entropy(_f16_nd, _py_f_0d, axis=(1, 2)), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_f16_nd, _py_f_0d, axis=(1, 2), keepdims=True), onp.ArrayND[np.float32])
assert_type(entropy(_f16_nd, _py_f_0d, axis=None), np.float32)
assert_type(entropy(_f32_0d, _py_f_0d), np.float32)
assert_type(entropy(_f32_1d, _py_f_0d), np.float32)
assert_type(entropy(_f32_2d, _py_f_0d), onp.Array1D[np.float32])
assert_type(entropy(_f32_3d, _py_f_0d), onp.Array2D[np.float32])
assert_type(entropy(_f32_nd, _py_f_0d), onp.ArrayND[np.float32] | Any)
assert_type(entropy(_f32_nd, _py_f_0d, keepdims=True), onp.ArrayND[np.float32])
assert_type(entropy(_f32_nd, _py_f_0d, axis=None), np.float32)
assert_type(entropy(_f32_nd, _py_f_0d, None, None), np.float32)
assert_type(entropy(_f64_0d, _py_f_0d), np.float64)
assert_type(entropy(_f64_1d, _py_f_0d), np.float64)
assert_type(entropy(_f64_2d, _py_f_0d), onp.Array1D[np.float64])
assert_type(entropy(_f64_3d, _py_f_0d), onp.Array2D[np.float64])
assert_type(entropy(_f64_nd, _py_f_0d), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_f64_nd, _py_f_0d, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_f64_nd, _py_f_0d, axis=None), np.float64)
assert_type(entropy(_py_f_0d, _py_f_0d), np.float64)
assert_type(entropy(_py_f_1d, _py_f_0d), np.float64)
assert_type(entropy(_py_f_2d, _py_f_0d), onp.Array1D[np.float64])
assert_type(entropy(_py_f_3d, _py_f_0d), onp.Array2D[np.float64])
assert_type(entropy(_py_f_nd, _py_f_0d), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_py_f_nd, _py_f_0d, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_py_f_nd, _py_f_0d, axis=None), np.float64)
assert_type(entropy(_f32_1d, _i8_1d), np.float32)
assert_type(entropy(_f32_2d, _i8_2d), onp.Array1D[np.float32])
assert_type(entropy(_f64_any), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(entropy(_f32_any), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(entropy(_f64_1d, base=_f32_0d), np.float64)
assert_type(entropy(_f32_1d, base=_f64_0d), np.float32)
assert_type(entropy(xp.ones(3)), Array)
assert_type(entropy(_i8_nd, None, None, None), np.float64)
assert_type(entropy(_f32_3d, _f64_3d, None, None), np.float64)
assert_type(entropy(_f32_2d, _f64_2d, axis=None), np.float64)
assert_type(entropy(_f32_1d, _f64_1d), np.float64)
assert_type(entropy(_f32_2d, _f64_2d), onp.Array1D[np.float64])
assert_type(entropy(_i8_1d, _i8_2d), onp.Array1D[np.float64])
assert_type(entropy(_f32_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(entropy(_f32_3d, _f64_3d), onp.Array2D[np.float64])
assert_type(entropy(_i8_1d, _i8_3d), onp.Array2D[np.float64])
assert_type(entropy(_f32_3d, _f64_1d), onp.Array2D[np.float64])
assert_type(entropy(_f32_nd, _f64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(entropy(_f32_nd, _f64_nd), onp.ArrayND[np.float64] | Any)
assert_type(entropy(_f32_1d, _f32_2d), onp.Array1D[np.float32])
assert_type(entropy(_f32_1d, _f32_3d), onp.Array2D[np.float32])

###
# differential_entropy

assert_type(differential_entropy(_i8_0d), np.float64)
assert_type(differential_entropy(_i8_1d), np.float64)
assert_type(differential_entropy(_i8_2d), onp.Array1D[np.float64])
assert_type(differential_entropy(_i8_3d), onp.Array2D[np.float64])
assert_type(differential_entropy(_i8_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(differential_entropy(_i8_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(differential_entropy(_i8_nd, axis=None), np.float64)
assert_type(differential_entropy(_f16_0d), np.float16)
assert_type(differential_entropy(_f16_1d), np.float16)
assert_type(differential_entropy(_f16_2d), onp.Array1D[np.float16])
assert_type(differential_entropy(_f16_3d), onp.Array2D[np.float16])
assert_type(differential_entropy(_f16_nd), onp.ArrayND[np.float16] | Any)
assert_type(differential_entropy(_f16_nd, keepdims=True), onp.ArrayND[np.float16])
assert_type(differential_entropy(_f16_nd, axis=None), np.float16)
assert_type(differential_entropy(_f32_0d), np.float32)
assert_type(differential_entropy(_f32_1d), np.float32)
assert_type(differential_entropy(_f32_2d), onp.Array1D[np.float32])
assert_type(differential_entropy(_f32_3d), onp.Array2D[np.float32])
assert_type(differential_entropy(_f32_nd, axis=(1, 2)), onp.ArrayND[np.float32] | Any)
assert_type(differential_entropy(_f32_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float32])
assert_type(differential_entropy(_f32_nd, axis=None), np.float32)
assert_type(differential_entropy(_f64_0d), np.float64)
assert_type(differential_entropy(_f64_1d), np.float64)
assert_type(differential_entropy(_f64_2d), onp.Array1D[np.float64])
assert_type(differential_entropy(_f64_3d), onp.Array2D[np.float64])
assert_type(differential_entropy(_f64_nd), onp.ArrayND[np.float64] | Any)
assert_type(differential_entropy(_f64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(differential_entropy(_f64_nd, axis=None), np.float64)
assert_type(differential_entropy(_f80_0d), np.float128)
assert_type(differential_entropy(_f80_1d), np.float128)
assert_type(differential_entropy(_f80_2d), onp.Array1D[np.float128])
assert_type(differential_entropy(_f80_3d), onp.Array2D[np.float128])
assert_type(differential_entropy(_f80_nd), onp.ArrayND[np.float128] | Any)
assert_type(differential_entropy(_f80_nd, keepdims=True), onp.ArrayND[np.float128])
assert_type(differential_entropy(_f80_nd, axis=None), np.float128)
assert_type(differential_entropy(_c64_0d), np.complex64)
assert_type(differential_entropy(_c64_1d), np.complex64)
assert_type(differential_entropy(_c64_2d), onp.Array1D[np.complex64])
assert_type(differential_entropy(_c64_3d), onp.Array2D[np.complex64])
assert_type(differential_entropy(_c64_nd), onp.ArrayND[np.complex64] | Any)
assert_type(differential_entropy(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(differential_entropy(_c64_nd, axis=None), np.complex64)
assert_type(differential_entropy(_py_f_0d), np.float64)
assert_type(differential_entropy(_py_f_1d), np.float64)
assert_type(differential_entropy(_py_f_2d), onp.Array1D[np.float64])
assert_type(differential_entropy(_py_f_3d), onp.Array2D[np.float64])
assert_type(differential_entropy(_py_f_nd), onp.ArrayND[np.float64] | Any)
assert_type(differential_entropy(_py_f_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(differential_entropy(_py_f_nd, axis=None), np.float64)
assert_type(differential_entropy(_py_c_0d), np.complex128)
assert_type(differential_entropy(_py_c_1d), np.complex128)
assert_type(differential_entropy(_py_c_2d), onp.Array1D[np.complex128])
assert_type(differential_entropy(_py_c_3d), onp.Array2D[np.complex128])
assert_type(differential_entropy(_py_c_nd, axis=(1, 2)), onp.ArrayND[np.complex128] | Any)
assert_type(differential_entropy(_py_c_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.complex128])
assert_type(differential_entropy(_py_c_nd, axis=None), np.complex128)
assert_type(differential_entropy(_f64_any), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(differential_entropy(_i8_any), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(differential_entropy(_f64_1d, base=_f32_0d), np.float64)
assert_type(differential_entropy(_f32_1d, base=_f64_0d), np.float32)
assert_type(differential_entropy(_f64_1d, window_length=_i8_0d), np.float64)
assert_type(differential_entropy(xp.ones(3)), Array)
