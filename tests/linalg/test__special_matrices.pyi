from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import (
    block_diag,
    circulant,
    companion,
    convolution_matrix,
    dft,
    fiedler,
    fiedler_companion,
    hadamard,
    hankel,
    helmert,
    hilbert,
    invhilbert,
    invpascal,
    leslie,
    pascal,
    toeplitz,
)

###

_py_b_1d: list[bool]
_py_b_2d: list[list[bool]]
_py_b_3d: list[list[list[bool]]]

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
_py_i_3d: list[list[list[int]]]

_py_f_0d: float
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]
_py_c_3d: list[list[list[complex]]]
_py_c_1d_tuple: tuple[float, complex, float]

_bool_1d: onp.Array1D[np.bool]

_u8_1d: onp.Array1D[np.uint8]
_u8_2d: onp.Array2D[np.uint8]
_u8_3d: onp.Array3D[np.uint8]
_u8_nd: onp.ArrayND[np.uint8]

_u64_1d: onp.Array1D[np.uint64]

_i64: np.int64
_i64_1d: onp.Array1D[np.int64]

_f32_1d: onp.Array1D[np.float32]
_f32_1d_list: list[np.float32]
_f32_2d_list: list[list[np.float32]]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_1d: onp.Array1D[np.float64]
_any_1d: onp.Array1D[Any]
_any_nd: onp.ArrayND[Any]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_c128_nd: onp.ArrayND[np.complex128]

###

# toeplitz

assert_type(toeplitz(_py_b_1d), onp.Array2D[np.bool])
assert_type(toeplitz(_py_b_2d), onp.Array3D[np.bool])
assert_type(toeplitz(_py_b_3d), onp.ArrayND[np.bool])

assert_type(toeplitz(_py_i_1d), onp.Array2D[np.int_])
assert_type(toeplitz(_py_i_2d), onp.Array3D[np.int_])
assert_type(toeplitz(_py_i_3d), onp.ArrayND[np.int_])

assert_type(toeplitz(_py_f_1d), onp.Array2D[np.float64])
assert_type(toeplitz(_py_f_2d), onp.Array3D[np.float64])
assert_type(toeplitz(_py_f_3d), onp.ArrayND[np.float64])

assert_type(toeplitz(_py_c_1d), onp.Array2D[np.complex128])
assert_type(toeplitz(_py_c_2d), onp.Array3D[np.complex128])
assert_type(toeplitz(_py_c_3d), onp.ArrayND[np.complex128])

assert_type(toeplitz(_u8_1d), onp.Array2D[np.uint8])
assert_type(toeplitz(_u8_2d), onp.Array3D[np.uint8])
assert_type(toeplitz(_u8_3d), onp.ArrayND[np.uint8])
assert_type(toeplitz(_u8_nd), onp.ArrayND[np.uint8])

assert_type(toeplitz(_f32_1d), onp.Array2D[np.float32])
assert_type(toeplitz(_f32_2d), onp.Array3D[np.float32])
assert_type(toeplitz(_f32_3d), onp.ArrayND[np.float32])
assert_type(toeplitz(_f32_nd), onp.ArrayND[np.float32])

assert_type(toeplitz(_f64_1d, _f64_1d), onp.Array2D[np.float64])
assert_type(toeplitz(_f64_2d, _f64_2d), onp.Array3D[np.float64])
assert_type(toeplitz(_f64_3d, _f64_3d), onp.ArrayND[np.float64])
assert_type(toeplitz(_f64_nd, _f64_nd), onp.ArrayND[np.float64])

assert_type(toeplitz(_f32_1d, _f32_1d), onp.Array2D[np.float32])
assert_type(toeplitz(_f32_2d, _f32_2d_list), onp.Array3D[np.float32])
assert_type(toeplitz(_f32_nd, _f32_1d_list), onp.ArrayND[np.float32])

assert_type(toeplitz(_py_b_1d, _u8_1d), onp.ArrayND[Any])
assert_type(toeplitz(_py_i_1d, _u8_1d), onp.Array2D[np.int_])
assert_type(toeplitz(_py_i_1d, _u64_1d), onp.ArrayND[Any])
assert_type(toeplitz(_py_i_2d, _u64_1d), onp.ArrayND[Any])
assert_type(toeplitz(range(2), _u8_1d), onp.ArrayND[np.int_])
assert_type(toeplitz(_py_b_1d, _py_i_1d), onp.ArrayND[Any])
assert_type(toeplitz(_f32_1d, _f64_1d), onp.ArrayND[Any])
assert_type(toeplitz(_f64_1d, _f32_1d), onp.ArrayND[np.float64])
assert_type(toeplitz(_f64_2d, _f32_2d), onp.ArrayND[np.float64])
assert_type(toeplitz(_f32_nd, _f64_nd), onp.ArrayND[Any])

assert_type(toeplitz(_py_i_1d, _py_f_1d), onp.ArrayND[Any])
assert_type(toeplitz(_py_f_0d), onp.ArrayND[Any])
assert_type(toeplitz(_f64_1d, _py_f_0d), onp.ArrayND[Any])
assert_type(toeplitz(xp.ones(3)), Array)

# circulant

assert_type(circulant(_py_b_1d), onp.Array2D[np.bool])
assert_type(circulant(_py_b_2d), onp.Array3D[np.bool])
assert_type(circulant(_py_b_3d), onp.ArrayND[np.bool])

assert_type(circulant(_py_i_1d), onp.Array2D[np.int_])
assert_type(circulant(_py_i_2d), onp.Array3D[np.int_])
assert_type(circulant(_py_i_3d), onp.ArrayND[np.int_])

assert_type(circulant(_py_f_1d), onp.Array2D[np.float64])
assert_type(circulant(_py_f_2d), onp.Array3D[np.float64])
assert_type(circulant(_py_f_3d), onp.ArrayND[np.float64])

assert_type(circulant(_py_c_1d), onp.Array2D[np.complex128])
assert_type(circulant(_py_c_2d), onp.Array3D[np.complex128])
assert_type(circulant(_py_c_3d), onp.ArrayND[np.complex128 | Any])
assert_type(circulant(_py_c_1d_tuple), onp.ArrayND[np.complex128 | Any])
assert_type(circulant(_py_f_0d), onp.ArrayND[np.complex128 | Any])

assert_type(circulant(_u8_1d), onp.Array2D[np.uint8])
assert_type(circulant(_u8_2d), onp.Array3D[np.uint8])
assert_type(circulant(_u8_3d), onp.ArrayND[np.uint8])
assert_type(circulant(_u8_nd), onp.ArrayND[np.uint8])

assert_type(circulant(_f32_1d), onp.Array2D[np.float32])
assert_type(circulant(_f32_2d), onp.Array3D[np.float32])
assert_type(circulant(_f32_3d), onp.ArrayND[np.float32])
assert_type(circulant(_f32_nd), onp.ArrayND[np.float32])
assert_type(circulant(xp.ones(3)), Array)

# convolution_matrix

assert_type(convolution_matrix(_py_b_1d, 4), onp.Array2D[np.bool])
assert_type(convolution_matrix(_py_b_2d, 4), onp.Array3D[np.bool])
assert_type(convolution_matrix(_py_b_3d, 4), onp.ArrayND[np.bool])

assert_type(convolution_matrix(_py_i_1d, 4), onp.Array2D[np.int_])
assert_type(convolution_matrix(_py_i_2d, 4), onp.Array3D[np.int_])
assert_type(convolution_matrix(_py_i_3d, 4), onp.ArrayND[np.int_])

assert_type(convolution_matrix(_py_f_1d, 4), onp.Array2D[np.float64])
assert_type(convolution_matrix(_py_f_2d, 4), onp.Array3D[np.float64])
assert_type(convolution_matrix(_py_f_3d, 4), onp.ArrayND[np.float64])

assert_type(convolution_matrix(_py_c_1d, 4), onp.Array2D[np.complex128])
assert_type(convolution_matrix(_py_c_2d, 4), onp.Array3D[np.complex128])
assert_type(convolution_matrix(_py_c_3d, 4), onp.ArrayND[np.complex128 | Any])
assert_type(convolution_matrix(_py_c_1d_tuple, 4), onp.ArrayND[np.complex128 | Any])

assert_type(convolution_matrix(_u8_1d, 4), onp.Array2D[np.uint8])
assert_type(convolution_matrix(_u8_2d, 4), onp.Array3D[np.uint8])
assert_type(convolution_matrix(_u8_3d, 4), onp.ArrayND[np.uint8])
assert_type(convolution_matrix(_u8_nd, 4), onp.ArrayND[np.uint8])

assert_type(convolution_matrix(_f32_1d, 4), onp.Array2D[np.float32])
assert_type(convolution_matrix(_f32_1d, _i64), onp.Array2D[np.float32])
assert_type(convolution_matrix(_f32_2d, 4), onp.Array3D[np.float32])
assert_type(convolution_matrix(_f32_3d, 4), onp.ArrayND[np.float32])
assert_type(convolution_matrix(_f32_nd, 4), onp.ArrayND[np.float32])
assert_type(convolution_matrix(xp.ones(3), 4), Array)

# fiedler

assert_type(fiedler(_py_i_1d), onp.Array2D[np.int_])
assert_type(fiedler(_py_i_2d), onp.Array3D[np.int_])
assert_type(fiedler(_py_i_3d), onp.ArrayND[np.int_])

assert_type(fiedler(_py_f_1d), onp.Array2D[np.float64])
assert_type(fiedler(_py_f_2d), onp.Array3D[np.float64])
assert_type(fiedler(_py_f_3d), onp.ArrayND[np.float64])

assert_type(fiedler(_py_c_1d), onp.Array2D[np.float64])
assert_type(fiedler(_py_c_2d), onp.Array3D[np.float64])
assert_type(fiedler(_py_c_3d), onp.ArrayND[np.float64 | Any])
assert_subtype[onp.Array2D[np.float64]](fiedler(_py_c_1d_tuple))

assert_type(fiedler(_u8_1d), onp.Array2D[np.uint8])
assert_type(fiedler(_u8_2d), onp.Array3D[np.uint8])
assert_type(fiedler(_u8_3d), onp.ArrayND[np.uint8])
assert_type(fiedler(_u8_nd), onp.ArrayND[np.uint8])

assert_type(fiedler(_f32_1d), onp.Array2D[np.float32])
assert_type(fiedler(_f32_2d), onp.Array3D[np.float32])
assert_type(fiedler(_f32_3d), onp.ArrayND[np.float32])
assert_type(fiedler(_f32_nd), onp.ArrayND[np.float32])

assert_type(fiedler(_c128_1d), onp.Array2D[np.float64 | Any])
assert_type(fiedler(_c128_2d), onp.Array3D[np.float64 | Any])
assert_type(fiedler(_c128_nd), onp.ArrayND[np.float64 | Any])

assert_subtype[onp.ArrayND[np.float32]](fiedler(_any_nd))
assert_type(fiedler(xp.ones(3)), Array)

# companion

assert_type(companion(_py_i_1d), onp.Array2D[np.float64])
assert_type(companion(_py_i_2d), onp.Array3D[np.float64])
assert_type(companion(_py_i_3d), onp.ArrayND[np.float64])

assert_type(companion(_py_f_1d), onp.Array2D[np.float64])
assert_type(companion(_py_f_2d), onp.Array3D[np.float64])
assert_type(companion(_py_f_3d), onp.ArrayND[np.float64])

assert_type(companion(_py_c_1d), onp.Array2D[np.complex128])
assert_type(companion(_py_c_2d), onp.Array3D[np.complex128])
assert_type(companion(_py_c_3d), onp.ArrayND[np.complex128])
assert_type(companion(_py_c_1d_tuple), onp.Array2D[np.complex128])

assert_type(companion(_u8_1d), onp.Array2D[np.float64])
assert_type(companion(_u8_2d), onp.Array3D[np.float64])
assert_type(companion(_u8_3d), onp.ArrayND[np.float64])
assert_type(companion(_u8_nd), onp.ArrayND[np.float64])

assert_type(companion(_f32_1d), onp.Array2D[np.float32])
assert_type(companion(_f32_2d), onp.Array3D[np.float32])
assert_type(companion(_f32_3d), onp.ArrayND[np.float32])
assert_type(companion(_f32_nd), onp.ArrayND[np.float32])
assert_type(companion(xp.ones(3)), Array)

# fiedler_companion

assert_type(fiedler_companion(_py_i_1d), onp.Array2D[np.float64])
assert_type(fiedler_companion(_py_i_2d), onp.Array3D[np.float64])
assert_type(fiedler_companion(_py_i_3d), onp.ArrayND[np.float64])

assert_type(fiedler_companion(_py_f_1d), onp.Array2D[np.float64])
assert_type(fiedler_companion(_py_f_2d), onp.Array3D[np.float64])
assert_type(fiedler_companion(_py_f_3d), onp.ArrayND[np.float64])

assert_type(fiedler_companion(_py_c_1d), onp.Array2D[np.complex128])
assert_type(fiedler_companion(_py_c_2d), onp.Array3D[np.complex128])
assert_type(fiedler_companion(_py_c_3d), onp.ArrayND[np.complex128])
assert_type(fiedler_companion(_py_c_1d_tuple), onp.Array2D[np.complex128])

assert_type(fiedler_companion(_u8_1d), onp.Array2D[np.float64])
assert_type(fiedler_companion(_u8_2d), onp.Array3D[np.float64])
assert_type(fiedler_companion(_u8_3d), onp.ArrayND[np.float64])
assert_type(fiedler_companion(_u8_nd), onp.ArrayND[np.float64])

assert_type(fiedler_companion(_f32_1d), onp.Array2D[np.float32])
assert_type(fiedler_companion(_f32_2d), onp.Array3D[np.float32])
assert_type(fiedler_companion(_f32_3d), onp.ArrayND[np.float32])
assert_type(fiedler_companion(_f32_nd), onp.ArrayND[np.float32])
assert_type(fiedler_companion(xp.ones(3)), Array)

# leslie

assert_type(leslie(_py_b_1d, _py_b_1d), onp.Array2D[np.bool])
assert_type(leslie(_py_b_1d, _py_i_1d), onp.Array2D[np.int_])
assert_type(leslie(_py_i_1d, _py_b_1d), onp.Array2D[np.int_])
assert_type(leslie(_py_i_1d, _py_i_1d), onp.Array2D[np.int_])
assert_type(leslie(_py_i_1d, _py_f_1d), onp.Array2D[np.float64])
assert_type(leslie(_py_f_1d, _py_i_1d), onp.Array2D[np.float64])
assert_type(leslie(_py_f_1d, _py_f_1d), onp.Array2D[np.float64])
assert_type(leslie(_py_f_1d, _py_c_1d), onp.Array2D[np.complex128])
assert_type(leslie(_py_c_1d, _py_f_1d), onp.Array2D[np.complex128])
assert_type(leslie(_py_c_1d, _py_c_1d), onp.Array2D[np.complex128])
assert_type(leslie(_u8_1d, _u8_1d), onp.Array2D[np.uint8])
assert_type(leslie(_f32_1d, _f32_1d), onp.Array2D[np.float32])
assert_type(leslie(_u8_1d, _f32_1d), onp.Array2D[Any])
assert_type(leslie(_i64_1d, _u64_1d), onp.Array2D[Any])
assert_type(leslie(_u64_1d, _i64_1d), onp.Array2D[Any])
assert_type(leslie(_f32_2d, _f32_1d), onp.ArrayND[np.float32])
assert_type(leslie(_u8_2d, _f32_1d), onp.ArrayND[Any])
assert_type(leslie(_py_f_2d, _py_i_1d), onp.ArrayND[Any])
assert_subtype[onp.ArrayND[np.float64 | Any]](leslie(_f64_nd, _py_f_1d))
assert_subtype[onp.ArrayND[np.float64 | Any]](leslie(_py_f_1d, _f64_nd))
assert_type(leslie(xp.ones(3), xp.ones(2)), Array)

# block_diag

assert_type(block_diag(), onp.Array2D[np.float64])
assert_type(block_diag(_py_b_1d), onp.Array2D[np.bool])
assert_type(block_diag(_py_i_1d), onp.Array2D[np.int_])
assert_type(block_diag(_py_i_1d, _py_b_1d), onp.Array2D[np.int_])
assert_type(block_diag(_py_f_1d), onp.Array2D[np.float64])
assert_type(block_diag(_py_f_1d, _py_i_1d), onp.Array2D[np.float64])
assert_type(block_diag(_py_c_1d), onp.Array2D[np.complex128])
assert_type(block_diag(_py_c_1d, _py_f_1d), onp.Array2D[np.complex128])
assert_type(block_diag(_u8_1d), onp.Array2D[np.uint8])
assert_type(block_diag(_f32_1d), onp.Array2D[np.float32])
assert_type(block_diag(_py_b_2d), onp.Array2D[np.bool])
assert_type(block_diag(_py_i_2d), onp.Array2D[np.int_])
assert_type(block_diag(_py_i_2d, _py_b_1d), onp.Array2D[np.int_])
assert_type(block_diag(_py_f_2d), onp.Array2D[np.float64])
assert_type(block_diag(_py_f_2d, _py_i_1d), onp.Array2D[np.float64])
assert_type(block_diag(_py_c_2d), onp.Array2D[np.complex128])
assert_type(block_diag(_py_c_2d, _py_f_1d), onp.Array2D[np.complex128])
assert_type(block_diag(_u8_2d), onp.Array2D[np.uint8])
assert_type(block_diag(_f32_2d), onp.Array2D[np.float32])
assert_type(block_diag(_py_f_0d, _py_i_1d, _py_i_2d), onp.Array2D[np.float64])
assert_type(block_diag(_py_i_1d, _py_f_1d), onp.Array2D[np.float64])
assert_type(block_diag(_f32_1d, _f32_2d), onp.Array2D[np.float32])
assert_type(block_diag(_u8_1d, _f64_1d), onp.Array2D[np.float64])
assert_type(block_diag(_f64_1d, _c128_1d), onp.Array2D[np.complex128])
assert_type(block_diag(_u8_1d, _f32_1d), onp.Array2D[np.float64 | Any])
assert_type(block_diag(_i64_1d, _u64_1d), onp.Array2D[np.float64 | Any])
assert_type(block_diag(_bool_1d, 1), onp.Array2D[np.float64 | Any])
assert_type(block_diag(_u8_3d, _u8_2d), onp.ArrayND[np.uint8])
assert_type(block_diag(_f64_3d), onp.ArrayND[np.float64])
assert_type(block_diag(_py_f_3d, _py_f_2d), onp.ArrayND[np.float64 | Any])
assert_type(block_diag(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(block_diag(_f32_nd, _f64_nd), onp.Array2D[np.float64])
assert_type(block_diag(xp.eye(3), xp.ones(3)), Array)

# dft

assert_type(dft(4), onp.Array2D[np.complex128])
assert_type(dft(4, device="cpu"), onp.Array2D[np.complex128])
assert_type(dft(4, xp=xp), Array)

# hadamard

assert_type(hadamard(4), onp.Array2D[np.int_])
assert_type(hadamard(4, int), onp.Array2D[np.int_])
assert_type(hadamard(4, float), onp.Array2D[np.float64])
assert_type(hadamard(4, complex), onp.Array2D[np.complex128])
assert_type(hadamard(4, object), onp.Array2D[np.object_])
assert_type(hadamard(4, np.float16), onp.Array2D[np.float16])
assert_type(hadamard(4, device="cpu"), onp.Array2D[np.int_])
assert_type(hadamard(4, xp=xp), Array)

# hankel

assert_type(hankel(_py_i_1d), onp.Array2D[np.int_])
assert_type(hankel(_py_f_1d), onp.Array2D[np.float64])
assert_type(hankel(_py_c_1d), onp.Array2D[np.complex128])
assert_type(hankel(_f64_1d), onp.Array2D[np.float64])
assert_subtype[onp.ArrayND[np.float64 | Any]](hankel(_f64_nd))
assert_type(hankel(_f64_1d, _f64_1d), onp.Array2D[np.float64])
assert_subtype[onp.ArrayND[np.float64 | Any]](hankel(_f64_1d, _f64_nd))
assert_subtype[onp.ArrayND[np.float64 | Any]](hankel(_f64_nd, _f64_nd))
assert_subtype[onp.ArrayND[np.float32 | Any]](hankel(_f32_nd, _py_f_1d))
assert_subtype[onp.ArrayND[np.float64 | Any]](hankel(_py_f_1d, _f64_nd))
assert_type(hankel(_py_b_1d), onp.Array2D[np.bool_])
assert_type(hankel(_f32_1d), onp.Array2D[np.float32])
assert_type(hankel(_f32_1d, _f32_1d), onp.Array2D[np.float32])
assert_type(hankel(_u8_1d, _f32_1d), onp.Array2D[Any])
assert_type(hankel(_i64_1d, _u64_1d), onp.Array2D[Any])
assert_type(hankel(_u64_1d, _i64_1d), onp.Array2D[Any])
assert_type(hankel(_bool_1d, [1, 0, 1]), onp.Array2D[np.int_])
assert_type(hankel(_f32_1d, _py_f_1d), onp.Array2D[np.float64])
assert_type(hankel(_py_i_2d), onp.ArrayND[np.int_])
assert_type(hankel(_py_i_3d), onp.ArrayND[np.int_])
assert_type(hankel(_py_b_2d), onp.ArrayND[np.bool])
assert_type(hankel(_py_f_2d), onp.ArrayND[np.float64])
assert_type(hankel(_py_c_2d), onp.ArrayND[np.complex128])
assert_type(hankel(_f32_2d), onp.ArrayND[np.float32])
assert_type(hankel(_u8_2d, _f32_2d), onp.ArrayND[Any])
assert_type(hankel(_py_i_2d, _py_f_2d), onp.ArrayND[Any])
assert_subtype[onp.Array2D[np.float64]](hankel(_any_1d))
assert_type(hankel(_f64_1d, _c128_1d), onp.Array2D[np.complex128])
assert_type(hankel(xp.ones(3)), Array)

# helmert

assert_type(helmert(4), onp.Array2D[np.float64])
assert_type(helmert(4, True), onp.Array2D[np.float64])
assert_type(helmert(4, full=True), onp.Array2D[np.float64])
assert_type(helmert(4, device="cpu"), onp.Array2D[np.float64])
assert_type(helmert(4, xp=xp), Array)

# hilbert

assert_type(hilbert(4), onp.Array2D[np.float64])
assert_type(hilbert(4, device="cpu"), onp.Array2D[np.float64])
assert_type(hilbert(4, xp=xp), Array)

# invhilbert

assert_type(invhilbert(4), onp.Array2D[np.float64])
assert_type(invhilbert(4, True), onp.Array2D[np.int64 | np.object_])
assert_type(invhilbert(4, exact=True), onp.Array2D[np.int64 | np.object_])

# pascal

assert_type(pascal(4), onp.Array2D[np.uint64 | np.object_])
assert_type(pascal(4, exact=False), onp.Array2D[np.float64])

# invpascal

assert_type(invpascal(4), onp.Array2D[np.int64 | np.object_])
assert_type(invpascal(4, exact=False), onp.Array2D[np.float64])
