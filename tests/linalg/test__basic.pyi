# type-tests for `linalg/_basic.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import (
    det,
    inv,
    lstsq,
    matmul_toeplitz,
    matrix_balance,
    pinv,
    pinvh,
    solve,
    solve_banded,
    solve_circulant,
    solve_toeplitz,
    solve_triangular,
    solveh_banded,
)

###

_bool_nd: onp.ArrayND[np.bool]

_i8_1d: onp.Array1D[np.int8]
_i8_2d: onp.Array2D[np.int8]
_i8_3d: onp.Array3D[np.int8]
_i8_nd: onp.ArrayND[np.int8]

_i32_1d: onp.Array1D[np.int32]
_i32_2d: onp.Array2D[np.int32]
_i32_3d: onp.Array3D[np.int32]
_i32_nd: onp.ArrayND[np.int32]

_i64: np.int64

_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_3d: onp.Array3D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_f32: np.float32
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]
_f32_1d_mmap: np.memmap[tuple[int], np.dtype[np.float32]]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_4d: onp.ArrayND[np.float64, tuple[int, int, int, int]]
_f64_nd: onp.ArrayND[np.float64]
_f64_2d_list: list[onp.Array2D[np.float64]]
_f_nd: onp.ArrayND[np.float32 | np.float64]
_number_nd: onp.ArrayND[npc.number]

_f80_1d: onp.Array1D[np.float128]
_f80_2d: onp.Array2D[np.float128]
_f80_3d: onp.Array3D[np.float128]
_f80_nd: onp.ArrayND[np.float128]

_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c64_3d: onp.Array3D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64]

_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_c128_3d: onp.Array3D[np.complex128]
_c128_4d: onp.ArrayND[np.complex128, tuple[int, int, int, int]]
_c128_nd: onp.ArrayND[np.complex128]

_c160_1d: onp.Array1D[np.complex256]
_c160_2d: onp.Array2D[np.complex256]
_c160_3d: onp.Array3D[np.complex256]
_c160_nd: onp.ArrayND[np.complex256]

_any_1d: onp.Array1D[Any]
_any_2d: onp.Array2D[Any]
_any_nd: onp.ArrayND[Any]

_py_f: float
_py_c: complex

_py_b_2d: list[list[bool]]
_py_b_3d: list[list[list[bool]]]

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
_py_i_3d: list[list[list[int]]]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]
_py_c_3d: list[list[list[complex]]]

###

###
# solve

assert_type(solve(_i8_2d, _i8_1d), onp.Array1D[np.float64])
assert_type(solve(_i8_2d, _i8_2d), onp.Array2D[np.float64])
assert_type(solve(_i8_2d, _i8_3d), onp.ArrayND[np.float64])
assert_type(solve(_i8_3d, _i8_1d), onp.ArrayND[np.float64])

assert_type(solve(_f16_2d, _f16_1d), onp.Array1D[np.float64 | Any])
assert_type(solve(_f16_2d, _f16_2d), onp.Array2D[np.float64 | Any])
assert_type(solve(_f16_2d, _f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve(_f16_3d, _f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve(_f32_2d, _f32_1d), onp.Array1D[np.float32])
assert_type(solve(_f32_2d, _f32_2d), onp.Array2D[np.float32])
assert_type(solve(_f32_2d, _f32_3d), onp.ArrayND[np.float32])
assert_type(solve(_f32_3d, _f32_1d), onp.ArrayND[np.float32])

assert_type(solve(_f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve(_f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve(_f64_2d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve(_f64_3d, _f64_1d), onp.ArrayND[np.float64])

assert_type(solve(_f80_2d, _f80_1d), onp.Array1D[np.float64])
assert_type(solve(_f80_2d, _f80_2d), onp.Array2D[np.float64])
assert_type(solve(_f80_2d, _f80_3d), onp.ArrayND[np.float64])
assert_type(solve(_f80_3d, _f80_1d), onp.ArrayND[np.float64])

assert_type(solve(_c64_2d, _c64_1d), onp.Array1D[np.complex64])
assert_type(solve(_c64_2d, _c64_2d), onp.Array2D[np.complex64])
assert_type(solve(_c64_2d, _c64_3d), onp.ArrayND[np.complex64])
assert_type(solve(_c64_3d, _c64_1d), onp.ArrayND[np.complex64])

assert_type(solve(_c128_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve(_c128_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve(_c128_2d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve(_c128_3d, _c128_1d), onp.ArrayND[np.complex128])

assert_type(solve(_c160_2d, _c160_1d), onp.Array1D[np.complex128])
assert_type(solve(_c160_2d, _c160_2d), onp.Array2D[np.complex128])
assert_type(solve(_c160_2d, _c160_3d), onp.ArrayND[np.complex128])
assert_type(solve(_c160_3d, _c160_1d), onp.ArrayND[np.complex128])

assert_type(solve(_py_f_2d, _py_f_1d), onp.Array1D[np.float64])
assert_type(solve(_py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(solve(_py_f_2d, _py_f_3d), onp.ArrayND[np.float64])
assert_type(solve(_py_f_3d, _py_f_1d), onp.ArrayND[np.float64])

assert_type(solve(_py_c_2d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(solve(_py_c_2d, _py_c_2d), onp.Array2D[np.complex128])
assert_type(solve(_py_c_2d, _py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve(_py_c_3d, _py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve(_f64_2d, _f64_nd), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.complex128]](solve(_c128_nd, _c128_nd))
assert_type(solve(_f16_2d, _f16_nd), onp.ArrayND[Any])
assert_type(solve(_py_f, _py_f_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve(_py_c, _py_c_1d), onp.ArrayND[Any])

assert_type(solve(_f32_2d, _c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve(_c64_2d, _f32_1d), onp.ArrayND[Any])
assert_type(solve(_f32_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve(_f32_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve(_f32_3d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve(_c64_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve(_c64_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve(_c64_3d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve(_f64_2d, _c64_2d), onp.Array2D[np.complex128 | Any])
assert_type(solve(_f64_3d, _c64_3d), onp.ArrayND[np.complex128 | Any])
assert_type(solve(xp.eye(3), xp.ones(3)), Array)

###
# solve_triangular

assert_type(solve_triangular(_i8_2d, _i8_1d), onp.ArrayND[np.float32])
assert_type(solve_triangular(_i8_2d, _i8_2d), onp.ArrayND[np.float32])
assert_type(solve_triangular(_i8_2d, _i8_3d), onp.ArrayND[np.float32])
assert_type(solve_triangular(_i8_3d, _i8_1d), onp.ArrayND[np.float32])

assert_type(solve_triangular(_f16_2d, _f16_1d), onp.ArrayND[np.float32])
assert_type(solve_triangular(_f16_2d, _f16_2d), onp.ArrayND[np.float32])
assert_type(solve_triangular(_f16_2d, _f16_3d), onp.ArrayND[np.float32])
assert_type(solve_triangular(_f16_3d, _f16_1d), onp.ArrayND[np.float32])

assert_type(solve_triangular(_f32_2d, _f32_1d), onp.Array1D[np.float32])
assert_type(solve_triangular(_f32_2d, _f32_2d), onp.Array2D[np.float32])
assert_type(solve_triangular(_f32_2d, _f32_3d), onp.ArrayND[np.float32])
assert_type(solve_triangular(_f32_3d, _f32_1d), onp.ArrayND[np.float32])

assert_type(solve_triangular(_f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(_f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(_f64_2d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(_f64_3d, _f64_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(_f80_2d, _f80_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(_f80_2d, _f80_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(_f80_2d, _f80_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(_f80_3d, _f80_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(_c64_2d, _c64_1d), onp.Array1D[np.complex64])
assert_type(solve_triangular(_c64_2d, _c64_2d), onp.Array2D[np.complex64])
assert_type(solve_triangular(_c64_2d, _c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_triangular(_c64_3d, _c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_triangular(_c128_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve_triangular(_c128_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve_triangular(_c128_2d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_triangular(_c128_3d, _c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_triangular(_c160_2d, _c160_1d), onp.Array1D[np.complex128])
assert_type(solve_triangular(_c160_2d, _c160_2d), onp.Array2D[np.complex128])
assert_type(solve_triangular(_c160_2d, _c160_3d), onp.ArrayND[np.complex128])
assert_type(solve_triangular(_c160_3d, _c160_1d), onp.ArrayND[np.complex128])

assert_type(solve_triangular(_py_f_2d, _py_f_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(_py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(_py_f_2d, _py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(_py_f_3d, _py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(_py_c_2d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(solve_triangular(_py_c_2d, _py_c_2d), onp.Array2D[np.complex128])
assert_type(solve_triangular(_py_c_2d, _py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_triangular(_py_c_3d, _py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_triangular(_i8_2d, _i32_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(_i8_2d, _i32_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(_i8_2d, _i32_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(_i8_3d, _i32_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(_f64_2d, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_triangular(_f16_2d, _f16_nd), onp.ArrayND[Any])

assert_type(solve_triangular(_f32_2d, _c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_triangular(_c64_2d, _f32_1d), onp.ArrayND[Any])
assert_type(solve_triangular(_c64_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve_triangular(_c64_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve_triangular(_c64_3d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_triangular(_f64_2d, _c64_2d), onp.Array2D[np.complex128 | Any])
assert_type(solve_triangular(_f64_3d, _c64_3d), onp.ArrayND[np.complex128 | Any])
assert_type(solve_triangular(xp.eye(3), xp.ones(3)), Array)

###
# solve_banded  (equivalent overload structure to `solveh_banded`)

assert_type(solve_banded((1, 2), _i8_2d, _i8_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), _i8_2d, _i8_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), _i8_2d, _i8_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), _i8_3d, _i8_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), _f16_2d, _f16_1d), onp.Array1D[np.float64 | Any])
assert_type(solve_banded((1, 2), _f16_2d, _f16_2d), onp.Array2D[np.float64 | Any])
assert_type(solve_banded((1, 2), _f16_2d, _f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_banded((1, 2), _f16_3d, _f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_banded((1, 2), _f32_2d, _f32_1d), onp.Array1D[np.float32])
assert_type(solve_banded((1, 2), _f32_2d, _f32_2d), onp.Array2D[np.float32])
assert_type(solve_banded((1, 2), _f32_2d, _f32_3d), onp.ArrayND[np.float32])
assert_type(solve_banded((1, 2), _f32_3d, _f32_1d), onp.ArrayND[np.float32])

assert_type(solve_banded((1, 2), _f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), _f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), _f64_2d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), _f64_3d, _f64_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), _f80_2d, _f80_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), _f80_2d, _f80_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), _f80_2d, _f80_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), _f80_3d, _f80_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), _c64_2d, _c64_1d), onp.Array1D[np.complex64])
assert_type(solve_banded((1, 2), _c64_2d, _c64_2d), onp.Array2D[np.complex64])
assert_type(solve_banded((1, 2), _c64_2d, _c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_banded((1, 2), _c64_3d, _c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_banded((1, 2), _c128_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve_banded((1, 2), _c128_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve_banded((1, 2), _c128_2d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_banded((1, 2), _c128_3d, _c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_banded((1, 2), _c160_2d, _c160_1d), onp.Array1D[np.complex128])
assert_type(solve_banded((1, 2), _c160_2d, _c160_2d), onp.Array2D[np.complex128])
assert_type(solve_banded((1, 2), _c160_2d, _c160_3d), onp.ArrayND[np.complex128])
assert_type(solve_banded((1, 2), _c160_3d, _c160_1d), onp.ArrayND[np.complex128])

assert_type(solve_banded((1, 2), _py_f_2d, _py_f_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), _py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), _py_f_2d, _py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), _py_f_3d, _py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), _py_c_2d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(solve_banded((1, 2), _py_c_2d, _py_c_2d), onp.Array2D[np.complex128])
assert_type(solve_banded((1, 2), _py_c_2d, _py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_banded((1, 2), _py_c_3d, _py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_banded((1, 2), _f64_2d, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), _f16_2d, _f16_nd), onp.ArrayND[Any])

assert_type(solve_banded((_i64, _i64), _f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve_banded((_py_i_1d, _i32_1d), _f64_2d, _f64_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), _f32_2d, _c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_banded((1, 2), _c64_2d, _f32_1d), onp.ArrayND[Any])
assert_type(solve_banded((1, 2), _f32_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), _f32_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), _f32_3d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), _c64_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve_banded((1, 2), _c64_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve_banded((1, 2), _c64_3d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_banded((1, 2), _f64_2d, _c64_2d), onp.Array2D[np.complex128 | Any])
assert_type(solve_banded((1, 2), _f64_3d, _c64_3d), onp.ArrayND[np.complex128 | Any])
assert_type(solve_banded((0, 0), xp.ones((1, 3)), xp.ones(3)), Array)

###
# solve_toeplitz

assert_type(solve_toeplitz(_i8_1d, _i8_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(_i8_1d, _i8_2d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(_i8_1d, _i8_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(_i8_2d, _i8_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_toeplitz(_f16_1d, _f16_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(_f16_1d, _f16_2d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(_f16_1d, _f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(_f16_2d, _f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_toeplitz(_f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(solve_toeplitz(_f32_1d, _f32_2d), onp.ArrayND[np.float32])
assert_type(solve_toeplitz(_f32_1d, _f32_3d), onp.ArrayND[np.float32])
assert_type(solve_toeplitz(_f32_2d, _f32_1d), onp.ArrayND[np.float32])

assert_type(solve_toeplitz(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve_toeplitz(_f64_1d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve_toeplitz(_f64_1d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(_f64_2d, _f64_1d), onp.ArrayND[np.float64])

assert_type(solve_toeplitz(_f80_1d, _f80_1d), onp.Array1D[np.float64])
assert_type(solve_toeplitz(_f80_1d, _f80_2d), onp.Array2D[np.float64])
assert_type(solve_toeplitz(_f80_1d, _f80_3d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(_f80_2d, _f80_1d), onp.ArrayND[np.float64])

assert_type(solve_toeplitz(_c64_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(_c64_1d, _c64_2d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(_c64_1d, _c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(_c64_2d, _c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_toeplitz(_c128_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_c128_1d, _c128_2d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_c128_1d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_c128_2d, _c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_toeplitz(_c160_1d, _c160_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_c160_1d, _c160_2d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_c160_1d, _c160_3d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_c160_2d, _c160_1d), onp.ArrayND[np.complex128])

assert_type(solve_toeplitz(_py_f_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(solve_toeplitz(_py_f_1d, _py_f_2d), onp.Array2D[np.float64])
assert_type(solve_toeplitz(_py_f_1d, _py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(_py_f_2d, _py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_toeplitz(_py_c_1d, _py_c_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_py_c_1d, _py_c_2d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_py_c_1d, _py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_py_c_2d, _py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_toeplitz(_f64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(_f32_1d, _f64_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(_f32_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(_c64_1d, _f32_1d), onp.ArrayND[np.complex128 | Any])
assert_type(solve_toeplitz(_f64_nd, _f64_1d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(_f64_1d, _f64_nd), onp.ArrayND[np.float64])
assert_subtype[onp.Array2D[np.float32]](solve_toeplitz(_any_1d, _any_2d))
assert_type(solve_toeplitz((xp.ones(1), xp.ones(1)), xp.ones(1)), Array)

###
# solve_circulant

assert_type(solve_circulant(_i8_1d, _i8_1d), onp.Array1D[np.float64])
assert_type(solve_circulant(_i8_1d, _i8_2d), onp.Array2D[np.float64])
assert_type(solve_circulant(_i8_1d, _i8_3d), onp.ArrayND[np.float64])
assert_type(solve_circulant(_i8_2d, _i8_1d), onp.ArrayND[np.float64])

assert_type(solve_circulant(_f16_1d, _f16_1d), onp.Array1D[np.float64 | Any])
assert_type(solve_circulant(_f16_1d, _f16_2d), onp.Array2D[np.float64 | Any])
assert_type(solve_circulant(_f16_1d, _f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_circulant(_f16_2d, _f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_circulant(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(solve_circulant(_f32_1d, _f32_1d, "lstsq", tol=_f32), onp.Array1D[np.float32])
assert_type(solve_circulant(_f32_1d, _f32_2d), onp.Array2D[np.float32])
assert_type(solve_circulant(_f32_1d, _f32_3d), onp.ArrayND[np.float32])
assert_type(solve_circulant(_f32_2d, _f32_1d), onp.ArrayND[np.float32])
assert_type(solve_circulant(_f32_1d_mmap, _f32_3d), onp.ArrayND[np.float32])

assert_type(solve_circulant(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve_circulant(_f64_1d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve_circulant(_f64_1d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve_circulant(_f64_2d, _f64_1d), onp.ArrayND[np.float64])

assert_type(solve_circulant(_f80_1d, _f80_1d), onp.Array1D[np.float64 | Any])
assert_type(solve_circulant(_f80_1d, _f80_2d), onp.Array2D[np.float64 | Any])
assert_type(solve_circulant(_f80_1d, _f80_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_circulant(_f80_2d, _f80_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_circulant(_c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(solve_circulant(_c64_1d, _c64_2d), onp.Array2D[np.complex64])
assert_type(solve_circulant(_c64_1d, _c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_circulant(_c64_2d, _c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_circulant(_c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve_circulant(_c128_1d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve_circulant(_c128_1d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_circulant(_c128_2d, _c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_circulant(_c160_1d, _c160_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_circulant(_c160_1d, _c160_2d), onp.Array2D[np.complex128 | Any])
assert_type(solve_circulant(_c160_1d, _c160_3d), onp.ArrayND[np.complex128 | Any])
assert_type(solve_circulant(_c160_2d, _c160_1d), onp.ArrayND[np.complex128 | Any])

assert_type(solve_circulant(_py_f_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(solve_circulant(_py_f_1d, _py_f_2d), onp.Array2D[np.float64])
assert_type(solve_circulant(_py_f_1d, _py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_circulant(_py_f_2d, _py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_circulant(_py_c_1d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(solve_circulant(_py_c_1d, _py_c_2d), onp.Array2D[np.complex128])
assert_type(solve_circulant(_py_c_1d, _py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_circulant(_py_c_2d, _py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_circulant(_f32_1d, _c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_circulant(_c64_1d, _f32_1d), onp.ArrayND[Any])
assert_type(solve_circulant(_f32_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(solve_circulant(_f32_1d, _f64_2d), onp.Array2D[np.float64])
assert_type(solve_circulant(_f32_1d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solve_circulant(_c64_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solve_circulant(_c64_1d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solve_circulant(_c64_1d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_circulant(xp.asarray([2.0, 1.0]), xp.ones(2)), Array)

###
# inv

assert_subtype[onp.Array2D[np.float32]](inv(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](inv(_f64_2d))
assert_subtype[onp.Array2D[np.complex64]](inv(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](inv(_c128_2d))
assert_subtype[onp.Array2D[np.float64]](inv(_f64_2d, assume_a="pos"))

assert_type(inv(_py_b_2d), onp.Array2D[np.float32])
assert_type(inv(_py_i_2d), onp.Array2D[np.float64])
assert_type(inv(_py_f_2d), onp.Array2D[np.float64])
assert_type(inv(_py_c_2d), onp.Array2D[np.complex128])
assert_type(inv([[1.0, 2.0], [3.0, 4.0]]), onp.Array2D[np.float64])
assert_type(inv([[True, 0.5], [0.5, 1.0]]), onp.Array2D[np.float64])
assert_type(inv([[2, 1j], [-1j, 2]]), onp.Array2D[np.complex128])

assert_subtype[onp.Array3D[np.float32]](inv(_f32_3d))
assert_subtype[onp.Array3D[np.float64]](inv(_f64_3d))
assert_subtype[onp.Array3D[np.complex64]](inv(_c64_3d))
assert_subtype[onp.Array3D[np.complex128]](inv(_c128_3d))

assert_type(inv(_py_b_3d), onp.Array3D[np.float32])
assert_type(inv(_py_i_3d), onp.Array3D[np.float64])
assert_type(inv(_py_f_3d), onp.Array3D[np.float64])
assert_type(inv(_py_c_3d), onp.Array3D[np.complex128])

assert_subtype[onp.ArrayND[np.float32]](inv(_bool_nd))
assert_subtype[onp.ArrayND[np.float32]](inv(_i8_nd))
assert_subtype[onp.ArrayND[np.float32]](inv(_f16_nd))
assert_subtype[onp.ArrayND[np.float32]](inv(_f32_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(_i32_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(_f64_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(_f80_nd))
assert_subtype[onp.ArrayND[np.complex64]](inv(_c64_nd))
assert_subtype[onp.ArrayND[np.complex128]](inv(_c128_nd))
assert_subtype[onp.ArrayND[np.complex128]](inv(_c160_nd))

assert_subtype[onp.ArrayND[np.float64]](inv(_any_nd))
assert_subtype[onp.ArrayND[np.float64 | Any]](inv(_f_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(_number_nd))

assert_type(inv(_f64_2d_list), onp.ArrayND[np.float64 | Any])
assert_type(inv(xp.eye(3)), Array)

###
# det

assert_type(det(_f32_2d), np.float64)
assert_type(det(_f64_2d), np.float64)
assert_type(det(_c64_2d), np.complex128)
assert_type(det(_c128_2d), np.complex128)

assert_type(det(_py_b_2d), np.float64)
assert_type(det(_py_i_2d), np.float64)
assert_type(det(_py_f_2d), np.float64)
assert_type(det(_py_c_2d), np.complex128)

assert_type(det(_f32_3d), onp.Array1D[np.float64])
assert_type(det(_f64_3d), onp.Array1D[np.float64])
assert_type(det(_c64_3d), onp.Array1D[np.complex128])
assert_type(det(_c128_3d), onp.Array1D[np.complex128])

assert_type(det(_py_b_3d), onp.Array1D[np.float64])
assert_type(det(_py_i_3d), onp.Array1D[np.float64])
assert_type(det(_py_f_3d), onp.Array1D[np.float64])
assert_type(det(_py_c_3d), onp.Array1D[np.complex128])

assert_type(det(_f64_4d), onp.ArrayND[np.float64] | Any)
assert_type(det(_c128_4d), onp.ArrayND[np.complex128] | Any)
assert_type(det(xp.eye(3)), Array)

###
# lstsq

assert_type(lstsq(_py_i_2d, _py_i_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(lstsq(_py_f_2d, _py_f_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(
    lstsq(_py_c_2d, _py_c_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(lstsq(_f16_2d, _f16_1d), tuple[onp.Array1D[np.float32], onp.ArrayND[np.float32], np.int64, onp.Array1D[np.float32]])
assert_type(lstsq(_f32_2d, _f32_1d), tuple[onp.Array1D[np.float32], onp.ArrayND[np.float32], np.int64, onp.Array1D[np.float32]])
assert_type(
    lstsq(_f32_2d, _f32_1d, cond=_f32), tuple[onp.Array1D[np.float32], onp.ArrayND[np.float32], np.int64, onp.Array1D[np.float32]]
)
assert_type(lstsq(_f64_2d, _f64_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(lstsq(_f80_2d, _f80_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(
    lstsq(_c64_2d, _c64_1d), tuple[onp.Array1D[np.complex64], onp.ArrayND[np.complex64], np.int64, onp.Array1D[np.float32]]
)
assert_type(
    lstsq(_c128_2d, _c128_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(
    lstsq(_c160_2d, _c160_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(
    lstsq(_c160_2d, _f64_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(
    lstsq(_f64_2d, _c160_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)

assert_type(lstsq(_f32_2d, _f32_2d), tuple[onp.Array2D[np.float32], onp.Array1D[np.float32], np.int64, onp.Array1D[np.float32]])
assert_type(lstsq(_f64_2d, _f64_2d), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(
    lstsq(_c64_2d, _c64_2d), tuple[onp.Array2D[np.complex64], onp.Array1D[np.complex64], np.int64, onp.Array1D[np.float32]]
)
assert_type(
    lstsq(_c128_2d, _c128_2d), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128], np.int64, onp.Array1D[np.float64]]
)

assert_type(
    lstsq(_f64_2d, _f64_3d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(_c128_2d, _c128_3d),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, onp.ArrayND[np.float64]],
)

assert_type(
    lstsq(_f64_3d, _f64_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(_f64_3d, _f64_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(_c128_3d, _c128_1d),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, onp.ArrayND[np.float64]],
)
assert_type(
    lstsq(_py_f_3d, _py_f_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(_py_c_3d, _py_c_1d),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, onp.ArrayND[np.float64]],
)

assert_type(
    lstsq(_py_i_2d, _py_i_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(_py_f_2d, _py_f_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(_py_c_2d, _py_c_1d, lapack_driver="gelsy"),
    tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.int64, None],
)
assert_type(
    lstsq(_f16_2d, _f16_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float32], onp.Array1D[np.float32], np.int64, None]
)
assert_type(
    lstsq(_f32_2d, _f32_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float32], onp.Array1D[np.float32], np.int64, None]
)
assert_type(
    lstsq(_f64_2d, _f64_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(_f80_2d, _f80_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(_c64_2d, _c64_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.complex64], onp.Array1D[np.complex64], np.int64, None]
)
assert_type(
    lstsq(_c128_2d, _c128_1d, lapack_driver="gelsy"),
    tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.int64, None],
)
assert_type(
    lstsq(_c160_2d, _c160_1d, lapack_driver="gelsy"),
    tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.int64, None],
)
assert_type(
    lstsq(_f64_2d, _f64_2d, lapack_driver="gelsy"), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(_f64_2d, _f64_3d, lapack_driver="gelsy"), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, None]
)

assert_type(
    lstsq(_f64_2d, _f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(_f64_2d, _f64_nd, lapack_driver="gelsy"), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, None]
)
assert_type(
    lstsq(_c128_2d, _c128_nd), tuple[onp.ArrayND[Any], onp.ArrayND[Any], np.int64 | Any, onp.ArrayND[np.float64 | Any] | Any]
)
assert_type(lstsq(_f32_2d, _f64_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(
    lstsq(_f32_2d, _f64_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(lstsq(_f32_2d, _f64_2d), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(
    lstsq(_f32_2d, _f64_2d, lapack_driver="gelsy"), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(_f32_2d, _f64_3d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(_f32_2d, _f64_3d, lapack_driver="gelsy"), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, None]
)
assert_type(
    lstsq(_f32_2d, _f32_2d, lapack_driver="gelsy"), tuple[onp.Array2D[np.float32], onp.Array1D[np.float32], np.int64, None]
)
assert_type(
    lstsq(_f32_2d, _f32_3d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], np.int64 | Any, onp.ArrayND[np.float32]]
)
assert_type(
    lstsq(_f32_2d, _f32_3d, lapack_driver="gelsy"), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], np.int64 | Any, None]
)
assert_type(
    lstsq(_c128_2d, _c128_2d, lapack_driver="gelsy"),
    tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128], np.int64, None],
)
assert_type(
    lstsq(_c128_2d, _c128_3d, lapack_driver="gelsy"),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, None],
)
assert_type(
    lstsq(_c64_2d, _c128_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.int64, None]
)
assert_type(
    lstsq(_c64_2d, _c128_2d), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(
    lstsq(_c64_2d, _c128_2d, lapack_driver="gelsy"), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128], np.int64, None]
)
assert_type(
    lstsq(_c64_2d, _c128_3d),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, onp.ArrayND[np.float64]],
)
assert_type(
    lstsq(_c64_2d, _c128_3d, lapack_driver="gelsy"),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, None],
)
assert_type(
    lstsq(_c64_2d, _c64_2d, lapack_driver="gelsy"), tuple[onp.Array2D[np.complex64], onp.Array1D[np.complex64], np.int64, None]
)
assert_type(
    lstsq(_c64_2d, _c64_3d), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64], np.int64 | Any, onp.ArrayND[np.float32]]
)
assert_type(
    lstsq(_c64_2d, _c64_3d, lapack_driver="gelsy"),
    tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64], np.int64 | Any, None],
)
assert_type(
    lstsq(_c64_2d, _f64_2d), tuple[onp.ArrayND[Any], onp.ArrayND[Any], np.int64 | Any, onp.ArrayND[np.float64 | Any] | Any]
)
assert_type(lstsq(xp.eye(3), xp.ones(3)), tuple[Array, Array, Array, Array])
assert_type(lstsq(xp.eye(3), xp.ones(3), lapack_driver="gelsy"), tuple[Array, Array, Array, None])

###
# solveh_banded

assert_type(solveh_banded(_i8_2d, _i8_1d), onp.ArrayND[np.float32])
assert_type(solveh_banded(_i8_2d, _i8_2d), onp.ArrayND[np.float32])
assert_type(solveh_banded(_i8_2d, _i8_3d), onp.ArrayND[np.float32])
assert_type(solveh_banded(_i8_3d, _i8_1d), onp.ArrayND[np.float32])

assert_type(solveh_banded(_f16_2d, _f16_1d), onp.ArrayND[np.float32])
assert_type(solveh_banded(_f16_2d, _f16_2d), onp.ArrayND[np.float32])
assert_type(solveh_banded(_f16_2d, _f16_3d), onp.ArrayND[np.float32])
assert_type(solveh_banded(_f16_3d, _f16_1d), onp.ArrayND[np.float32])

assert_type(solveh_banded(_f32_2d, _f32_1d), onp.Array1D[np.float32])
assert_type(solveh_banded(_f32_2d, _f32_2d), onp.Array2D[np.float32])
assert_type(solveh_banded(_f32_2d, _f32_3d), onp.ArrayND[np.float32])
assert_type(solveh_banded(_f32_3d, _f32_1d), onp.ArrayND[np.float32])

assert_type(solveh_banded(_f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(_f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(_f64_2d, _f64_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(_f64_3d, _f64_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(_f80_2d, _f80_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(_f80_2d, _f80_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(_f80_2d, _f80_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(_f80_3d, _f80_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(_c64_2d, _c64_1d), onp.Array1D[np.complex64])
assert_type(solveh_banded(_c64_2d, _c64_2d), onp.Array2D[np.complex64])
assert_type(solveh_banded(_c64_2d, _c64_3d), onp.ArrayND[np.complex64])
assert_type(solveh_banded(_c64_3d, _c64_1d), onp.ArrayND[np.complex64])

assert_type(solveh_banded(_c128_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solveh_banded(_c128_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solveh_banded(_c128_2d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solveh_banded(_c128_3d, _c128_1d), onp.ArrayND[np.complex128])

assert_type(solveh_banded(_c160_2d, _c160_1d), onp.Array1D[np.complex128])
assert_type(solveh_banded(_c160_2d, _c160_2d), onp.Array2D[np.complex128])
assert_type(solveh_banded(_c160_2d, _c160_3d), onp.ArrayND[np.complex128])
assert_type(solveh_banded(_c160_3d, _c160_1d), onp.ArrayND[np.complex128])

assert_type(solveh_banded(_py_f_2d, _py_f_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(_py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(_py_f_2d, _py_f_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(_py_f_3d, _py_f_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(_py_c_2d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(solveh_banded(_py_c_2d, _py_c_2d), onp.Array2D[np.complex128])
assert_type(solveh_banded(_py_c_2d, _py_c_3d), onp.ArrayND[np.complex128])
assert_type(solveh_banded(_py_c_3d, _py_c_1d), onp.ArrayND[np.complex128])

assert_type(solveh_banded(_i8_2d, _i32_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(_i8_2d, _i32_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(_i8_2d, _i32_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(_i8_3d, _i32_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(_f64_2d, _f64_nd), onp.ArrayND[np.float64])
assert_type(solveh_banded(_f16_2d, _f16_nd), onp.ArrayND[Any])

assert_type(solveh_banded(_f32_2d, _c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solveh_banded(_c64_2d, _f32_1d), onp.ArrayND[Any])
assert_type(solveh_banded(_c64_2d, _c128_1d), onp.Array1D[np.complex128])
assert_type(solveh_banded(_c64_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(solveh_banded(_c64_3d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(solveh_banded(_f64_2d, _c64_2d), onp.Array2D[np.complex128 | Any])
assert_type(solveh_banded(_f64_3d, _c64_3d), onp.ArrayND[np.complex128 | Any])
assert_type(solveh_banded(xp.ones((1, 3)), xp.ones(3)), Array)

###
# pinv

assert_type(pinv(_py_f_2d), onp.Array2D[np.float64])
assert_type(pinv(_py_c_2d), onp.Array2D[np.complex128])
assert_type(pinv(_i8_2d), onp.Array2D[np.float32])
assert_type(pinv(_i32_2d), onp.Array2D[np.float64])
assert_type(pinv(_f16_2d), onp.Array2D[np.float32])
assert_type(pinv(_f32_2d), onp.Array2D[np.float32])
assert_type(pinv(_f64_2d), onp.Array2D[np.float64])
assert_type(pinv(_f80_2d), onp.Array2D[np.float64])
assert_type(pinv(_c64_2d), onp.Array2D[np.complex64])
assert_type(pinv(_c128_2d), onp.Array2D[np.complex128])
assert_type(pinv(_c160_2d), onp.Array2D[np.complex128])

assert_type(pinv(_py_f_3d), onp.Array3D[np.float64])
assert_type(pinv(_py_c_3d), onp.Array3D[np.complex128])
assert_type(pinv(_i8_3d), onp.Array3D[np.float32])
assert_type(pinv(_i32_3d), onp.Array3D[np.float64])
assert_type(pinv(_f16_3d), onp.Array3D[np.float32])
assert_type(pinv(_f32_3d), onp.Array3D[np.float32])
assert_type(pinv(_f64_3d), onp.Array3D[np.float64])
assert_type(pinv(_f80_3d), onp.Array3D[np.float64])
assert_type(pinv(_c64_3d), onp.Array3D[np.complex64])
assert_type(pinv(_c128_3d), onp.Array3D[np.complex128])
assert_type(pinv(_c160_3d), onp.Array3D[np.complex128])

assert_type(pinv(_i8_nd), onp.ArrayND[np.float32])
assert_type(pinv(_i32_nd), onp.ArrayND[np.float64])
assert_type(pinv(_f16_nd), onp.ArrayND[np.float32])
assert_type(pinv(_f32_nd), onp.ArrayND[np.float32])
assert_type(pinv(_f64_nd), onp.ArrayND[np.float64])
assert_type(pinv(_f80_nd), onp.ArrayND[np.float64])
assert_type(pinv(_c64_nd), onp.ArrayND[np.complex64])
assert_type(pinv(_c128_nd), onp.ArrayND[np.complex128])
assert_type(pinv(_c160_nd), onp.ArrayND[np.complex128])

assert_type(pinv(_py_f_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(_py_c_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinv(_i8_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinv(_i32_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(_f16_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinv(_f32_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinv(_f64_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(_f80_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(_c64_2d, return_rank=True), tuple[onp.Array2D[np.complex64], np.int_])
assert_type(pinv(_c128_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinv(_c160_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])

assert_type(pinv(_py_f_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(_py_c_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinv(_i8_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinv(_i32_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(_f16_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinv(_f32_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinv(_f64_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(_f80_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(_c64_3d, return_rank=True), tuple[onp.Array3D[np.complex64], onp.Array1D[np.int_]])
assert_type(pinv(_c128_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinv(_c160_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])

# https://github.com/facebook/pyrefly/issues/4910
assert_type(pinv(_i8_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_i32_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_f16_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_f32_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_f64_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_f80_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_c64_nd, return_rank=True), tuple[onp.ArrayND[np.complex64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_c128_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(_c160_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(xp.eye(3)), Array)
assert_type(pinv(xp.eye(3), return_rank=True), tuple[Array, Array])

###
# pinvh

assert_type(pinvh(_py_f_2d), onp.Array2D[np.float64])
assert_type(pinvh(_py_c_2d), onp.Array2D[np.complex128])
assert_type(pinvh(_i8_2d), onp.Array2D[np.float32])
assert_type(pinvh(_i32_2d), onp.Array2D[np.float64])
assert_type(pinvh(_f16_2d), onp.Array2D[np.float32])
assert_type(pinvh(_f32_2d), onp.Array2D[np.float32])
assert_type(pinvh(_f64_2d), onp.Array2D[np.float64])
assert_type(pinvh(_f80_2d), onp.Array2D[np.float64])
assert_type(pinvh(_c64_2d), onp.Array2D[np.complex64])
assert_type(pinvh(_c128_2d), onp.Array2D[np.complex128])
assert_type(pinvh(_c160_2d), onp.Array2D[np.complex128])

assert_type(pinvh(_py_f_3d), onp.Array3D[np.float64])
assert_type(pinvh(_py_c_3d), onp.Array3D[np.complex128])
assert_type(pinvh(_i8_3d), onp.Array3D[np.float32])
assert_type(pinvh(_i32_3d), onp.Array3D[np.float64])
assert_type(pinvh(_f16_3d), onp.Array3D[np.float32])
assert_type(pinvh(_f32_3d), onp.Array3D[np.float32])
assert_type(pinvh(_f64_3d), onp.Array3D[np.float64])
assert_type(pinvh(_f80_3d), onp.Array3D[np.float64])
assert_type(pinvh(_c64_3d), onp.Array3D[np.complex64])
assert_type(pinvh(_c128_3d), onp.Array3D[np.complex128])
assert_type(pinvh(_c160_3d), onp.Array3D[np.complex128])

assert_type(pinvh(_i8_nd), onp.ArrayND[np.float32])
assert_type(pinvh(_i32_nd), onp.ArrayND[np.float64])
assert_type(pinvh(_f16_nd), onp.ArrayND[np.float32])
assert_type(pinvh(_f32_nd), onp.ArrayND[np.float32])
assert_type(pinvh(_f64_nd), onp.ArrayND[np.float64])
assert_type(pinvh(_f80_nd), onp.ArrayND[np.float64])
assert_type(pinvh(_c64_nd), onp.ArrayND[np.complex64])
assert_type(pinvh(_c128_nd), onp.ArrayND[np.complex128])
assert_type(pinvh(_c160_nd), onp.ArrayND[np.complex128])

assert_type(pinvh(_py_f_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(_py_c_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinvh(_i8_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinvh(_i32_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(_f16_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinvh(_f32_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinvh(_f64_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(_f80_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(_c64_2d, return_rank=True), tuple[onp.Array2D[np.complex64], np.int_])
assert_type(pinvh(_c128_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinvh(_c160_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])

assert_type(pinvh(_py_f_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(_py_c_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinvh(_i8_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinvh(_i32_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(_f16_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinvh(_f32_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinvh(_f64_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(_f80_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(_c64_3d, return_rank=True), tuple[onp.Array3D[np.complex64], onp.Array1D[np.int_]])
assert_type(pinvh(_c128_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinvh(_c160_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])

# https://github.com/facebook/pyrefly/issues/4910
assert_type(pinvh(_i8_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_i32_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_f16_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_f32_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_f64_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_f80_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_c64_nd, return_rank=True), tuple[onp.ArrayND[np.complex64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_c128_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(_c160_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(xp.eye(3)), Array)
assert_type(pinvh(xp.eye(3), return_rank=True), tuple[Array, Array])

###
# matrix_balance

assert_type(matrix_balance(_py_f_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(matrix_balance(_py_c_2d), tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128]])
assert_type(matrix_balance(_i8_2d), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32]])
assert_type(matrix_balance(_i32_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(matrix_balance(_f32_2d), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32]])
assert_type(matrix_balance(_f64_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(matrix_balance(_c64_2d), tuple[onp.Array2D[np.complex64], onp.Array2D[np.complex64]])
assert_type(matrix_balance(_c128_2d), tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128]])

assert_type(matrix_balance(_py_f_3d), tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]])
assert_type(matrix_balance(_py_c_3d), tuple[onp.Array3D[np.complex128], onp.Array3D[np.complex128]])
assert_type(matrix_balance(_i8_3d), tuple[onp.Array3D[np.float32], onp.Array3D[np.float32]])
assert_type(matrix_balance(_i32_3d), tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]])
assert_type(matrix_balance(_f32_3d), tuple[onp.Array3D[np.float32], onp.Array3D[np.float32]])
assert_type(matrix_balance(_f64_3d), tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]])
assert_type(matrix_balance(_c64_3d), tuple[onp.Array3D[np.complex64], onp.Array3D[np.complex64]])
assert_type(matrix_balance(_c128_3d), tuple[onp.Array3D[np.complex128], onp.Array3D[np.complex128]])

assert_type(matrix_balance(_i8_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(matrix_balance(_i32_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(matrix_balance(_f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(matrix_balance(_f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(matrix_balance(_c64_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(matrix_balance(_c128_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])

type _ScalePerm1D[ScalarT: np.generic] = tuple[onp.Array1D[ScalarT], onp.Array1D[np.int32]]
type _ScalePermND[ScalarT: np.generic] = tuple[onp.ArrayND[ScalarT], onp.ArrayND[np.int32]]
assert_type(matrix_balance(_py_f_2d, separate=True), tuple[onp.Array2D[np.float64], _ScalePerm1D[np.float64]])
assert_type(matrix_balance(_py_c_2d, separate=True), tuple[onp.Array2D[np.complex128], _ScalePerm1D[np.complex128]])
assert_type(matrix_balance(_i8_2d, separate=True), tuple[onp.Array2D[np.float32], _ScalePerm1D[np.float32]])
assert_type(matrix_balance(_i32_2d, separate=True), tuple[onp.Array2D[np.float64], _ScalePerm1D[np.float64]])
assert_type(matrix_balance(_f32_2d, separate=True), tuple[onp.Array2D[np.float32], _ScalePerm1D[np.float32]])
assert_type(matrix_balance(_f64_2d, separate=True), tuple[onp.Array2D[np.float64], _ScalePerm1D[np.float64]])
assert_type(matrix_balance(_c64_2d, separate=True), tuple[onp.Array2D[np.complex64], _ScalePerm1D[np.complex64]])
assert_type(matrix_balance(_c128_2d, separate=True), tuple[onp.Array2D[np.complex128], _ScalePerm1D[np.complex128]])

assert_type(matrix_balance(_py_f_3d, separate=True), tuple[onp.Array3D[np.float64], _ScalePermND[np.float64]])
assert_type(matrix_balance(_py_c_3d, separate=True), tuple[onp.Array3D[Any], _ScalePermND[Any]])
assert_type(matrix_balance(_i8_3d, separate=True), tuple[onp.Array3D[np.float32], _ScalePermND[np.float32]])
assert_type(matrix_balance(_i32_3d, separate=True), tuple[onp.Array3D[np.float64], _ScalePermND[np.float64]])
assert_type(matrix_balance(_f32_3d, separate=True), tuple[onp.Array3D[np.float32], _ScalePermND[np.float32]])
assert_type(matrix_balance(_f64_3d, separate=True), tuple[onp.Array3D[np.float64], _ScalePermND[np.float64]])
assert_type(matrix_balance(_c64_3d, separate=True), tuple[onp.Array3D[np.complex64], _ScalePermND[np.complex64]])
assert_type(matrix_balance(_c128_3d, separate=True), tuple[onp.Array3D[np.complex128], _ScalePermND[np.complex128]])
assert_type(matrix_balance(xp.eye(3)), tuple[Array, Array])
assert_type(matrix_balance(xp.eye(3), separate=True), tuple[Array, tuple[Array, Array]])

###
# matmul_toeplitz

assert_type(matmul_toeplitz(_py_f_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz(_i32_1d, _i32_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz(_f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(matmul_toeplitz(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz((_f64_1d, _f64_1d), _f64_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz(_py_c_1d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz(_c64_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(matmul_toeplitz(_c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((_c128_1d, _c128_1d), _c128_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz(_f64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(_c128_1d, _f64_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((_f64_1d, _c128_1d), _f64_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((_c128_1d, _f64_1d), _f64_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((_py_f_1d, _py_c_1d), _py_f_1d), onp.Array1D[np.complex128])

assert_type(matmul_toeplitz(_f64_1d, _f64_2d), onp.Array2D[np.float64])
assert_type(matmul_toeplitz(_f64_2d, _f64_1d), onp.Array2D[np.float64])
assert_type(matmul_toeplitz(_c128_1d, _c128_2d), onp.Array2D[np.complex128])
assert_type(matmul_toeplitz(_c128_2d, _c128_1d), onp.Array2D[np.complex128])
assert_type(matmul_toeplitz(_f64_1d, _c128_2d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(_c128_2d, _f64_1d), onp.Array2D[np.complex128])
assert_type(matmul_toeplitz((_f64_1d, _c128_1d), _f64_2d), onp.Array2D[np.complex128])

assert_type(matmul_toeplitz(_f64_1d, _f64_3d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(_f64_2d, _f64_2d), onp.Array3D[np.float64])
assert_type(matmul_toeplitz(_f64_2d, _f64_3d), onp.Array3D[np.float64])
assert_type(matmul_toeplitz(_f64_3d, _f64_1d), onp.Array3D[np.float64])
assert_type(matmul_toeplitz(_c128_1d, _c128_3d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(_c128_2d, _c128_2d), onp.Array3D[np.complex128])
assert_type(matmul_toeplitz(_c128_2d, _c128_3d), onp.Array3D[np.complex128])
assert_type(matmul_toeplitz(_c128_3d, _c128_1d), onp.Array3D[np.complex128])

assert_type(matmul_toeplitz(_f64_nd, _f64_1d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(_f64_1d, _f64_nd), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(_f64_3d, _f64_2d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(_c128_nd, _c128_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(_c128_1d, _c128_nd), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(_f64_nd, _c128_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz((_f64_nd, _c128_nd), _f64_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(_i32_nd, _i32_1d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(_i32_1d, _i32_nd), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(_f32_1d, _f64_1d), onp.ArrayND[np.float64 | Any])
assert_type(matmul_toeplitz(_i8_1d, _i8_1d), onp.ArrayND[np.float64 | Any])
assert_type(matmul_toeplitz(_i8_1d, _c64_1d), onp.ArrayND[np.complex128 | Any])
assert_subtype[onp.Array2D[np.float32]](matmul_toeplitz(_any_1d, _any_2d))
assert_type(matmul_toeplitz((xp.ones(3), xp.ones(3)), xp.ones(3)), Array)
