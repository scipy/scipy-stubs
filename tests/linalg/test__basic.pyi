# type-tests for `linalg/_basic.pyi`

from typing import Any, Literal, assert_type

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

b1_nd: onp.ArrayND[np.bool]

i8_1d: onp.Array1D[np.int8]
i8_2d: onp.Array2D[np.int8]
i8_3d: onp.Array3D[np.int8]
i8_nd: onp.ArrayND[np.int8]

i32_1d: onp.Array1D[np.int32]
i32_2d: onp.Array2D[np.int32]
i32_3d: onp.Array3D[np.int32]
i32_nd: onp.ArrayND[np.int32]

i64: np.int64

f16_1d: onp.Array1D[np.float16]
f16_2d: onp.Array2D[np.float16]
f16_3d: onp.Array3D[np.float16]
f16_nd: onp.ArrayND[np.float16]

f32: np.float32
f32_1d: onp.Array1D[np.float32]
f32_2d: onp.Array2D[np.float32]
f32_3d: onp.Array3D[np.float32]
f32_nd: onp.ArrayND[np.float32]
f32_1d_lit: onp.ArrayND[np.float32, tuple[Literal[3]]]
f32_1d_mmap: np.memmap[tuple[int], np.dtype[np.float32]]

f64_1d: onp.Array1D[np.float64]
f64_2d: onp.Array2D[np.float64]
f64_3d: onp.Array3D[np.float64]
f64_4d: onp.ArrayND[np.float64, tuple[int, int, int, int]]
f64_nd: onp.ArrayND[np.float64]
f64_2d_list: list[onp.Array2D[np.float64]]
f_nd: onp.ArrayND[np.float32 | np.float64]
number_nd: onp.ArrayND[npc.number]

f80_1d: onp.Array1D[np.float128]
f80_2d: onp.Array2D[np.float128]
f80_3d: onp.Array3D[np.float128]
f80_nd: onp.ArrayND[np.float128]

c64_1d: onp.Array1D[np.complex64]
c64_2d: onp.Array2D[np.complex64]
c64_3d: onp.Array3D[np.complex64]
c64_nd: onp.ArrayND[np.complex64]

c128_1d: onp.Array1D[np.complex128]
c128_2d: onp.Array2D[np.complex128]
c128_3d: onp.Array3D[np.complex128]
c128_4d: onp.ArrayND[np.complex128, tuple[int, int, int, int]]
c128_nd: onp.ArrayND[np.complex128]

c160_1d: onp.Array1D[np.complex256]
c160_2d: onp.Array2D[np.complex256]
c160_3d: onp.Array3D[np.complex256]
c160_nd: onp.ArrayND[np.complex256]

any_1d: onp.Array1D[Any]
any_2d: onp.Array2D[Any]
any_nd: onp.ArrayND[Any]

py_f: float
py_c: complex

py_b_2d: list[list[bool]]
py_b_3d: list[list[list[bool]]]

py_i_1d: list[int]
py_i_2d: list[list[int]]
py_i_3d: list[list[list[int]]]

py_f_1d: list[float]
py_f_2d: list[list[float]]
py_f_3d: list[list[list[float]]]

py_c_1d: list[complex]
py_c_2d: list[list[complex]]
py_c_3d: list[list[list[complex]]]

###

###
# solve

assert_type(solve(i8_2d, i8_1d), onp.Array1D[np.float64])
assert_type(solve(i8_2d, i8_2d), onp.Array2D[np.float64])
assert_type(solve(i8_2d, i8_3d), onp.ArrayND[np.float64])
assert_type(solve(i8_3d, i8_1d), onp.ArrayND[np.float64])

assert_type(solve(f16_2d, f16_1d), onp.Array1D[np.float64 | Any])
assert_type(solve(f16_2d, f16_2d), onp.Array2D[np.float64 | Any])
assert_type(solve(f16_2d, f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve(f16_3d, f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve(f32_2d, f32_1d), onp.Array1D[np.float32])
assert_type(solve(f32_2d, f32_1d_lit), onp.ArrayND[np.float32, tuple[Literal[3]]])
assert_type(solve(f32_2d, f32_2d), onp.Array2D[np.float32])
assert_type(solve(f32_2d, f32_3d), onp.ArrayND[np.float32])
assert_type(solve(f32_3d, f32_1d), onp.ArrayND[np.float32])

assert_type(solve(f64_2d, f64_1d), onp.Array1D[np.float64])
assert_type(solve(f64_2d, f64_2d), onp.Array2D[np.float64])
assert_type(solve(f64_2d, f64_3d), onp.ArrayND[np.float64])
assert_type(solve(f64_3d, f64_1d), onp.ArrayND[np.float64])

assert_type(solve(f80_2d, f80_1d), onp.Array1D[np.float64])
assert_type(solve(f80_2d, f80_2d), onp.Array2D[np.float64])
assert_type(solve(f80_2d, f80_3d), onp.ArrayND[np.float64])
assert_type(solve(f80_3d, f80_1d), onp.ArrayND[np.float64])

assert_type(solve(c64_2d, c64_1d), onp.Array1D[np.complex64])
assert_type(solve(c64_2d, c64_2d), onp.Array2D[np.complex64])
assert_type(solve(c64_2d, c64_3d), onp.ArrayND[np.complex64])
assert_type(solve(c64_3d, c64_1d), onp.ArrayND[np.complex64])

assert_type(solve(c128_2d, c128_1d), onp.Array1D[np.complex128])
assert_type(solve(c128_2d, c128_2d), onp.Array2D[np.complex128])
assert_type(solve(c128_2d, c128_3d), onp.ArrayND[np.complex128])
assert_type(solve(c128_3d, c128_1d), onp.ArrayND[np.complex128])

assert_type(solve(c160_2d, c160_1d), onp.Array1D[np.complex128])
assert_type(solve(c160_2d, c160_2d), onp.Array2D[np.complex128])
assert_type(solve(c160_2d, c160_3d), onp.ArrayND[np.complex128])
assert_type(solve(c160_3d, c160_1d), onp.ArrayND[np.complex128])

assert_type(solve(py_f_2d, py_f_1d), onp.Array1D[np.float64])
assert_type(solve(py_f_2d, py_f_2d), onp.Array2D[np.float64])
assert_type(solve(py_f_2d, py_f_3d), onp.ArrayND[np.float64])
assert_type(solve(py_f_3d, py_f_1d), onp.ArrayND[np.float64])

assert_type(solve(py_c_2d, py_c_1d), onp.Array1D[np.complex128])
assert_type(solve(py_c_2d, py_c_2d), onp.Array2D[np.complex128])
assert_type(solve(py_c_2d, py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve(py_c_3d, py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve(f64_2d, f64_nd), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.complex128]](solve(c128_nd, c128_nd))
assert_type(solve(f16_2d, f16_nd), onp.ArrayND[Any])
assert_type(solve(py_f, py_f_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve(py_c, py_c_1d), onp.ArrayND[Any])

assert_type(solve(f32_2d, c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve(c64_2d, f32_1d), onp.ArrayND[Any])
assert_type(solve(xp.eye(3), xp.ones(3)), Array)

###
# solve_triangular

assert_type(solve_triangular(i8_2d, i8_1d), onp.ArrayND[np.float32])
assert_type(solve_triangular(i8_2d, i8_2d), onp.ArrayND[np.float32])
assert_type(solve_triangular(i8_2d, i8_3d), onp.ArrayND[np.float32])
assert_type(solve_triangular(i8_3d, i8_1d), onp.ArrayND[np.float32])

assert_type(solve_triangular(f16_2d, f16_1d), onp.ArrayND[np.float32])
assert_type(solve_triangular(f16_2d, f16_2d), onp.ArrayND[np.float32])
assert_type(solve_triangular(f16_2d, f16_3d), onp.ArrayND[np.float32])
assert_type(solve_triangular(f16_3d, f16_1d), onp.ArrayND[np.float32])

assert_type(solve_triangular(f32_2d, f32_1d), onp.Array1D[np.float32])
assert_type(solve_triangular(f32_2d, f32_1d_lit), onp.ArrayND[np.float32, tuple[Literal[3]]])
assert_type(solve_triangular(f32_2d, f32_2d), onp.Array2D[np.float32])
assert_type(solve_triangular(f32_2d, f32_3d), onp.ArrayND[np.float32])
assert_type(solve_triangular(f32_3d, f32_1d), onp.ArrayND[np.float32])

assert_type(solve_triangular(f64_2d, f64_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(f64_2d, f64_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(f64_2d, f64_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(f64_3d, f64_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(f80_2d, f80_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(f80_2d, f80_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(f80_2d, f80_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(f80_3d, f80_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(c64_2d, c64_1d), onp.Array1D[np.complex64])
assert_type(solve_triangular(c64_2d, c64_2d), onp.Array2D[np.complex64])
assert_type(solve_triangular(c64_2d, c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_triangular(c64_3d, c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_triangular(c128_2d, c128_1d), onp.Array1D[np.complex128])
assert_type(solve_triangular(c128_2d, c128_2d), onp.Array2D[np.complex128])
assert_type(solve_triangular(c128_2d, c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_triangular(c128_3d, c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_triangular(c160_2d, c160_1d), onp.Array1D[np.complex128])
assert_type(solve_triangular(c160_2d, c160_2d), onp.Array2D[np.complex128])
assert_type(solve_triangular(c160_2d, c160_3d), onp.ArrayND[np.complex128])
assert_type(solve_triangular(c160_3d, c160_1d), onp.ArrayND[np.complex128])

assert_type(solve_triangular(py_f_2d, py_f_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(py_f_2d, py_f_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(py_f_2d, py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(py_f_3d, py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(py_c_2d, py_c_1d), onp.Array1D[np.complex128])
assert_type(solve_triangular(py_c_2d, py_c_2d), onp.Array2D[np.complex128])
assert_type(solve_triangular(py_c_2d, py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_triangular(py_c_3d, py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_triangular(i8_2d, i32_1d), onp.Array1D[np.float64])
assert_type(solve_triangular(i8_2d, i32_2d), onp.Array2D[np.float64])
assert_type(solve_triangular(i8_2d, i32_3d), onp.ArrayND[np.float64])
assert_type(solve_triangular(i8_3d, i32_1d), onp.ArrayND[np.float64])

assert_type(solve_triangular(f64_2d, f64_nd), onp.ArrayND[np.float64])
assert_type(solve_triangular(f16_2d, f16_nd), onp.ArrayND[Any])

assert_type(solve_triangular(f32_2d, c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_triangular(c64_2d, f32_1d), onp.ArrayND[Any])
assert_type(solve_triangular(xp.eye(3), xp.ones(3)), Array)

###
# solve_banded  (equivalent overload structure to `solveh_banded`)

assert_type(solve_banded((1, 2), i8_2d, i8_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), i8_2d, i8_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), i8_2d, i8_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), i8_3d, i8_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), f16_2d, f16_1d), onp.Array1D[np.float64 | Any])
assert_type(solve_banded((1, 2), f16_2d, f16_2d), onp.Array2D[np.float64 | Any])
assert_type(solve_banded((1, 2), f16_2d, f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_banded((1, 2), f16_3d, f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_banded((1, 2), f32_2d, f32_1d), onp.Array1D[np.float32])
assert_type(solve_banded((1, 2), f32_2d, f32_1d_lit), onp.ArrayND[np.float32, tuple[Literal[3]]])
assert_type(solve_banded((1, 2), f32_2d, f32_2d), onp.Array2D[np.float32])
assert_type(solve_banded((1, 2), f32_2d, f32_3d), onp.ArrayND[np.float32])
assert_type(solve_banded((1, 2), f32_3d, f32_1d), onp.ArrayND[np.float32])

assert_type(solve_banded((1, 2), f64_2d, f64_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), f64_2d, f64_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), f64_2d, f64_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), f64_3d, f64_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), f80_2d, f80_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), f80_2d, f80_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), f80_2d, f80_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), f80_3d, f80_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), c64_2d, c64_1d), onp.Array1D[np.complex64])
assert_type(solve_banded((1, 2), c64_2d, c64_2d), onp.Array2D[np.complex64])
assert_type(solve_banded((1, 2), c64_2d, c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_banded((1, 2), c64_3d, c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_banded((1, 2), c128_2d, c128_1d), onp.Array1D[np.complex128])
assert_type(solve_banded((1, 2), c128_2d, c128_2d), onp.Array2D[np.complex128])
assert_type(solve_banded((1, 2), c128_2d, c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_banded((1, 2), c128_3d, c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_banded((1, 2), c160_2d, c160_1d), onp.Array1D[np.complex128])
assert_type(solve_banded((1, 2), c160_2d, c160_2d), onp.Array2D[np.complex128])
assert_type(solve_banded((1, 2), c160_2d, c160_3d), onp.ArrayND[np.complex128])
assert_type(solve_banded((1, 2), c160_3d, c160_1d), onp.ArrayND[np.complex128])

assert_type(solve_banded((1, 2), py_f_2d, py_f_1d), onp.Array1D[np.float64])
assert_type(solve_banded((1, 2), py_f_2d, py_f_2d), onp.Array2D[np.float64])
assert_type(solve_banded((1, 2), py_f_2d, py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), py_f_3d, py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), py_c_2d, py_c_1d), onp.Array1D[np.complex128])
assert_type(solve_banded((1, 2), py_c_2d, py_c_2d), onp.Array2D[np.complex128])
assert_type(solve_banded((1, 2), py_c_2d, py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_banded((1, 2), py_c_3d, py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_banded((1, 2), f64_2d, f64_nd), onp.ArrayND[np.float64])
assert_type(solve_banded((1, 2), f16_2d, f16_nd), onp.ArrayND[Any])

assert_type(solve_banded((i64, i64), f64_2d, f64_1d), onp.Array1D[np.float64])
assert_type(solve_banded((py_i_1d, i32_1d), f64_2d, f64_1d), onp.ArrayND[np.float64])

assert_type(solve_banded((1, 2), f32_2d, c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_banded((1, 2), c64_2d, f32_1d), onp.ArrayND[Any])
assert_type(solve_banded((0, 0), xp.ones((1, 3)), xp.ones(3)), Array)

###
# solve_toeplitz

assert_type(solve_toeplitz(i8_1d, i8_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(i8_1d, i8_2d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(i8_1d, i8_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(i8_2d, i8_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_toeplitz(f16_1d, f16_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(f16_1d, f16_2d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(f16_1d, f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(f16_2d, f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_toeplitz(f32_1d, f32_1d), onp.ArrayND[np.float32])
assert_type(solve_toeplitz(f32_1d, f32_2d), onp.ArrayND[np.float32])
assert_type(solve_toeplitz(f32_1d, f32_3d), onp.ArrayND[np.float32])
assert_type(solve_toeplitz(f32_2d, f32_1d), onp.ArrayND[np.float32])

assert_type(solve_toeplitz(f64_1d, f64_1d), onp.Array1D[np.float64])
assert_type(solve_toeplitz(f64_1d, f64_2d), onp.Array2D[np.float64])
assert_type(solve_toeplitz(f64_1d, f64_3d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(f64_2d, f64_1d), onp.ArrayND[np.float64])

assert_type(solve_toeplitz(f80_1d, f80_1d), onp.Array1D[np.float64])
assert_type(solve_toeplitz(f80_1d, f80_2d), onp.Array2D[np.float64])
assert_type(solve_toeplitz(f80_1d, f80_3d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(f80_2d, f80_1d), onp.ArrayND[np.float64])

assert_type(solve_toeplitz(c64_1d, c64_1d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(c64_1d, c64_2d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(c64_1d, c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(c64_2d, c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_toeplitz(c128_1d, c128_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(c128_1d, c128_2d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(c128_1d, c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(c128_2d, c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_toeplitz(c160_1d, c160_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(c160_1d, c160_2d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(c160_1d, c160_3d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(c160_2d, c160_1d), onp.ArrayND[np.complex128])

assert_type(solve_toeplitz(py_f_1d, py_f_1d), onp.Array1D[np.float64])
assert_type(solve_toeplitz(py_f_1d, py_f_2d), onp.Array2D[np.float64])
assert_type(solve_toeplitz(py_f_1d, py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(py_f_2d, py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_toeplitz(py_c_1d, py_c_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(py_c_1d, py_c_2d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(py_c_1d, py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(py_c_2d, py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_toeplitz(f64_1d, c128_1d), onp.ArrayND[np.complex128])
assert_type(solve_toeplitz(f32_1d, f64_1d), onp.ArrayND[np.float64 | Any])
assert_type(solve_toeplitz(f32_1d, c64_1d), onp.ArrayND[np.complex64])
assert_type(solve_toeplitz(c64_1d, f32_1d), onp.ArrayND[np.complex128 | Any])
assert_type(solve_toeplitz(f64_nd, f64_1d), onp.ArrayND[np.float64])
assert_type(solve_toeplitz(f64_1d, f64_nd), onp.ArrayND[np.float64])
assert_subtype[onp.Array2D[np.float32]](solve_toeplitz(any_1d, any_2d))
assert_type(solve_toeplitz((xp.ones(1), xp.ones(1)), xp.ones(1)), Array)

###
# solve_circulant

assert_type(solve_circulant(i8_1d, i8_1d), onp.Array1D[np.float64])
assert_type(solve_circulant(i8_1d, i8_2d), onp.Array2D[np.float64])
assert_type(solve_circulant(i8_1d, i8_3d), onp.ArrayND[np.float64])
assert_type(solve_circulant(i8_2d, i8_1d), onp.ArrayND[np.float64])

assert_type(solve_circulant(f16_1d, f16_1d), onp.Array1D[np.float64 | Any])
assert_type(solve_circulant(f16_1d, f16_2d), onp.Array2D[np.float64 | Any])
assert_type(solve_circulant(f16_1d, f16_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_circulant(f16_2d, f16_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_circulant(f32_1d, f32_1d), onp.Array1D[np.float32])
assert_type(solve_circulant(f32_1d, f32_1d_lit), onp.Array1D[np.float32])
assert_type(solve_circulant(f32_1d, f32_1d, "lstsq", tol=f32), onp.Array1D[np.float32])
assert_type(solve_circulant(f32_1d, f32_2d), onp.Array2D[np.float32])
assert_type(solve_circulant(f32_1d, f32_3d), onp.ArrayND[np.float32])
assert_type(solve_circulant(f32_2d, f32_1d), onp.ArrayND[np.float32])
assert_type(solve_circulant(f32_1d_mmap, f32_3d), onp.ArrayND[np.float32])

assert_type(solve_circulant(f64_1d, f64_1d), onp.Array1D[np.float64])
assert_type(solve_circulant(f64_1d, f64_2d), onp.Array2D[np.float64])
assert_type(solve_circulant(f64_1d, f64_3d), onp.ArrayND[np.float64])
assert_type(solve_circulant(f64_2d, f64_1d), onp.ArrayND[np.float64])

assert_type(solve_circulant(f80_1d, f80_1d), onp.Array1D[np.float64 | Any])
assert_type(solve_circulant(f80_1d, f80_2d), onp.Array2D[np.float64 | Any])
assert_type(solve_circulant(f80_1d, f80_3d), onp.ArrayND[np.float64 | Any])
assert_type(solve_circulant(f80_2d, f80_1d), onp.ArrayND[np.float64 | Any])

assert_type(solve_circulant(c64_1d, c64_1d), onp.Array1D[np.complex64])
assert_type(solve_circulant(c64_1d, c64_2d), onp.Array2D[np.complex64])
assert_type(solve_circulant(c64_1d, c64_3d), onp.ArrayND[np.complex64])
assert_type(solve_circulant(c64_2d, c64_1d), onp.ArrayND[np.complex64])

assert_type(solve_circulant(c128_1d, c128_1d), onp.Array1D[np.complex128])
assert_type(solve_circulant(c128_1d, c128_2d), onp.Array2D[np.complex128])
assert_type(solve_circulant(c128_1d, c128_3d), onp.ArrayND[np.complex128])
assert_type(solve_circulant(c128_2d, c128_1d), onp.ArrayND[np.complex128])

assert_type(solve_circulant(c160_1d, c160_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_circulant(c160_1d, c160_2d), onp.Array2D[np.complex128 | Any])
assert_type(solve_circulant(c160_1d, c160_3d), onp.ArrayND[np.complex128 | Any])
assert_type(solve_circulant(c160_2d, c160_1d), onp.ArrayND[np.complex128 | Any])

assert_type(solve_circulant(py_f_1d, py_f_1d), onp.Array1D[np.float64])
assert_type(solve_circulant(py_f_1d, py_f_2d), onp.Array2D[np.float64])
assert_type(solve_circulant(py_f_1d, py_f_3d), onp.ArrayND[np.float64])
assert_type(solve_circulant(py_f_2d, py_f_1d), onp.ArrayND[np.float64])

assert_type(solve_circulant(py_c_1d, py_c_1d), onp.Array1D[np.complex128])
assert_type(solve_circulant(py_c_1d, py_c_2d), onp.Array2D[np.complex128])
assert_type(solve_circulant(py_c_1d, py_c_3d), onp.ArrayND[np.complex128])
assert_type(solve_circulant(py_c_2d, py_c_1d), onp.ArrayND[np.complex128])

assert_type(solve_circulant(f32_1d, c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solve_circulant(c64_1d, f32_1d), onp.ArrayND[Any])
assert_type(solve_circulant(xp.asarray([2.0, 1.0]), xp.ones(2)), Array)

###
# inv

assert_subtype[onp.Array2D[np.float32]](inv(f32_2d))
assert_subtype[onp.Array2D[np.float64]](inv(f64_2d))
assert_subtype[onp.Array2D[np.complex64]](inv(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](inv(c128_2d))
assert_subtype[onp.Array2D[np.float64]](inv(f64_2d, assume_a="pos"))

assert_type(inv(py_b_2d), onp.Array2D[np.float32])
assert_type(inv(py_i_2d), onp.Array2D[np.float64])
assert_type(inv(py_f_2d), onp.Array2D[np.float64])
assert_type(inv(py_c_2d), onp.Array2D[np.complex128])
assert_type(inv([[1.0, 2.0], [3.0, 4.0]]), onp.Array2D[np.float64])
assert_type(inv([[True, 0.5], [0.5, 1.0]]), onp.Array2D[np.float64])
assert_type(inv([[2, 1j], [-1j, 2]]), onp.Array2D[np.complex128])

assert_subtype[onp.Array3D[np.float32]](inv(f32_3d))
assert_subtype[onp.Array3D[np.float64]](inv(f64_3d))
assert_subtype[onp.Array3D[np.complex64]](inv(c64_3d))
assert_subtype[onp.Array3D[np.complex128]](inv(c128_3d))

assert_type(inv(py_b_3d), onp.Array3D[np.float32])
assert_type(inv(py_i_3d), onp.Array3D[np.float64])
assert_type(inv(py_f_3d), onp.Array3D[np.float64])
assert_type(inv(py_c_3d), onp.Array3D[np.complex128])

assert_subtype[onp.ArrayND[np.float32]](inv(b1_nd))
assert_subtype[onp.ArrayND[np.float32]](inv(i8_nd))
assert_subtype[onp.ArrayND[np.float32]](inv(f16_nd))
assert_subtype[onp.ArrayND[np.float32]](inv(f32_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(i32_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(f64_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(f80_nd))
assert_subtype[onp.ArrayND[np.complex64]](inv(c64_nd))
assert_subtype[onp.ArrayND[np.complex128]](inv(c128_nd))
assert_subtype[onp.ArrayND[np.complex128]](inv(c160_nd))

assert_subtype[onp.ArrayND[np.float64]](inv(any_nd))
assert_subtype[onp.ArrayND[np.float64 | Any]](inv(f_nd))
assert_subtype[onp.ArrayND[np.float64]](inv(number_nd))

assert_type(inv(f64_2d_list), onp.ArrayND[np.float64 | Any])
assert_type(inv(xp.eye(3)), Array)

###
# det

assert_type(det(f32_2d), np.float64)
assert_type(det(f64_2d), np.float64)
assert_type(det(c64_2d), np.complex128)
assert_type(det(c128_2d), np.complex128)

assert_type(det(py_b_2d), np.float64)
assert_type(det(py_i_2d), np.float64)
assert_type(det(py_f_2d), np.float64)
assert_type(det(py_c_2d), np.complex128)

assert_type(det(f32_3d), onp.Array1D[np.float64])
assert_type(det(f64_3d), onp.Array1D[np.float64])
assert_type(det(c64_3d), onp.Array1D[np.complex128])
assert_type(det(c128_3d), onp.Array1D[np.complex128])

assert_type(det(py_b_3d), onp.Array1D[np.float64])
assert_type(det(py_i_3d), onp.Array1D[np.float64])
assert_type(det(py_f_3d), onp.Array1D[np.float64])
assert_type(det(py_c_3d), onp.Array1D[np.complex128])

assert_type(det(f64_4d), onp.ArrayND[np.float64] | Any)
assert_type(det(c128_4d), onp.ArrayND[np.complex128] | Any)
assert_type(det(xp.eye(3)), Array)

###
# lstsq

assert_type(lstsq(py_i_2d, py_i_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(lstsq(py_f_2d, py_f_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(
    lstsq(py_c_2d, py_c_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(lstsq(f16_2d, f16_1d), tuple[onp.Array1D[np.float32], onp.ArrayND[np.float32], np.int64, onp.Array1D[np.float32]])
assert_type(lstsq(f32_2d, f32_1d), tuple[onp.Array1D[np.float32], onp.ArrayND[np.float32], np.int64, onp.Array1D[np.float32]])
assert_type(
    lstsq(f32_2d, f32_1d, cond=f32), tuple[onp.Array1D[np.float32], onp.ArrayND[np.float32], np.int64, onp.Array1D[np.float32]]
)
assert_type(lstsq(f64_2d, f64_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(lstsq(f80_2d, f80_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(lstsq(c64_2d, c64_1d), tuple[onp.Array1D[np.complex64], onp.ArrayND[np.complex64], np.int64, onp.Array1D[np.float32]])
assert_type(
    lstsq(c128_2d, c128_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(
    lstsq(c160_2d, c160_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(
    lstsq(c160_2d, f64_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)
assert_type(
    lstsq(f64_2d, c160_1d), tuple[onp.Array1D[np.complex128], onp.ArrayND[np.complex128], np.int64, onp.Array1D[np.float64]]
)

assert_type(lstsq(f32_2d, f32_2d), tuple[onp.Array2D[np.float32], onp.Array1D[np.float32], np.int64, onp.Array1D[np.float32]])
assert_type(lstsq(f64_2d, f64_2d), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], np.int64, onp.Array1D[np.float64]])
assert_type(lstsq(c64_2d, c64_2d), tuple[onp.Array2D[np.complex64], onp.Array1D[np.complex64], np.int64, onp.Array1D[np.float32]])
assert_type(
    lstsq(c128_2d, c128_2d), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128], np.int64, onp.Array1D[np.float64]]
)

assert_type(
    lstsq(f64_2d, f64_3d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(c128_2d, c128_3d),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, onp.ArrayND[np.float64]],
)

assert_type(
    lstsq(f64_3d, f64_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(f64_3d, f64_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(c128_3d, c128_1d),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, onp.ArrayND[np.float64]],
)
assert_type(
    lstsq(py_f_3d, py_f_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(py_c_3d, py_c_1d),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], np.int64 | Any, onp.ArrayND[np.float64]],
)

assert_type(
    lstsq(py_i_2d, py_i_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(py_f_2d, py_f_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None]
)
assert_type(
    lstsq(py_c_2d, py_c_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.int64, None]
)
assert_type(lstsq(f16_2d, f16_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float32], onp.Array1D[np.float32], np.int64, None])
assert_type(lstsq(f32_2d, f32_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float32], onp.Array1D[np.float32], np.int64, None])
assert_type(lstsq(f64_2d, f64_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None])
assert_type(lstsq(f80_2d, f80_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], np.int64, None])
assert_type(
    lstsq(c64_2d, c64_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.complex64], onp.Array1D[np.complex64], np.int64, None]
)
assert_type(
    lstsq(c128_2d, c128_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.int64, None]
)
assert_type(
    lstsq(c160_2d, c160_1d, lapack_driver="gelsy"), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.int64, None]
)
assert_type(lstsq(f64_2d, f64_2d, lapack_driver="gelsy"), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], np.int64, None])
assert_type(
    lstsq(f64_2d, f64_3d, lapack_driver="gelsy"), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, None]
)

assert_type(
    lstsq(f64_2d, f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    lstsq(f64_2d, f64_nd, lapack_driver="gelsy"), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], np.int64 | Any, None]
)
assert_type(
    lstsq(c128_2d, c128_nd), tuple[onp.ArrayND[Any], onp.ArrayND[Any], np.int64 | Any, onp.ArrayND[np.float64 | Any] | Any]
)
assert_type(lstsq(xp.eye(3), xp.ones(3)), tuple[Array, Array, Array, Array])
assert_type(lstsq(xp.eye(3), xp.ones(3), lapack_driver="gelsy"), tuple[Array, Array, Array, None])

###
# solveh_banded

assert_type(solveh_banded(i8_2d, i8_1d), onp.ArrayND[np.float32])
assert_type(solveh_banded(i8_2d, i8_2d), onp.ArrayND[np.float32])
assert_type(solveh_banded(i8_2d, i8_3d), onp.ArrayND[np.float32])
assert_type(solveh_banded(i8_3d, i8_1d), onp.ArrayND[np.float32])

assert_type(solveh_banded(f16_2d, f16_1d), onp.ArrayND[np.float32])
assert_type(solveh_banded(f16_2d, f16_2d), onp.ArrayND[np.float32])
assert_type(solveh_banded(f16_2d, f16_3d), onp.ArrayND[np.float32])
assert_type(solveh_banded(f16_3d, f16_1d), onp.ArrayND[np.float32])

assert_type(solveh_banded(f32_2d, f32_1d), onp.Array1D[np.float32])
assert_type(solveh_banded(f32_2d, f32_1d_lit), onp.ArrayND[np.float32, tuple[Literal[3]]])
assert_type(solveh_banded(f32_2d, f32_2d), onp.Array2D[np.float32])
assert_type(solveh_banded(f32_2d, f32_3d), onp.ArrayND[np.float32])
assert_type(solveh_banded(f32_3d, f32_1d), onp.ArrayND[np.float32])

assert_type(solveh_banded(f64_2d, f64_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(f64_2d, f64_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(f64_2d, f64_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(f64_3d, f64_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(f80_2d, f80_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(f80_2d, f80_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(f80_2d, f80_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(f80_3d, f80_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(c64_2d, c64_1d), onp.Array1D[np.complex64])
assert_type(solveh_banded(c64_2d, c64_2d), onp.Array2D[np.complex64])
assert_type(solveh_banded(c64_2d, c64_3d), onp.ArrayND[np.complex64])
assert_type(solveh_banded(c64_3d, c64_1d), onp.ArrayND[np.complex64])

assert_type(solveh_banded(c128_2d, c128_1d), onp.Array1D[np.complex128])
assert_type(solveh_banded(c128_2d, c128_2d), onp.Array2D[np.complex128])
assert_type(solveh_banded(c128_2d, c128_3d), onp.ArrayND[np.complex128])
assert_type(solveh_banded(c128_3d, c128_1d), onp.ArrayND[np.complex128])

assert_type(solveh_banded(c160_2d, c160_1d), onp.Array1D[np.complex128])
assert_type(solveh_banded(c160_2d, c160_2d), onp.Array2D[np.complex128])
assert_type(solveh_banded(c160_2d, c160_3d), onp.ArrayND[np.complex128])
assert_type(solveh_banded(c160_3d, c160_1d), onp.ArrayND[np.complex128])

assert_type(solveh_banded(py_f_2d, py_f_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(py_f_2d, py_f_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(py_f_2d, py_f_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(py_f_3d, py_f_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(py_c_2d, py_c_1d), onp.Array1D[np.complex128])
assert_type(solveh_banded(py_c_2d, py_c_2d), onp.Array2D[np.complex128])
assert_type(solveh_banded(py_c_2d, py_c_3d), onp.ArrayND[np.complex128])
assert_type(solveh_banded(py_c_3d, py_c_1d), onp.ArrayND[np.complex128])

assert_type(solveh_banded(i8_2d, i32_1d), onp.Array1D[np.float64])
assert_type(solveh_banded(i8_2d, i32_2d), onp.Array2D[np.float64])
assert_type(solveh_banded(i8_2d, i32_3d), onp.ArrayND[np.float64])
assert_type(solveh_banded(i8_3d, i32_1d), onp.ArrayND[np.float64])

assert_type(solveh_banded(f64_2d, f64_nd), onp.ArrayND[np.float64])
assert_type(solveh_banded(f16_2d, f16_nd), onp.ArrayND[Any])

assert_type(solveh_banded(f32_2d, c64_1d), onp.Array1D[np.complex128 | Any])
assert_type(solveh_banded(c64_2d, f32_1d), onp.ArrayND[Any])
assert_type(solveh_banded(xp.ones((1, 3)), xp.ones(3)), Array)

###
# pinv

assert_type(pinv(py_f_2d), onp.Array2D[np.float64])
assert_type(pinv(py_c_2d), onp.Array2D[np.complex128])
assert_type(pinv(i8_2d), onp.Array2D[np.float32])
assert_type(pinv(i32_2d), onp.Array2D[np.float64])
assert_type(pinv(f16_2d), onp.Array2D[np.float32])
assert_type(pinv(f32_2d), onp.Array2D[np.float32])
assert_type(pinv(f64_2d), onp.Array2D[np.float64])
assert_type(pinv(f80_2d), onp.Array2D[np.float64])
assert_type(pinv(c64_2d), onp.Array2D[np.complex64])
assert_type(pinv(c128_2d), onp.Array2D[np.complex128])
assert_type(pinv(c160_2d), onp.Array2D[np.complex128])

assert_type(pinv(py_f_3d), onp.Array3D[np.float64])
assert_type(pinv(py_c_3d), onp.Array3D[np.complex128])
assert_type(pinv(i8_3d), onp.Array3D[np.float32])
assert_type(pinv(i32_3d), onp.Array3D[np.float64])
assert_type(pinv(f16_3d), onp.Array3D[np.float32])
assert_type(pinv(f32_3d), onp.Array3D[np.float32])
assert_type(pinv(f64_3d), onp.Array3D[np.float64])
assert_type(pinv(f80_3d), onp.Array3D[np.float64])
assert_type(pinv(c64_3d), onp.Array3D[np.complex64])
assert_type(pinv(c128_3d), onp.Array3D[np.complex128])
assert_type(pinv(c160_3d), onp.Array3D[np.complex128])

assert_type(pinv(i8_nd), onp.ArrayND[np.float32])
assert_type(pinv(i32_nd), onp.ArrayND[np.float64])
assert_type(pinv(f16_nd), onp.ArrayND[np.float32])
assert_type(pinv(f32_nd), onp.ArrayND[np.float32])
assert_type(pinv(f64_nd), onp.ArrayND[np.float64])
assert_type(pinv(f80_nd), onp.ArrayND[np.float64])
assert_type(pinv(c64_nd), onp.ArrayND[np.complex64])
assert_type(pinv(c128_nd), onp.ArrayND[np.complex128])
assert_type(pinv(c160_nd), onp.ArrayND[np.complex128])

assert_type(pinv(py_f_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(py_c_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinv(i8_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinv(i32_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(f16_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinv(f32_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinv(f64_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(f80_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinv(c64_2d, return_rank=True), tuple[onp.Array2D[np.complex64], np.int_])
assert_type(pinv(c128_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinv(c160_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])

assert_type(pinv(py_f_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(py_c_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinv(i8_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinv(i32_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(f16_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinv(f32_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinv(f64_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(f80_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinv(c64_3d, return_rank=True), tuple[onp.Array3D[np.complex64], onp.Array1D[np.int_]])
assert_type(pinv(c128_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinv(c160_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])

# https://github.com/facebook/pyrefly/issues/4910
assert_type(pinv(i8_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(i32_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(f16_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(f32_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(f64_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(f80_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(c64_nd, return_rank=True), tuple[onp.ArrayND[np.complex64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(c128_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(c160_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinv(xp.eye(3)), Array)
assert_type(pinv(xp.eye(3), return_rank=True), tuple[Array, Array])

###
# pinvh

assert_type(pinvh(py_f_2d), onp.Array2D[np.float64])
assert_type(pinvh(py_c_2d), onp.Array2D[np.complex128])
assert_type(pinvh(i8_2d), onp.Array2D[np.float32])
assert_type(pinvh(i32_2d), onp.Array2D[np.float64])
assert_type(pinvh(f16_2d), onp.Array2D[np.float32])
assert_type(pinvh(f32_2d), onp.Array2D[np.float32])
assert_type(pinvh(f64_2d), onp.Array2D[np.float64])
assert_type(pinvh(f80_2d), onp.Array2D[np.float64])
assert_type(pinvh(c64_2d), onp.Array2D[np.complex64])
assert_type(pinvh(c128_2d), onp.Array2D[np.complex128])
assert_type(pinvh(c160_2d), onp.Array2D[np.complex128])

assert_type(pinvh(py_f_3d), onp.Array3D[np.float64])
assert_type(pinvh(py_c_3d), onp.Array3D[np.complex128])
assert_type(pinvh(i8_3d), onp.Array3D[np.float32])
assert_type(pinvh(i32_3d), onp.Array3D[np.float64])
assert_type(pinvh(f16_3d), onp.Array3D[np.float32])
assert_type(pinvh(f32_3d), onp.Array3D[np.float32])
assert_type(pinvh(f64_3d), onp.Array3D[np.float64])
assert_type(pinvh(f80_3d), onp.Array3D[np.float64])
assert_type(pinvh(c64_3d), onp.Array3D[np.complex64])
assert_type(pinvh(c128_3d), onp.Array3D[np.complex128])
assert_type(pinvh(c160_3d), onp.Array3D[np.complex128])

assert_type(pinvh(i8_nd), onp.ArrayND[np.float32])
assert_type(pinvh(i32_nd), onp.ArrayND[np.float64])
assert_type(pinvh(f16_nd), onp.ArrayND[np.float32])
assert_type(pinvh(f32_nd), onp.ArrayND[np.float32])
assert_type(pinvh(f64_nd), onp.ArrayND[np.float64])
assert_type(pinvh(f80_nd), onp.ArrayND[np.float64])
assert_type(pinvh(c64_nd), onp.ArrayND[np.complex64])
assert_type(pinvh(c128_nd), onp.ArrayND[np.complex128])
assert_type(pinvh(c160_nd), onp.ArrayND[np.complex128])

assert_type(pinvh(py_f_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(py_c_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinvh(i8_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinvh(i32_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(f16_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinvh(f32_2d, return_rank=True), tuple[onp.Array2D[np.float32], np.int_])
assert_type(pinvh(f64_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(f80_2d, return_rank=True), tuple[onp.Array2D[np.float64], np.int_])
assert_type(pinvh(c64_2d, return_rank=True), tuple[onp.Array2D[np.complex64], np.int_])
assert_type(pinvh(c128_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])
assert_type(pinvh(c160_2d, return_rank=True), tuple[onp.Array2D[np.complex128], np.int_])

assert_type(pinvh(py_f_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(py_c_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinvh(i8_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinvh(i32_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(f16_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinvh(f32_3d, return_rank=True), tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]])
assert_type(pinvh(f64_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(f80_3d, return_rank=True), tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]])
assert_type(pinvh(c64_3d, return_rank=True), tuple[onp.Array3D[np.complex64], onp.Array1D[np.int_]])
assert_type(pinvh(c128_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])
assert_type(pinvh(c160_3d, return_rank=True), tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]])

# https://github.com/facebook/pyrefly/issues/4910
assert_type(pinvh(i8_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(i32_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(f16_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(f32_nd, return_rank=True), tuple[onp.ArrayND[np.float32], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(f64_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(f80_nd, return_rank=True), tuple[onp.ArrayND[np.float64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(c64_nd, return_rank=True), tuple[onp.ArrayND[np.complex64], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(c128_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(c160_nd, return_rank=True), tuple[onp.ArrayND[np.complex128], np.int_ | Any])  # pyrefly:ignore[assert-type]
assert_type(pinvh(xp.eye(3)), Array)
assert_type(pinvh(xp.eye(3), return_rank=True), tuple[Array, Array])

###
# matrix_balance

assert_type(matrix_balance(py_f_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(matrix_balance(py_c_2d), tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128]])
assert_type(matrix_balance(i8_2d), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32]])
assert_type(matrix_balance(i32_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(matrix_balance(f32_2d), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32]])
assert_type(matrix_balance(f64_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(matrix_balance(c64_2d), tuple[onp.Array2D[np.complex64], onp.Array2D[np.complex64]])
assert_type(matrix_balance(c128_2d), tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128]])

assert_type(matrix_balance(py_f_3d), tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]])
assert_type(matrix_balance(py_c_3d), tuple[onp.Array3D[np.complex128], onp.Array3D[np.complex128]])
assert_type(matrix_balance(i8_3d), tuple[onp.Array3D[np.float32], onp.Array3D[np.float32]])
assert_type(matrix_balance(i32_3d), tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]])
assert_type(matrix_balance(f32_3d), tuple[onp.Array3D[np.float32], onp.Array3D[np.float32]])
assert_type(matrix_balance(f64_3d), tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]])
assert_type(matrix_balance(c64_3d), tuple[onp.Array3D[np.complex64], onp.Array3D[np.complex64]])
assert_type(matrix_balance(c128_3d), tuple[onp.Array3D[np.complex128], onp.Array3D[np.complex128]])

assert_type(matrix_balance(i8_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(matrix_balance(i32_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(matrix_balance(f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(matrix_balance(f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(matrix_balance(c64_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(matrix_balance(c128_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])

type _ScalePerm1D[ScalarT: np.generic] = tuple[onp.Array1D[ScalarT], onp.Array1D[np.int32]]
type _ScalePermND[ScalarT: np.generic] = tuple[onp.ArrayND[ScalarT], onp.ArrayND[np.int32]]
assert_type(matrix_balance(py_f_2d, separate=True), tuple[onp.Array2D[np.float64], _ScalePerm1D[np.float64]])
assert_type(matrix_balance(py_c_2d, separate=True), tuple[onp.Array2D[np.complex128], _ScalePerm1D[np.complex128]])
assert_type(matrix_balance(i8_2d, separate=True), tuple[onp.Array2D[np.float32], _ScalePerm1D[np.float32]])
assert_type(matrix_balance(i32_2d, separate=True), tuple[onp.Array2D[np.float64], _ScalePerm1D[np.float64]])
assert_type(matrix_balance(f32_2d, separate=True), tuple[onp.Array2D[np.float32], _ScalePerm1D[np.float32]])
assert_type(matrix_balance(f64_2d, separate=True), tuple[onp.Array2D[np.float64], _ScalePerm1D[np.float64]])
assert_type(matrix_balance(c64_2d, separate=True), tuple[onp.Array2D[np.complex64], _ScalePerm1D[np.complex64]])
assert_type(matrix_balance(c128_2d, separate=True), tuple[onp.Array2D[np.complex128], _ScalePerm1D[np.complex128]])

assert_type(matrix_balance(py_f_3d, separate=True), tuple[onp.Array3D[np.float64], _ScalePermND[np.float64]])
assert_type(matrix_balance(py_c_3d, separate=True), tuple[onp.Array3D[Any], _ScalePermND[Any]])
assert_type(matrix_balance(i8_3d, separate=True), tuple[onp.Array3D[np.float32], _ScalePermND[np.float32]])
assert_type(matrix_balance(i32_3d, separate=True), tuple[onp.Array3D[np.float64], _ScalePermND[np.float64]])
assert_type(matrix_balance(f32_3d, separate=True), tuple[onp.Array3D[np.float32], _ScalePermND[np.float32]])
assert_type(matrix_balance(f64_3d, separate=True), tuple[onp.Array3D[np.float64], _ScalePermND[np.float64]])
assert_type(matrix_balance(c64_3d, separate=True), tuple[onp.Array3D[np.complex64], _ScalePermND[np.complex64]])
assert_type(matrix_balance(c128_3d, separate=True), tuple[onp.Array3D[np.complex128], _ScalePermND[np.complex128]])
assert_type(matrix_balance(xp.eye(3)), tuple[Array, Array])
assert_type(matrix_balance(xp.eye(3), separate=True), tuple[Array, tuple[Array, Array]])

###
# matmul_toeplitz

assert_type(matmul_toeplitz(py_f_1d, py_f_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz(i32_1d, i32_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz(f32_1d, f32_1d), onp.ArrayND[np.float32])
assert_type(matmul_toeplitz(f64_1d, f64_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz((f64_1d, f64_1d), f64_1d), onp.Array1D[np.float64])
assert_type(matmul_toeplitz(py_c_1d, py_c_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz(c64_1d, c64_1d), onp.ArrayND[np.complex64])
assert_type(matmul_toeplitz(c128_1d, c128_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((c128_1d, c128_1d), c128_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz(f64_1d, c128_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(c128_1d, f64_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((f64_1d, c128_1d), f64_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((c128_1d, f64_1d), f64_1d), onp.Array1D[np.complex128])
assert_type(matmul_toeplitz((py_f_1d, py_c_1d), py_f_1d), onp.Array1D[np.complex128])

assert_type(matmul_toeplitz(f64_1d, f64_2d), onp.Array2D[np.float64])
assert_type(matmul_toeplitz(f64_2d, f64_1d), onp.Array2D[np.float64])
assert_type(matmul_toeplitz(c128_1d, c128_2d), onp.Array2D[np.complex128])
assert_type(matmul_toeplitz(c128_2d, c128_1d), onp.Array2D[np.complex128])
assert_type(matmul_toeplitz(f64_1d, c128_2d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(c128_2d, f64_1d), onp.Array2D[np.complex128])
assert_type(matmul_toeplitz((f64_1d, c128_1d), f64_2d), onp.Array2D[np.complex128])

assert_type(matmul_toeplitz(f64_1d, f64_3d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(f64_2d, f64_2d), onp.Array3D[np.float64])
assert_type(matmul_toeplitz(f64_2d, f64_3d), onp.Array3D[np.float64])
assert_type(matmul_toeplitz(f64_3d, f64_1d), onp.Array3D[np.float64])
assert_type(matmul_toeplitz(c128_1d, c128_3d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(c128_2d, c128_2d), onp.Array3D[np.complex128])
assert_type(matmul_toeplitz(c128_2d, c128_3d), onp.Array3D[np.complex128])
assert_type(matmul_toeplitz(c128_3d, c128_1d), onp.Array3D[np.complex128])

assert_type(matmul_toeplitz(f64_nd, f64_1d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(f64_1d, f64_nd), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(f64_3d, f64_2d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(c128_nd, c128_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(c128_1d, c128_nd), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(f64_nd, c128_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz((f64_nd, c128_nd), f64_1d), onp.ArrayND[np.complex128])
assert_type(matmul_toeplitz(i32_nd, i32_1d), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(i32_1d, i32_nd), onp.ArrayND[np.float64])
assert_type(matmul_toeplitz(f32_1d, f64_1d), onp.ArrayND[np.float64 | Any])
assert_type(matmul_toeplitz(i8_1d, i8_1d), onp.ArrayND[np.float64 | Any])
assert_type(matmul_toeplitz(i8_1d, c64_1d), onp.ArrayND[np.complex128 | Any])
assert_subtype[onp.Array2D[np.float32]](matmul_toeplitz(any_1d, any_2d))
assert_type(matmul_toeplitz((xp.ones(3), xp.ones(3)), xp.ones(3)), Array)
