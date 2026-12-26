# type-tests for `linalg/_decomp_ldl.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array

from scipy.linalg import ldl

###
# Input arrays

_py_int_2d: list[list[int]]
_py_float_2d: list[list[float]]
_py_complex_2d: list[list[op.JustComplex]]

_i16_2d: onp.Array2D[np.int16]
_i64_2d: onp.Array2D[np.int64]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f80_2d: onp.Array2D[np.float128]

_c64_2d: onp.Array2D[np.complex64]
_c64_3d: onp.Array3D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]
_c128_3d: onp.Array3D[np.complex128]
_c160_2d: onp.Array2D[np.complex256]
_c_2d: onp.Array2D[np.complex64 | np.complex128]

_f_2d: onp.Array2D[np.float32 | np.float64]
_inexact_3d: onp.Array3D[npc.inexact]

###
# ldl

# -> float32
assert_type(ldl(_i16_2d), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array1D[np.int32]])
assert_type(ldl(_f32_2d), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array1D[np.int32]])
assert_type(ldl(_f32_3d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], onp.ArrayND[np.int32]])

# -> float64
assert_type(ldl(_py_float_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(ldl(_f64_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(ldl(_f64_2d, lower=0), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(ldl(_f64_3d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.int32]])
assert_type(ldl(_py_int_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(ldl(_i64_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array1D[np.int32]])
assert_type(ldl(_f80_2d), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array1D[np.int32]])

# -> complex64
assert_type(ldl(_c64_2d), tuple[onp.Array2D[np.complex64], onp.Array2D[np.complex64], onp.Array1D[np.int32]])
assert_type(ldl(_c64_3d), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64], onp.ArrayND[np.int32]])

# -> complex128
assert_type(ldl(_py_complex_2d), tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array1D[np.int32]])
assert_type(ldl(_c128_2d), tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array1D[np.int32]])
assert_type(ldl(_c160_2d), tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array1D[np.int32]])
assert_type(ldl(_c128_3d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], onp.ArrayND[np.int32]])

# -> complex64 | complex128
assert_type(
    ldl(_c_2d), tuple[onp.Array2D[np.complex64 | np.complex128], onp.Array2D[np.complex64 | np.complex128], onp.Array1D[np.int32]]
)

# -> float64 | Any
assert_type(ldl(_f_2d), tuple[onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any], onp.Array1D[np.int32]])
assert_type(ldl(_inexact_3d), tuple[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int32]])
assert_type(ldl(xp.eye(3)), tuple[Array, Array, Array])
