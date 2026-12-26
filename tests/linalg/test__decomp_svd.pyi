from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import diagsvd, null_space, orth, subspace_angles, svd, svdvals

###

_py_f_1d: list[float]
_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]
_py_c_2d: list[list[complex]]

_f32: np.float32

_bool_nd: onp.ArrayND[np.bool]
_i8_nd: onp.ArrayND[np.int8]
_i16_nd: onp.ArrayND[np.int16]
_i32_nd: onp.ArrayND[np.int32]
_i64_nd: onp.ArrayND[np.int64]
_f16_nd: onp.ArrayND[np.float16]
_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_f80_nd: onp.ArrayND[np.float128]
_c64_nd: onp.ArrayND[np.complex64]
_c128_nd: onp.ArrayND[np.complex128]
_c160_nd: onp.ArrayND[np.complex256]
_f_nd: onp.ArrayND[np.float32 | np.float64]
_n_nd: onp.ArrayND[npc.number]

_bool_2d: onp.Array2D[np.bool]
_i8_2d: onp.Array2D[np.int8]
_i16_2d: onp.Array2D[np.int16]
_i32_2d: onp.Array2D[np.int32]
_i64_2d: onp.Array2D[np.int64]
_f16_2d: onp.Array2D[np.float16]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]

_f32_3d: onp.Array3D[np.float32]
_f64_3d: onp.Array3D[np.float64]

###

# svd

assert_type(svd(_py_i_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(svd(_py_f_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(svd(_py_c_2d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(svd(_bool_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(svd(_i8_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(svd(_f16_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(svd(_f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(svd(_f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(svd(_f80_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(svd(_c64_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(svd(_c128_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(svd(_c160_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(svd(_f_nd), tuple[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any]])

assert_type(svd(_py_i_2d, compute_uv=False), onp.ArrayND[np.float64])
assert_type(svd(_py_f_2d, compute_uv=False), onp.ArrayND[np.float64])
assert_type(svd(_py_c_2d, compute_uv=False), onp.ArrayND[np.float64])
assert_type(svd(_bool_nd, compute_uv=False), onp.ArrayND[np.float32])
assert_type(svd(_i8_nd, compute_uv=False), onp.ArrayND[np.float32])
assert_type(svd(_f16_nd, compute_uv=False), onp.ArrayND[np.float32])
assert_type(svd(_f32_nd, compute_uv=False), onp.ArrayND[np.float32])
assert_type(svd(_f64_nd, compute_uv=False), onp.ArrayND[np.float64])
assert_type(svd(_f80_nd, compute_uv=False), onp.ArrayND[np.float64])
assert_type(svd(_c64_nd, compute_uv=False), onp.ArrayND[np.float32])
assert_type(svd(_c128_nd, compute_uv=False), onp.ArrayND[np.float64])
assert_type(svd(_c160_nd, compute_uv=False), onp.ArrayND[np.float64])
assert_type(svd(_f_nd, compute_uv=False), onp.ArrayND[np.float64 | Any])
assert_type(svd(_n_nd, compute_uv=False), onp.ArrayND[np.float64 | Any])
assert_type(svd(xp.eye(3)), tuple[Array, Array, Array])
assert_type(svd(xp.eye(3), compute_uv=False), Array)

# svdvals

assert_type(svdvals(_bool_nd), onp.ArrayND[np.float32])
assert_type(svdvals(_i8_nd), onp.ArrayND[np.float32])
assert_type(svdvals(_i16_nd), onp.ArrayND[np.float32])
assert_type(svdvals(_i32_nd), onp.ArrayND[np.float64])
assert_type(svdvals(_i64_nd), onp.ArrayND[np.float64])
assert_type(svdvals(_f16_nd), onp.ArrayND[np.float32])
assert_type(svdvals(_f32_nd), onp.ArrayND[np.float32])
assert_type(svdvals(_f64_nd), onp.ArrayND[np.float64])
assert_type(svdvals(_c64_nd), onp.ArrayND[np.float32])
assert_type(svdvals(_c128_nd), onp.ArrayND[np.float64])
assert_type(svdvals(_py_f_2d), onp.ArrayND[np.float64])
assert_type(svdvals(_py_c_2d), onp.ArrayND[np.float64])
assert_type(svdvals(xp.eye(3)), Array)

# diagsvd

assert_type(diagsvd(_f64_nd, 3, 4), onp.ArrayND[np.float64])
assert_type(diagsvd(_f32_nd, 3, 4), onp.ArrayND[np.float32])
assert_type(diagsvd(_c128_nd, 3, 4), onp.ArrayND[np.complex128])
assert_type(diagsvd([True, False], 2, 3), onp.ArrayND[np.bool])  # type: ignore[assert-type]  # mypy bug
assert_type(diagsvd([1, 2], 2, 3), onp.ArrayND[np.intp])  # type: ignore[assert-type]  # mypy bug
assert_type(diagsvd([1.0, 2.0], 2, 3), onp.ArrayND[np.float64])  # type: ignore[assert-type]  # mypy bug
assert_type(diagsvd(xp.ones(3), 3, 3), Array)

# orth

assert_type(orth(1.0), onp.Array2D[np.float64])
assert_type(orth(1j), onp.Array2D[np.complex128])
assert_type(orth(_f32), onp.Array2D[np.float32])
assert_type(orth(_f64_nd), onp.Array2D[np.float64])
assert_type(orth(_py_f_1d), onp.Array2D[np.float64])
assert_type(orth(_py_f_2d), onp.Array2D[np.float64])
assert_type(orth(_py_c_2d), onp.Array2D[np.complex128])
assert_type(orth(_f32_nd), onp.Array2D[np.float32])
assert_type(orth(_f32_nd, rcond=_f32), onp.Array2D[np.float32])
assert_type(orth(_c64_nd), onp.Array2D[np.complex64])
assert_type(orth(_f80_nd), onp.Array2D[np.float64])
assert_type(orth(_c160_nd), onp.Array2D[np.complex128])
assert_type(orth(_i8_nd), onp.Array2D[np.float64 | Any])
assert_type(orth(_f64_nd, overwrite_a=True, check_finite=False, lapack_driver="gesvd"), onp.Array2D[np.float64])
orth(_py_f_3d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType,reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(orth(xp.eye(3)), Array)

# null_space

assert_type(null_space(1.0), onp.Array2D[np.float64])
assert_type(null_space(1j), onp.Array2D[np.complex128])
assert_type(null_space(_f32), onp.Array2D[np.float32])
assert_type(null_space(_f64_nd), onp.Array2D[np.float64])
assert_type(null_space(_py_f_1d), onp.Array2D[np.float64])
assert_type(null_space(_py_f_2d), onp.Array2D[np.float64])
assert_type(null_space(_py_c_2d), onp.Array2D[np.complex128])
assert_type(null_space(_f32_nd), onp.Array2D[np.float32])
assert_type(null_space(_f32_nd, rcond=_f32), onp.Array2D[np.float32])
assert_type(null_space(_c64_nd), onp.Array2D[np.complex64])
assert_type(null_space(_f80_nd), onp.Array2D[np.float64])
assert_type(null_space(_c160_nd), onp.Array2D[np.complex128])
assert_type(null_space(_i8_nd), onp.Array2D[np.float64 | Any])
null_space(_py_f_3d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType,reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(null_space(xp.eye(3)), Array)

# subspace_angles

assert_type(subspace_angles(_bool_2d, _bool_2d), onp.Array1D[np.float32])
assert_type(subspace_angles(_i8_2d, _i8_2d), onp.Array1D[np.float32])
assert_type(subspace_angles(_i16_2d, _i16_2d), onp.Array1D[np.float32])
assert_type(subspace_angles(_i32_2d, _i32_2d), onp.Array1D[np.float64])
assert_type(subspace_angles(_i64_2d, _i64_2d), onp.Array1D[np.float64])
assert_type(subspace_angles(_f16_2d, _f16_2d), onp.Array1D[np.float32])
assert_type(subspace_angles(_f32_2d, _f32_2d), onp.Array1D[np.float32])
assert_type(subspace_angles(_f64_2d, _f64_2d), onp.Array1D[np.float64])
assert_type(subspace_angles(_c64_2d, _c64_2d), onp.Array1D[np.float32])
assert_type(subspace_angles(_c128_2d, _c128_2d), onp.Array1D[np.float64])
assert_type(subspace_angles(_py_f_2d, _py_f_2d), onp.Array1D[np.float64])
assert_type(subspace_angles(_py_c_2d, _py_c_2d), onp.Array1D[np.float64])
assert_type(subspace_angles(_f32_2d, _f64_2d), onp.Array1D[np.float64])
assert_type(subspace_angles(_f64_3d, _f64_3d), onp.ArrayND[np.float64])
assert_type(subspace_angles(_f32_3d, _f64_3d), onp.ArrayND[np.float64])
assert_type(subspace_angles(_f32_3d, _f32_3d), onp.ArrayND[np.float32])
assert_subtype[onp.ArrayND[np.float64]](subspace_angles(_f64_nd, _f64_2d))
assert_subtype[onp.ArrayND[np.float64]](subspace_angles(_f64_2d, _f64_nd))
assert_subtype[onp.ArrayND[np.float32]](subspace_angles(_f32_nd, _f32_2d))
assert_subtype[onp.ArrayND[np.float32]](subspace_angles(_f32_2d, _f32_nd))
assert_type(subspace_angles(xp.eye(3), xp.eye(3)), Array)
