from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from ._types import _ScalarType, _coo_arr, _coo_mat, _coo_vec
from scipy.sparse import coo_array, coo_matrix

###

_py_b_1d: list[bool]
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]
_py_i_2d: list[list[int]]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f32_nd: onp.ArrayND[np.float32]
_shape_nd: tuple[int, ...]
_dtype_any: np.dtype[Any]
_intp: np.intp
_intp_list: list[np.intp]
_range: range
_coo_3d: coo_array[_ScalarType, tuple[int, int, int]]
_coo_i64: coo_array[np.int64, tuple[int, int]]
_coo_f64: coo_array[np.float64, tuple[int, int]]
_coo_bool: coo_array[np.bool, tuple[int, int]]
_coo_c128: coo_array[np.complex128, tuple[int, int]]
_i32_1d: onp.Array1D[np.int32]
_i64_f64_1d: onp.Array1D[np.int64 | np.float64]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]
_bool_2d: onp.Array2D[np.bool]
_i_2d: onp.Array2D[np.intp]

###
# coo_array

assert_type(coo_array([True]), coo_array[np.bool, tuple[int]])
assert_type(coo_array([1]), coo_array[np.int_, tuple[int]])
assert_type(coo_array([1.0]), coo_array[np.float64, tuple[int]])
assert_type(coo_array([1j]), coo_array[np.complex128, tuple[int]])
assert_type(coo_array([[True]]), coo_array[np.bool, tuple[int, int]])
assert_type(coo_array([[1]]), coo_array[np.int_, tuple[int, int]])
assert_type(coo_array([[1.0]]), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array([[1.0, 0], [0, 2]]), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array([[1j]]), coo_array[np.complex128, tuple[int, int]])

assert_type(coo_array((2,)), coo_array[np.float64, tuple[int]])
assert_type(coo_array((2, 3)), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array((2, 3, 4)), coo_array[np.float64, onp.AtLeast3D])

assert_type(coo_array((2,), dtype=np.bool), coo_array[np.bool, tuple[int]])
assert_type(coo_array((2, 3), dtype=np.bool), coo_array[np.bool, tuple[int, int]])
assert_type(coo_array((2,), dtype=np.int64), coo_array[np.int64, tuple[int]])
assert_type(coo_array((2, 3), dtype=np.int64), coo_array[np.int64, tuple[int, int]])
assert_type(coo_array((2,), dtype=np.float64), coo_array[np.float64, tuple[int]])
assert_type(coo_array((2, 3), dtype=np.float64), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array((2,), dtype=np.complex128), coo_array[np.complex128, tuple[int]])
assert_type(coo_array((2, 3), dtype=np.complex128), coo_array[np.complex128, tuple[int, int]])
assert_type(coo_array((2, 3, 4), dtype=complex), coo_array[np.complex128, onp.AtLeast3D])

assert_type(coo_array((2,), dtype=np.int8), coo_array[np.int8, tuple[int]])
assert_type(coo_array((2, 3), dtype=np.int8), coo_array[np.int8, tuple[int, int]])
assert_type(coo_array((2, 3, 4), dtype=np.int8), coo_array[np.int8, onp.AtLeast3D])
assert_type(coo_array((2, 3), dtype=np.uint8), coo_array[np.uint8, tuple[int, int]])
assert_type(coo_array((2, 3), dtype=np.float32), coo_array[np.float32, tuple[int, int]])
assert_type(coo_array((2, 3), dtype=np.complex64), coo_array[np.complex64, tuple[int, int]])
assert_type(coo_array((2, 3, 4), dtype=np.complex64), coo_array[np.complex64, onp.AtLeast3D])

assert_type(coo_array(_py_i_1d, dtype=np.int8), coo_array[np.int8, tuple[int]])
assert_type(coo_array(_py_i_2d, dtype=np.int8), coo_array[np.int8, tuple[int, int]])
assert_type(coo_array((2, 3), None, np.float32), coo_array[np.float32, tuple[int, int]])
assert_type(coo_array((2, 3, 4), None, np.float32), coo_array[np.float32, onp.AtLeast3D])

assert_type(coo_array((_f64_1d, (_py_i_1d, _py_i_1d))), coo_array[np.float64])
assert_type(coo_array((_py_b_1d, (_py_i_1d, _py_i_1d))), coo_array[np.bool, tuple[int, int]])
assert_type(coo_array((_py_i_1d, (_py_i_1d, _py_i_1d))), coo_array[np.int_, tuple[int, int]])
assert_type(coo_array((_py_f_1d, (_py_i_1d, _py_i_1d))), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array((_py_c_1d, (_py_i_1d, _py_i_1d))), coo_array[np.complex128, tuple[int, int]])
assert_type(coo_array((_py_f_1d, (_py_i_1d, _py_i_1d)), shape=_py_i_1d), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array(_coo_arr, shape=_py_i_1d), coo_array[_ScalarType, tuple[int, int]])
assert_type(coo_array((_f64_1d, [_py_i_1d, _py_i_1d])), coo_array[np.float64])
assert_type(coo_array((_f32_1d, (_py_i_1d, _py_i_1d)), shape=_py_i_1d), coo_array[np.float32, tuple[int, int]])
assert_type(coo_array((_i32_1d, _i_2d)), coo_array[np.int32])
assert_type(coo_array((_i32_1d, (_f64_1d, _f64_1d)), shape=_py_i_1d), coo_array[np.int32, tuple[int, int]])
assert_type(coo_array((_i32_1d, [_f64_1d, _f64_1d]), shape=_py_i_1d), coo_array[np.int32, tuple[int, int]])
assert_type(coo_array((_i32_1d, (_i64_f64_1d, _i64_f64_1d)), shape=_py_i_1d), coo_array[np.int32, tuple[int, int]])

assert_type(coo_array((_f64_1d, (_py_i_1d,)), dtype=bool), coo_array[np.bool, tuple[int]])
assert_type(coo_array((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=bool), coo_array[np.bool, tuple[int, int]])
assert_type(coo_array((_f64_1d, (_py_i_1d,)), dtype=int), coo_array[np.int64, tuple[int]])
assert_type(coo_array((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=int), coo_array[np.int64, tuple[int, int]])
assert_type(coo_array((_f64_1d, (_py_i_1d,)), dtype=float), coo_array[np.float64, tuple[int]])
assert_type(coo_array((_f64_1d, (_f64_1d,)), shape=(2,), dtype=float), coo_array[np.float64, tuple[int]])
assert_type(coo_array((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=float), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array((_f64_1d, (_py_i_1d,)), dtype=complex), coo_array[np.complex128, tuple[int]])
assert_type(coo_array((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=complex), coo_array[np.complex128, tuple[int, int]])
assert_type(coo_array((_f64_1d, (_py_i_1d,)), dtype=np.float32), coo_array[np.float32, tuple[int]])
assert_type(coo_array((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=np.float32), coo_array[np.float32, tuple[int, int]])
assert_type(coo_array((_f64_1d, (_py_i_1d,)), None, np.float32), coo_array[np.float32, tuple[int]])
assert_type(coo_array((_f64_1d, (_py_i_1d, _py_i_1d)), None, np.float32), coo_array[np.float32, tuple[int, int]])

assert_type(coo_array(_f64_1d, dtype=np.float32), coo_array[np.float32, tuple[int]])
assert_type(coo_array(_coo_arr, dtype=np.float64), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array(_coo_arr, None, np.float64), coo_array[np.float64, tuple[int, int]])
assert_type(coo_array(_coo_vec, None, np.float64), coo_array[np.float64, tuple[int]])
assert_type(coo_array(_coo_3d, None, np.float64), coo_array[np.float64, tuple[int, int, int]])
assert_type(coo_array(_coo_arr, dtype=float), coo_array[Any, tuple[int, int]])
assert_subtype[coo_array[np.float64, tuple[int, int]]](coo_array((2, 3), dtype=_dtype_any))

assert_type(_coo_vec.count_nonzero(), np.intp)
assert_type(_coo_arr.count_nonzero(), np.intp)
assert_type(_coo_arr.count_nonzero(axis=0), onp.Array1D[np.intp])
# pyrefly: ignore [no-matching-overload]
_coo_vec.count_nonzero(axis=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]

# max (same as nanmax, min, and nanmin)
assert_type(_coo_arr.max(axis=0), coo_array[_ScalarType, tuple[int]])
assert_type(_coo_3d.max(axis=0), coo_array[_ScalarType] | Any)
assert_type(_coo_3d.max(axis=(0, 1)), coo_array[_ScalarType] | Any)
assert_type(_coo_arr.max(), _ScalarType)
assert_type(_coo_vec.max(axis=0), _ScalarType)

# argmax (same as argmin)
assert_type(_coo_arr.argmax(axis=0), onp.Array1D[np.intp])
assert_type(_coo_3d.argmax(axis=0), onp.ArrayND[np.intp] | Any)
assert_type(_coo_arr.argmax(), int)
assert_type(_coo_vec.argmax(axis=0), int)

# tensordot
assert_type(_coo_arr.tensordot(_coo_arr, axes=1), coo_array[_ScalarType] | Any)
assert_type(_coo_arr.tensordot(_coo_f64, axes=1), coo_array[np.float64] | Any)
assert_type(_coo_arr.tensordot(_coo_bool, axes=1), coo_array[_ScalarType] | Any)
assert_type(_coo_f64.tensordot(_f32_2d, axes=1), onp.ArrayND[np.float64] | Any)
assert_type(_coo_c128.tensordot(_c64_2d, axes=1), onp.ArrayND[np.complex128] | Any)
assert_type(_coo_arr.tensordot(_f64_2d, axes=1), onp.ArrayND[np.float64] | Any)
assert_type(_coo_arr.tensordot(_c128_2d, axes=1), onp.ArrayND[np.complex128] | Any)
assert_type(_coo_i64.tensordot(_py_i_2d, axes=1), onp.ArrayND[np.int64] | Any)
assert_type(_coo_i64.tensordot([[1, 2], [3, 4]], axes=1), onp.ArrayND[np.int64] | Any)
assert_type(_coo_f64.tensordot([[1j, 2j], [3j, 4j]], axes=1), onp.ArrayND[np.complex128] | Any)
assert_type(_coo_arr.tensordot(_f32_2d, axes=1), onp.ArrayND[_ScalarType] | Any)
assert_type(_coo_arr.tensordot([[True, False], [False, True]], axes=1), onp.ArrayND[_ScalarType] | Any)
assert_type(_coo_arr.tensordot(_py_i_2d, axes=1), onp.ArrayND[Any] | Any)
assert_type(_coo_arr.tensordot(_coo_arr, axes=[_py_i_1d, _py_i_1d]), coo_array[_ScalarType] | Any)

# __getitem__
assert_type(_coo_vec[_intp], _ScalarType)
assert_type(_coo_arr[_intp], coo_array[_ScalarType, tuple[int]])
assert_type(_coo_arr[_intp, _intp], _ScalarType)
assert_type(_coo_3d[_intp], coo_array[_ScalarType])
assert_type(_coo_3d[_intp, _intp, _intp], _ScalarType)
assert_type(_coo_vec[_i32_1d], coo_array[_ScalarType, tuple[int]])
assert_type(_coo_arr[_bool_2d], coo_array[_ScalarType])
assert_type(_coo_arr[_coo_arr > 0], coo_array[_ScalarType])
assert_type(_coo_arr[:, _i32_1d], coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr[0, :, None], coo_array[_ScalarType] | Any)
assert_type(_coo_arr[_py_i_2d, _i32_1d], coo_array[_ScalarType] | Any)
assert_type(_coo_3d[_intp, :], coo_array[_ScalarType])
assert_type(_coo_arr[[0, 1]], coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr[_intp_list], coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr[_intp:], coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr[_range], coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr[:, _intp_list], coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr[0, _range], coo_array[_ScalarType, tuple[int]])
assert_type(coo_array(_f32_nd)[0], coo_array[np.float32] | Any)

# __setitem__
_coo_arr[_intp] = 0
_coo_arr[_coo_arr > 0] = 0
_coo_arr[_py_i_2d, _i32_1d] = 0

# transpose
assert_type(_coo_3d.transpose((2, 0, 1)), coo_array[_ScalarType, tuple[int, int, int]])

###
# coo_matrix

assert_type(coo_matrix([[True]]), coo_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix([[1]]), coo_matrix[np.int_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix([[1.0]]), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix([[1j]]), coo_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix(_py_i_1d), coo_matrix[np.int_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix(_coo_mat, dtype=np.float64), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(coo_matrix((_f64_1d, (_py_i_1d, _py_i_1d))), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_py_b_1d, (_py_i_1d, _py_i_1d))), coo_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_py_i_1d, (_py_i_1d, _py_i_1d))), coo_matrix[np.int_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_py_f_1d, (_py_i_1d, _py_i_1d))), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_py_c_1d, (_py_i_1d, _py_i_1d))), coo_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_f64_1d, (_py_i_1d, _py_i_1d)), shape=_shape_nd), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_f64_1d, [_py_i_1d, _py_i_1d])), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_i32_1d, _i_2d)), coo_matrix[np.int32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(coo_matrix((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=float), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=bool), coo_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_f64_1d, (_py_i_1d, _py_i_1d)), dtype=np.float32), coo_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((_f64_1d, (_py_i_1d, _py_i_1d)), None, np.float32), coo_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(coo_matrix((2, 3)), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.bool), coo_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.int64), coo_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.float64), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.complex128), coo_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.int8), coo_matrix[np.int8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.uint8), coo_matrix[np.uint8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.float32), coo_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=np.complex64), coo_matrix[np.complex64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix((2, 3), dtype=int), coo_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coo_matrix(_shape_nd), coo_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# .getnnz() (only matrix)
assert_type(_coo_mat.getnnz(), int)
assert_type(_coo_mat.getnnz(0), onp.Array1D[np.intp])
