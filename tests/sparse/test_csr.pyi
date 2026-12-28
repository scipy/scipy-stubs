from typing import Any, Literal, SupportsIndex, assert_type

import numpy as np
import optype.numpy as onp

from ._types import _ScalarType, _csr_arr, _csr_mat, _csr_vec
from scipy.sparse import coo_array, csc_array, csc_matrix, csr_array, csr_matrix, isspmatrix

###

_py_b_1d: list[bool]
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]

_py_b_2d: list[list[bool]]
_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

_f32_list: list[np.float32]
_f32_1d: onp.Array1D[np.float32]
_f32_nd: onp.ArrayND[np.float32]
_i32_1d: onp.Array1D[np.int32]
_i32_nd: onp.ArrayND[np.int32]
_bool_2d: onp.Array2D[np.bool]
_bool_xd: np.ndarray[tuple[int, ...], np.dtype[np.bool]]
_i_2d: onp.Array2D[np.intp]

_i64: np.int64
_intp: np.intp
_index: SupportsIndex
_float_opt: type[float] | None
_shape_nd: tuple[int, ...]
_ixs: tuple[slice | int, ...]
_idx: tuple[int, ...]

###
# NOTE: Keep these tests in sync with the `dok` tests.

# pyrefly: ignore [no-matching-overload]
csr_array(1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
csr_matrix(1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]

assert_type(csr_array((2,)), csr_array[np.float64, tuple[int]])
assert_type(csr_array((2, 3)), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array(_shape_nd), csr_array[np.float64, tuple[Any, ...]])
assert_type(csr_array((2,), dtype=np.bool), csr_array[np.bool, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.bool), csr_array[np.bool, tuple[int, int]])
assert_type(csr_array((2,), dtype=bool), csr_array[np.bool, tuple[int]])
assert_type(csr_array((2, 3), dtype=bool), csr_array[np.bool, tuple[int, int]])
assert_type(csr_array((2,), dtype="bool"), csr_array[np.bool, tuple[int]])
assert_type(csr_array((2, 3), dtype="bool"), csr_array[np.bool, tuple[int, int]])
assert_type(csr_array((2,), dtype=np.int64), csr_array[np.int64, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.int64), csr_array[np.int64, tuple[int, int]])
assert_type(csr_array((2,), dtype=int), csr_array[np.int64, tuple[int]])
assert_type(csr_array((2, 3), dtype=int), csr_array[np.int64, tuple[int, int]])
assert_type(csr_array((2, 3), None, int), csr_array[np.int64, tuple[int, int]])
assert_type(csr_array((2,), dtype="int"), csr_array[np.int64, tuple[int]])
assert_type(csr_array((2, 3), dtype="int"), csr_array[np.int64, tuple[int, int]])
assert_type(csr_array((2,), dtype=np.float64), csr_array[np.float64, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.float64), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array((2,), dtype=float), csr_array[np.float64, tuple[int]])
assert_type(csr_array((2, 3), dtype=float), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array((2,), dtype="float"), csr_array[np.float64, tuple[int]])
assert_type(csr_array((2, 3), dtype="float"), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array((2,), dtype=np.complex128), csr_array[np.complex128, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.complex128), csr_array[np.complex128, tuple[int, int]])
assert_type(csr_array((2,), dtype=complex), csr_array[np.complex128, tuple[int]])
assert_type(csr_array((2, 3), dtype=complex), csr_array[np.complex128, tuple[int, int]])
assert_type(csr_array((2,), dtype="complex"), csr_array[np.complex128, tuple[int]])
assert_type(csr_array((2, 3), dtype="complex"), csr_array[np.complex128, tuple[int, int]])
assert_type(csr_array((2,), dtype=np.int8), csr_array[np.int8, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.int8), csr_array[np.int8, tuple[int, int]])
assert_type(csr_array((2,), dtype=np.uint8), csr_array[np.uint8, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.uint8), csr_array[np.uint8, tuple[int, int]])
assert_type(csr_array((2,), dtype=np.float32), csr_array[np.float32, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.float32), csr_array[np.float32, tuple[int, int]])
assert_type(csr_array((2,), dtype=np.complex64), csr_array[np.complex64, tuple[int]])
assert_type(csr_array((2, 3), dtype=np.complex64), csr_array[np.complex64, tuple[int, int]])
assert_type(csr_matrix((2, 3)), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.bool), csr_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.int64), csr_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.float64), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.complex128), csr_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.int8), csr_matrix[np.int8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.uint8), csr_matrix[np.uint8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.float32), csr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=np.complex64), csr_matrix[np.complex64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((2, 3), dtype=int), csr_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_shape_nd), csr_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(csr_array(_py_b_1d), csr_array[np.bool, tuple[int]])
assert_type(csr_array(_py_i_1d), csr_array[np.int64, tuple[int]])
assert_type(csr_array(_py_f_1d), csr_array[np.float64, tuple[int]])
assert_type(csr_array(_py_c_1d), csr_array[np.complex128, tuple[int]])

assert_type(csr_array(_py_b_2d), csr_array[np.bool, tuple[int, int]])
assert_type(csr_array(_py_i_2d), csr_array[np.int64, tuple[int, int]])
assert_type(csr_array(_py_f_2d), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array(_py_c_2d), csr_array[np.complex128, tuple[int, int]])
assert_type(csr_array([[_i64, 0], [0, 1]]), csr_array[np.int64, tuple[int, int]])
assert_type(csr_array([[1.0, 0], [0, 2]]), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array([[0, 1j], [1, 0]]), csr_array[np.complex128, tuple[int, int]])

assert_type(csr_matrix(_py_b_2d), csr_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_py_i_2d), csr_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_py_f_2d), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_py_c_2d), csr_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_py_i_1d), csr_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(csr_array(_py_f_2d, shape=_py_i_1d), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array(_py_f_1d, shape=(1, 2)), csr_array[Any, tuple[int, int]])
assert_type(csr_array(_py_c_1d, shape=(1, 2)), csr_array[Any, tuple[int, int]])
assert_type(csr_matrix(_py_f_2d, shape=_shape_nd), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(csr_array(_csr_vec, dtype=np.float64), csr_array[np.float64, tuple[int]])
assert_type(csr_array(_csr_arr, dtype=np.float64), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array(_csr_arr, dtype=float), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array(_f32_nd, dtype=np.float64), csr_array[np.float64, tuple[Any, ...]])
assert_type(csr_array(_f32_nd, dtype=float), csr_array[np.float64, tuple[Any, ...]])
assert_type(csr_array(_i_2d, dtype=_float_opt), csr_array[Any])
assert_type(csr_matrix(_f32_list, dtype=np.float32), csr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_py_f_1d, None, np.float32), csr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_f32_nd, dtype=np.float64), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix(_csr_mat, dtype=np.float64), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# https://github.com/scipy/scipy-stubs/issues/1060

assert_type(csr_array((_f32_nd, (_py_i_1d, _py_i_1d))), csr_array[np.float32])
assert_type(csr_array((_f32_1d, (_py_i_1d, _py_i_1d))), csr_array[np.float32])
assert_type(csr_array((_py_b_1d, (_py_i_1d, _py_i_1d))), csr_array[np.bool])
assert_type(csr_array((_py_i_1d, (_py_i_1d, _py_i_1d))), csr_array[np.int64])
assert_type(csr_array((_py_f_1d, (_py_i_1d, _py_i_1d))), csr_array[np.float64])
assert_type(csr_array((_py_c_1d, (_py_i_1d, _py_i_1d))), csr_array[np.complex128])
assert_type(csr_array((_f32_1d, [_py_i_1d, _py_i_1d])), csr_array[np.float32])
assert_type(csr_array((_f32_1d, (_f32_1d, _f32_1d)), shape=(2, 3)), csr_array[np.float32])
assert_type(csr_array((_f32_1d, [_f32_1d, _f32_1d]), shape=(2, 3)), csr_array[np.float32])
assert_type(csr_array((_f32_1d, _f32_1d, _f32_1d)), csr_array[np.float32])
assert_type(csr_array((_i32_1d, _i_2d)), csr_array[np.int32])
assert_type(csr_array((_f32_1d, _i32_1d, _i32_1d)), csr_array[np.float32])
# pyrefly: ignore [no-matching-overload]
csr_array((_py_b_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
csr_array((_py_i_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
csr_array((_py_f_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
csr_array((_py_c_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]

assert_type(csr_array((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=float), csr_array[np.float64, tuple[int, int]])
assert_type(csr_array((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=bool), csr_array[np.bool, tuple[int, int]])
assert_type(csr_array((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=int), csr_array[np.int64, tuple[int, int]])
assert_type(csr_array((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=complex), csr_array[np.complex128, tuple[int, int]])
assert_type(csr_array((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=np.int8), csr_array[np.int8, tuple[int, int]])
assert_type(csr_array((_py_i_1d, (_py_i_1d, _py_i_1d)), dtype=np.float32), csr_array[np.float32, tuple[int, int]])
assert_type(csr_array((_py_i_1d, (_py_i_1d, _py_i_1d)), dtype=float), csr_array[Any, tuple[int, int]])

assert_type(csr_matrix((_f32_nd, (_py_i_1d, _py_i_1d))), csr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_f32_1d, (_py_i_1d, _py_i_1d))), csr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_py_b_1d, (_py_i_1d, _py_i_1d))), csr_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_py_i_1d, (_py_i_1d, _py_i_1d))), csr_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_py_f_1d, (_py_i_1d, _py_i_1d))), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_py_c_1d, (_py_i_1d, _py_i_1d))), csr_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_f32_1d, [_py_i_1d, _py_i_1d])), csr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_i32_1d, _i_2d)), csr_matrix[np.int32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
# pyrefly: ignore [no-matching-overload]
csr_matrix((_py_b_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
csr_matrix((_py_i_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
csr_matrix((_py_f_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
csr_matrix((_py_c_2d, (_py_i_1d, _py_i_1d)))  # type: ignore[type-var] # pyright: ignore[reportArgumentType, reportCallIssue]

assert_type(csr_matrix((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=float), csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=bool), csr_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_f32_1d, (_py_i_1d, _py_i_1d)), dtype=np.int8), csr_matrix[np.int8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(csr_matrix((_f32_1d, (_py_i_1d, _py_i_1d)), None, np.int8), csr_matrix[np.int8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# CSR-specific tests

type _Index1D = onp.Array1D[np.intp]

# .format
assert_type(_csr_arr.format, Literal["csr"])
assert_type(_csr_mat.format, Literal["csr"])

# .ndim
assert_type(_csr_arr.ndim, Literal[1, 2])
assert_type(_csr_mat.ndim, Literal[2])

# .count_nonzero() (defined in `_csr_base`), so no need to check for `csr_matrix`
assert_type(_csr_vec.count_nonzero(), np.intp)
assert_type(_csr_arr.count_nonzero(), np.intp)
assert_type(_csr_vec.count_nonzero(0), np.intp)
assert_type(_csr_arr.count_nonzero(0), onp.Array1D[np.intp | Any])
assert_type(_csr_vec.count_nonzero(axis=0), np.intp)
assert_type(_csr_arr.count_nonzero(axis=0), onp.Array1D[np.intp | Any])

# max (same as nanmax, min, and nanmin)
assert_type(csr_array(_f32_nd).max(axis=0), coo_array[np.float32] | Any)

# argmax (same as argmin)
assert_type(csr_array(_f32_nd).argmax(axis=0), onp.ArrayND[np.intp] | Any)

# .getnnz() (only matrix)
assert_type(_csr_mat.getnnz(), int)
assert_type(_csr_mat.getnnz(None), int)
assert_type(_csr_mat.getnnz(1), onp.Array1D[np.int32 | Any])
assert_type(_csr_mat.getnnz(0), _Index1D)
assert_type(_csr_mat.getnnz(-1), onp.Array1D[np.int32 | Any])
assert_type(_csr_mat.getnnz(-2), _Index1D)
# pyrefly: ignore [no-matching-overload]
_csr_mat.getnnz(2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
_csr_mat.getnnz(-3)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]

assert_type(isspmatrix(_csr_arr), bool)
assert_type(isspmatrix(_csr_mat), bool)
assert_type(isspmatrix(object()), bool)

# __getitem__
assert_type(_csr_vec[0], _ScalarType)
assert_type(_csr_vec[()], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[:], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[...], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[_py_b_1d], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[_py_i_1d], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[_csr_vec > 0], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[0, None], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[None, 0], csr_array[_ScalarType, tuple[int]])
assert_type(_csr_vec[None], coo_array[_ScalarType, tuple[int, int]])
assert_type(csr_array(_f32_nd)[0], coo_array[np.float32, tuple[int]] | Any)

# pyrefly: ignore [bad-index]
_csr_arr[None]  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(_csr_arr[0, 0], _ScalarType)
assert_type(_csr_arr[0], coo_array[_ScalarType, tuple[int]])
assert_type(_csr_arr[0,], coo_array[_ScalarType, tuple[int]])
assert_type(_csr_arr[0, _py_i_1d], coo_array[_ScalarType, tuple[int]])
assert_type(_csr_arr[_py_i_1d, 0], coo_array[_ScalarType, tuple[int]])
assert_type(_csr_arr[()], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[:], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[...], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[_py_b_1d], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[_py_i_1d], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[:, _csr_vec > 0], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[_csr_vec > 0, :], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[0, None], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[None, 0], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[_py_i_1d, _py_i_1d], np.ndarray[tuple[int], np.dtype[_ScalarType]])
assert_type(_csr_arr[_i_2d, _i_2d], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[_csr_arr > 0], onp.Array1D[_ScalarType])
assert_type(_csr_arr[_bool_2d], onp.Array1D[_ScalarType])

# pyrefly: ignore [bad-index]
_csr_mat[None]  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(_csr_mat[0, 0], _ScalarType)
assert_type(_csr_mat[0], csr_matrix[_ScalarType])
assert_type(_csr_mat[0, _py_i_1d], csr_matrix[_ScalarType])
assert_type(_csr_mat[_py_i_1d, 0], csr_matrix[_ScalarType])
assert_type(_csr_mat[()], csr_matrix[_ScalarType])
assert_type(_csr_mat[:], csr_matrix[_ScalarType])
assert_type(_csr_mat[...], csr_matrix[_ScalarType])
assert_type(_csr_mat[_py_b_1d], csr_matrix[_ScalarType])
assert_type(_csr_mat[_py_i_1d], csr_matrix[_ScalarType])
assert_type(_csr_mat[0, None], csr_matrix[_ScalarType])
assert_type(_csr_mat[None, 0], csr_matrix[_ScalarType])
assert_type(_csr_mat[_py_i_1d, _py_i_1d], np.matrix[tuple[int, int], np.dtype[_ScalarType]])
assert_type(_csr_mat[_i_2d, _i_2d], csr_matrix[_ScalarType])
assert_type(_csr_mat[_csr_mat > 0], onp.Matrix[_ScalarType])

assert_type(_csr_arr[_ixs], Any)
assert_type(_csr_arr[_bool_xd], Any)
assert_type(_csr_arr[_idx], Any)
assert_type(_csr_arr[_i32_nd[:, None], _i32_1d], Any)
assert_type(_csr_vec[:, None], Any)
assert_type(_csr_arr[0, :, None], Any)
assert_type(_csr_arr[_py_i_2d, _py_i_1d], Any)
assert_type(_csr_vec[_intp], _ScalarType)
assert_type(_csr_arr[_intp, _intp], _ScalarType)
assert_type(_csr_arr[_intp], coo_array[_ScalarType, tuple[int]])
assert_type(_csr_mat[_intp], csr_matrix[_ScalarType])
assert_type(_csr_arr[_intp:_intp], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[_index:], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[_intp:_intp, _intp:_intp], csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr[0, _intp:_intp], coo_array[_ScalarType, tuple[int]])
assert_type(_csr_mat[0, _intp:_intp], csr_matrix[_ScalarType])

# __setitem__
_csr_vec[_intp] = 0
_csr_vec[1:3] = 0
_csr_vec[_py_i_1d] = _py_f_1d
_csr_arr[_intp] = 0
_csr_arr[:, _csr_vec > 0] = 1
_csr_arr[_py_i_2d, _py_i_1d] = 1

# T
assert_type(_csr_vec.T, csr_array[_ScalarType, tuple[int]])
assert_type(_csr_arr.T, csc_array[_ScalarType])
assert_type(_csr_mat.T, csc_matrix[_ScalarType])

# mT
assert_type(_csr_arr.mT, csc_array[_ScalarType])
assert_type(_csr_mat.mT, csc_matrix[_ScalarType])

# transpose
assert_type(_csr_vec.transpose(), csr_array[_ScalarType, tuple[int]])
assert_type(_csr_arr.transpose(), csc_array[_ScalarType])
assert_type(_csr_mat.transpose(), csc_matrix[_ScalarType])

# sum
_csr_arr_any: csr_array[Any]
_csr_arr_bool: csr_array[np.bool]
_csr_arr_i8: csr_array[np.int8]
_csr_arr_u8: csr_array[np.uint8]
_csr_arr_f32: csr_array[np.float32]

assert_type(_csr_arr_any.sum(), Any)
assert_type(_csr_arr_bool.sum(), np.int_)
assert_type(_csr_arr_i8.sum(), np.int_)
assert_type(_csr_arr_u8.sum(), np.uint64)
assert_type(_csr_arr_f32.sum(), np.float32)

assert_type(_csr_arr_any.sum(0), onp.Array1D[Any])
assert_type(_csr_arr_bool.sum(0), onp.Array1D[np.int_])
assert_type(_csr_arr_i8.sum(0), onp.Array1D[np.int_])
assert_type(_csr_arr_u8.sum(0), onp.Array1D[np.uint64])
assert_type(_csr_arr_f32.sum(0), onp.Array1D[np.float32])

_csr_arr_c64: csr_array[np.complex64]
assert_type(_csr_arr_any.mean(), Any)
assert_type(_csr_arr_bool.mean(), np.float64)
assert_type(_csr_arr_i8.mean(), np.float64)
assert_type(_csr_arr_u8.mean(), np.float64)
assert_type(_csr_arr_f32.mean(), np.float32)
assert_type(_csr_arr_c64.mean(), np.complex64)
assert_type(_csr_arr_i8.mean(0), onp.Array1D[np.float64])
assert_type(_csr_arr_any.mean(0), onp.Array1D[Any])
