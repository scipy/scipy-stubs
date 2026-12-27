from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from ._types import _ScalarType, _dok_arr, _dok_mat, _dok_vec
from scipy.sparse import csr_array, dok_array, dok_matrix
from scipy.sparse._coo import coo_array

###

_py_b_1d: list[bool]
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]

_py_b_2d: list[list[bool]]
_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]
_f64_list: list[onp.Array1D[np.float64]]

_i64: np.int64
_dtype_any: np.dtype[Any]
_i64_2d: onp.Array2D[np.int64]
_shape_nd: tuple[int, ...]
_idx: tuple[int, ...]
_dict_2d: dict[tuple[int, int], float]
_keys_1d: list[int]
_intp_list: list[np.intp]
_keys_2d: list[tuple[int, int]]
_keys_any: list[Any]

_dok_c64: dok_array[np.complex64, tuple[int, int]]
_dok_c128: dok_array[np.complex128, tuple[int, int]]

###
# NOTE: Keep these tests in sync with the `csr` tests.

# pyrefly: ignore [no-matching-overload]
dok_array(1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
dok_matrix(1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]

assert_type(dok_array((2,)), dok_array[np.float64, tuple[int]])
assert_type(dok_array((2, 3)), dok_array[np.float64, tuple[int, int]])
assert_type(dok_array((_i64, _i64)), dok_array[np.float64, tuple[int, int]])
assert_type(dok_array(_shape_nd), dok_array[Any, tuple[Any, ...]])
assert_type(dok_matrix((2, 3)), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(dok_array((2,), dtype=np.bool), dok_array[np.bool, tuple[int]])
assert_type(dok_array((2, 3), dtype=np.bool), dok_array[np.bool, tuple[int, int]])
assert_type(dok_array((2,), dtype=np.int64), dok_array[np.int64, tuple[int]])
assert_type(dok_array((2, 3), dtype=np.int64), dok_array[np.int64, tuple[int, int]])
assert_type(dok_array((2,), dtype=np.float64), dok_array[np.float64, tuple[int]])
assert_type(dok_array((2, 3), dtype=np.float64), dok_array[np.float64, tuple[int, int]])
assert_type(dok_array((2,), dtype=np.complex128), dok_array[np.complex128, tuple[int]])
assert_type(dok_array((2, 3), dtype=np.complex128), dok_array[np.complex128, tuple[int, int]])
assert_type(dok_array((2,), dtype=np.int8), dok_array[np.int8, tuple[int]])
assert_type(dok_array((2, 3), dtype=np.int8), dok_array[np.int8, tuple[int, int]])
assert_type(dok_array((2, 3), dtype=np.uint8), dok_array[np.uint8, tuple[int, int]])
assert_type(dok_array((2, 3), dtype=np.float32), dok_array[np.float32, tuple[int, int]])
assert_type(dok_array((2, 3), dtype=np.complex64), dok_array[np.complex64, tuple[int, int]])
assert_type(dok_array((2, 3), None, np.float32), dok_array[np.float32, tuple[int, int]])
assert_subtype[dok_array[np.float64, tuple[int, int]]](dok_array((2, 3), dtype=_dtype_any))

assert_type(dok_matrix((2, 3), dtype=np.bool), dok_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=_dtype_any), dok_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=np.int64), dok_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=np.float64), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=np.complex128), dok_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=np.int8), dok_matrix[np.int8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=np.float32), dok_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=np.complex64), dok_matrix[np.complex64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix((2, 3), dtype=int), dok_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix(_shape_nd), dok_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(dok_array(_py_b_1d), dok_array[np.bool, tuple[int]])
assert_type(dok_array(_py_i_1d), dok_array[np.int64, tuple[int]])
assert_type(dok_array(_py_f_1d), dok_array[np.float64, tuple[int]])
assert_type(dok_array(_py_c_1d), dok_array[np.complex128, tuple[int]])

assert_type(dok_array(_py_b_2d), dok_array[np.bool, tuple[int, int]])
assert_type(dok_array(_py_i_2d), dok_array[np.int64, tuple[int, int]])
assert_type(dok_array(_py_f_2d), dok_array[np.float64, tuple[int, int]])
assert_subtype[dok_array[np.float64]](dok_array([[1.0, 0], [0, 2]]))
assert_type(dok_array(_py_c_2d), dok_array[np.complex128, tuple[int, int]])

assert_type(dok_matrix(_py_b_2d), dok_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix(_py_b_2d, dtype=_dtype_any), dok_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix(_py_i_2d), dok_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix(_py_f_2d), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[dok_matrix[np.float64]](dok_matrix([[1.0, 0], [0, 2]]))  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix(_py_c_2d), dok_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(dok_array(_py_f_2d, shape=_py_i_1d), dok_array[np.float64, tuple[int, int]])
assert_type(dok_matrix(_py_f_2d, shape=_shape_nd), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_matrix(_i64_2d, dtype=int), dok_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(dok_array(_dok_arr, shape=_py_i_1d), dok_array[_ScalarType, tuple[int, int]])

assert_type(dok_array(_dok_arr, dtype=np.float64), dok_array[np.float64, tuple[int, int]])
assert_type(dok_array(_f64_list, dtype=np.float32), dok_array[np.float32, tuple[int, int]])
assert_type(dok_array(_dok_arr, None, np.float64), dok_array[np.float64, tuple[int, int]])
assert_type(dok_array(_dok_vec, None, np.float64), dok_array[np.float64, tuple[int]])
assert_type(dok_array(_dok_arr, dtype=float), dok_array[Any, tuple[Any, ...]])
assert_type(dok_matrix(_dok_mat, dtype=np.float64), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# DOK-specific tests

# __len__
assert_type(len(_dok_vec), int)
assert_type(len(_dok_arr), int)
assert_type(len(_dok_mat), int)

# __getitem__
assert_type(_dok_vec[0], _ScalarType)
assert_type(_dok_arr[0], coo_array[_ScalarType, tuple[int]])
assert_type(_dok_mat[0], dok_matrix[_ScalarType])
assert_type(_dok_vec[:, None], Any)
assert_type(_dok_arr[0, 0], _ScalarType)
assert_type(_dok_mat[0, 0], _ScalarType)
assert_type(_dok_arr[_dok_arr > 0], coo_array[_ScalarType, tuple[int]])
assert_type(_dok_arr[0, :], coo_array[_ScalarType, tuple[int]])
assert_type(_dok_arr[_py_i_1d, _py_i_1d], coo_array[_ScalarType, tuple[int]])
assert_type(_dok_arr[:, _py_i_1d], dok_array[_ScalarType, tuple[int, int]])
assert_type(_dok_arr[[0, 1]], dok_array[_ScalarType, tuple[int, int]])
assert_type(_dok_arr[_intp_list], dok_array[_ScalarType, tuple[int, int]])
assert_type(_dok_arr[range(2)], dok_array[_ScalarType, tuple[int, int]])
assert_type(_dok_arr[0, _intp_list], coo_array[_ScalarType, tuple[int]])
assert_type(_dok_arr[:, _intp_list], dok_array[_ScalarType, tuple[int, int]])
assert_type(_dok_arr[_idx], Any)
assert_type(_dok_arr[0, :, None], Any)
assert_type(_dok_arr[_py_i_2d, _py_i_1d], Any)
assert_type(_dok_mat[0, :], dok_matrix[_ScalarType])
assert_type(_dok_mat[_intp_list], dok_matrix[_ScalarType])
assert_type(_dok_mat[0, _intp_list], dok_matrix[_ScalarType])

# __neg__, __round__
assert_type(-_dok_vec, dok_array[_ScalarType, tuple[int]])
assert_type(round(_dok_vec), csr_array[_ScalarType, tuple[int]])

# .real (same as .imag and __abs__)
assert_type(_dok_vec.real, csr_array[_ScalarType, tuple[int]])
assert_type(_dok_c64.real, csr_array[Any, tuple[int, int]])
assert_type(_dok_c128.real, csr_array[np.float64, tuple[int, int]])

# .conjugate() (same as .conj())
assert_type(_dok_vec.conjugate(), dok_array[_ScalarType, tuple[int]])
assert_type(_dok_c128.conj(), csr_array[np.complex128, tuple[int, int]])

# .format
assert_type(_dok_arr.format, Literal["dok"])
assert_type(_dok_mat.format, Literal["dok"])

# .ndim
assert_type(_dok_arr.ndim, Literal[1, 2])
assert_type(_dok_mat.ndim, Literal[2])

# .count_nonzero() (defined in `_dok_base`), so no need to check for `dok_matrix`
assert_type(_dok_vec.count_nonzero(), np.intp)
assert_type(_dok_arr.count_nonzero(), np.intp)
# pyrefly: ignore [no-matching-overload]
_dok_vec.count_nonzero(axis=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(_dok_arr.count_nonzero(axis=0), onp.Array1D[np.intp])

# .get()
assert_type(_dok_vec.get((0,)), _ScalarType | float)
# pyrefly: ignore [incompatible-overload-argument]
_dok_arr.get((0,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
# pyrefly: ignore [incompatible-overload-argument]
_dok_mat.get((0,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
# pyrefly: ignore [incompatible-overload-argument]
_dok_vec.get((0, 1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(_dok_arr.get((0, 0)), _ScalarType | float)
assert_type(_dok_mat.get((0, 0)), _ScalarType | float)
assert_type(_dok_vec.get(0), _ScalarType | float)
assert_type(_dok_vec.get(0, None), _ScalarType | None)
# pyrefly: ignore [incompatible-overload-argument]
_dok_arr.get(0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]

# .setdefault()
assert_type(_dok_vec.setdefault(0, 1.0), _ScalarType | float)
assert_type(_dok_vec.setdefault(0), _ScalarType | None)

# .pop()
assert_type(_dok_vec.pop(1), _ScalarType)
assert_type(_dok_vec.pop(1, None), _ScalarType | None)

# .__delitem__()
del _dok_vec[1]

# .update()
assert_type(_dok_arr.update(_dict_2d), None)
assert_type(_dok_arr.update(_dok_arr), None)
assert_type(_dok_arr.update(_dict_2d.items()), None)

# .fromkeys()
assert_type(dok_array.fromkeys(_keys_1d), dok_array[np.int_, tuple[int]])
assert_type(dok_array.fromkeys(_keys_1d, True), dok_array[np.bool, tuple[int]])
assert_type(dok_array.fromkeys(_keys_1d, np.float32(1)), dok_array[np.float32, tuple[int]])
assert_type(dok_array.fromkeys(_keys_1d, 1.0), dok_array[np.float64, tuple[int]])
assert_type(dok_array.fromkeys(_keys_1d, 1j), dok_array[np.complex128, tuple[int]])
assert_type(dok_array.fromkeys(_keys_2d), dok_array[np.int_, tuple[int, int]])
assert_type(dok_array.fromkeys(_keys_2d, 1.0), dok_array[np.float64, tuple[int, int]])
assert_type(dok_array.fromkeys(_keys_any, 1.0), dok_array[np.float64, tuple[Any, ...]])
assert_type(dok_matrix.fromkeys(_keys_2d), dok_matrix[np.int_])
assert_type(dok_matrix.fromkeys(_keys_2d, 1.0), dok_matrix[np.float64])

# .__or__(), .__ror__(), .__ior__() (only matrix)
assert_subtype[dict[Any, Any]](_dok_mat | _dok_mat)
assert_subtype[dict[Any, Any]](_dict_2d | _dok_mat)
_dok_mat |= _dict_2d

# .T
assert_type(_dok_vec.T, dok_array[_ScalarType, tuple[int]])
assert_type(_dok_arr.T, dok_array[_ScalarType])
assert_type(_dok_mat.T, dok_matrix[_ScalarType])

# .transpose()
assert_type(_dok_vec.transpose(), dok_array[_ScalarType, tuple[int]])
assert_type(_dok_arr.transpose(), dok_array[_ScalarType])
assert_type(_dok_mat.transpose(), dok_matrix[_ScalarType])
assert_type(_dok_arr.transpose(axes=(1, 0)), dok_array[_ScalarType])
