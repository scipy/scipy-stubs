# regression tests for https://github.com/scipy/scipy-stubs/issues/817

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from ._types import ScalarType, lil_arr, lil_mat
from scipy.sparse import coo_array, csr_array, csr_matrix, lil_array, lil_matrix

dtype: np.dtype[ScalarType]
_dtype_any: np.dtype[Any]

shape2: tuple[int, int]
_shape_nd: tuple[int, ...]

data2: np.ndarray[tuple[int, int], np.dtype[ScalarType]]
_f64_2d: onp.Array2D[np.float64]
_i64: np.int64
_py_i_1d: list[int]
_py_f_2d: list[list[float]]
_lil_c64: lil_array[np.complex64]
_lil_c128: lil_array[np.complex128]

###
# LIL matrix constructor
# ruff: file-ignore[commented-out-code]

# lil_matrix(D)
assert_type(lil_matrix(data2), lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(data2, dtype=dtype), lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(data2, dtype=bool), lil_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(data2, dtype=int), lil_matrix[np.int_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(data2, dtype=float), lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(data2, dtype=complex), lil_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(data2, shape=_shape_nd), lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(_f64_2d, dtype=np.float32), lil_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(_py_f_2d, dtype=int), lil_matrix[np.int_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(_py_f_2d, dtype=complex), lil_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# lil_matrix(S)
assert_type(lil_matrix(lil_arr), lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(lil_mat), lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# lil_matrix((M, N), [dtype])
assert_type(lil_matrix(shape2), lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(shape2, dtype=dtype), lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(shape2, dtype=bool), lil_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(shape2, dtype=int), lil_matrix[np.int_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(shape2, dtype=float), lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(shape2, dtype=complex), lil_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[lil_matrix[np.float64]](lil_matrix(shape2, dtype=_dtype_any))  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(lil_matrix(_shape_nd), lil_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# LIL array constructor

# lil_array(D)
assert_type(lil_array(data2), lil_array[ScalarType])
assert_type(lil_array(data2, dtype=dtype), lil_array[ScalarType])
assert_type(lil_array(data2, dtype=bool), lil_array[np.bool])
assert_type(lil_array(data2, dtype=int), lil_array[np.int_])
assert_type(lil_array(data2, dtype=float), lil_array[np.float64])
assert_type(lil_array(data2, dtype=complex), lil_array[np.complex128])
assert_type(lil_array(data2, shape=_shape_nd), lil_array[ScalarType])
assert_type(lil_array(_f64_2d, dtype=np.float32), lil_array[np.float32])
assert_type(lil_array(_py_f_2d, dtype=int), lil_array[np.int_])
assert_type(lil_array(_py_f_2d, dtype=complex), lil_array[np.complex128])
assert_type(lil_array([[1.0, 0], [0, 2]]), lil_array[np.float64])

# lil_array(S)
assert_type(lil_array(lil_arr), lil_array[ScalarType])
assert_type(lil_array(lil_mat), lil_array[ScalarType])

# lil_array((M, N), [dtype])
assert_type(lil_array(shape2), lil_array[np.float64])
assert_type(lil_array(shape2, dtype=dtype), lil_array[ScalarType])
assert_type(lil_array(shape2, dtype=bool), lil_array[np.bool])
assert_type(lil_array(shape2, dtype=int), lil_array[np.int_])
assert_type(lil_array(shape2, dtype=float), lil_array[np.float64])
assert_type(lil_array(shape2, dtype=complex), lil_array[np.complex128])
assert_subtype[lil_array[np.float64]](lil_array(shape2, dtype=_dtype_any))
assert_type(lil_array(_shape_nd), lil_array[Any])

# __neg__, __round__
assert_type(-lil_arr, csr_array[ScalarType])
assert_type(-lil_mat, csr_matrix[ScalarType])
assert_type(round(lil_arr), csr_array[ScalarType])

# .real (same as .imag and __abs__)
assert_type(lil_arr.real, csr_array[ScalarType])
assert_type(_lil_c64.real, csr_array[Any])
assert_type(_lil_c128.real, csr_array[np.float64])

# .conjugate() (same as .conj())
assert_type(lil_arr.conjugate(), lil_array[ScalarType])
assert_type(_lil_c128.conj(), csr_array[np.complex128])

# .getnnz() (only matrix)
assert_type(lil_mat.getnnz(), int)
assert_type(lil_mat.getnnz(0), onp.Array1D[np.intp])

# .getrowview()
assert_type(lil_arr.getrowview(_i64), lil_array[ScalarType])

# __getitem__
assert_type(lil_arr[_py_i_1d, _py_i_1d], coo_array[ScalarType, tuple[int]])
assert_type(lil_mat[_py_i_1d, _py_i_1d], lil_matrix[ScalarType])
assert_type(lil_arr[lil_arr > 0], coo_array[ScalarType, tuple[int]])

# .resize()
assert_type(lil_arr.resize(shape2), None)
