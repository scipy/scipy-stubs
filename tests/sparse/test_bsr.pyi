from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from ._types import ScalarType, bsr_arr, bsr_mat, csr_arr, csr_mat
from scipy.sparse import bsr_array, bsr_matrix, isspmatrix_bsr  # pyrefly:ignore[deprecated]

###

_py_i_1d: list[int]
_py_b_2d: list[list[bool]]
_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_2d_c: list[list[complex]]
_py_i_3d: list[list[list[int]]]

_dtype: np.dtype[ScalarType]

_shape2: tuple[int, int]
_shape_nd: tuple[int, ...]
_blocksize: list[int]
_data2: onp.Array2D[ScalarType]
_data2_concrete: onp.Array2D[np.float32]
_f32_1d: onp.Array1D[np.float32]
_i64_1d: onp.Array1D[np.int64]

_bsr_spec2: tuple[onp.Array1D[ScalarType], tuple[onp.Array1D[np.intp], onp.Array1D[np.intp]]]
_bsr_spec3: tuple[onp.ArrayND[ScalarType], onp.Array1D[np.intp], onp.Array1D[np.intp]]

###

# pyrefly: ignore [no-matching-overload]
bsr_array(1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
bsr_array(_py_i_1d)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
bsr_matrix(1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]

###
# (M, N) shape constructor

assert_type(bsr_array(_shape2), bsr_array[np.float64])
assert_type(bsr_array(_shape2, dtype=np.bool), bsr_array[np.bool])
assert_type(bsr_array(_shape2, dtype=bool), bsr_array[np.bool])
assert_type(bsr_array(_shape2, dtype="bool"), bsr_array[np.bool])
assert_type(bsr_array(_shape2, dtype=np.int64), bsr_array[np.int64])
assert_type(bsr_array(_shape2, dtype=int), bsr_array[np.int64])
assert_type(bsr_array(_shape2, dtype="int"), bsr_array[np.int64])
assert_type(bsr_array(_shape2, dtype=np.float64), bsr_array[np.float64])
assert_type(bsr_array(_shape2, dtype=float), bsr_array[np.float64])
assert_type(bsr_array(_shape2, dtype="float"), bsr_array[np.float64])
assert_type(bsr_array(_shape2, dtype=np.complex128), bsr_array[np.complex128])
assert_type(bsr_array(_shape2, dtype=complex), bsr_array[np.complex128])
assert_type(bsr_array(_shape2, dtype="complex"), bsr_array[np.complex128])
assert_type(bsr_array(_shape2, dtype=np.int8), bsr_array[np.int8])
assert_type(bsr_array(_shape2, dtype=np.uint8), bsr_array[np.uint8])
assert_type(bsr_array(_shape2, dtype=np.float32), bsr_array[np.float32])
assert_type(bsr_array(_shape2, dtype=np.complex64), bsr_array[np.complex64])
assert_type(bsr_array(_shape2, dtype=np.int8, blocksize=(1, 1)), bsr_array[np.int8])
assert_type(bsr_array(_shape_nd), bsr_array[np.float64])
assert_type(bsr_array(_shape_nd, dtype=int), bsr_array[np.int64])
assert_type(bsr_array(_shape_nd, dtype=np.int8), bsr_array[np.int8])

assert_type(bsr_matrix(_shape2), bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.bool), bsr_matrix[np.bool])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.int64), bsr_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.float64), bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.complex128), bsr_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=complex), bsr_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.int8), bsr_matrix[np.int8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.uint8), bsr_matrix[np.uint8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.float32), bsr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.complex64), bsr_matrix[np.complex64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_shape2, dtype=np.int8, blocksize=(1, 1)), bsr_matrix[np.int8])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# matrix-like (sequences) # ruff: ignore[commented-out-code]

assert_type(bsr_array(_py_b_2d), bsr_array[np.bool])
assert_type(bsr_array(_py_i_2d), bsr_array[np.int_])
assert_type(bsr_array(_py_f_2d), bsr_array[np.float64])
assert_type(bsr_array(_py_2d_c), bsr_array[np.complex128])

assert_type(bsr_matrix(_py_b_2d), bsr_matrix[np.bool])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_py_i_2d), bsr_matrix[np.int_])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_py_f_2d), bsr_matrix[np.float64])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_py_2d_c), bsr_matrix[np.complex128])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# matrix-like (dense ndarray)

assert_type(bsr_array(_data2), bsr_array[ScalarType])
assert_type(bsr_array(_data2, dtype=_dtype), bsr_array[ScalarType])
assert_subtype[bsr_array[np.bool]](bsr_array(_data2_concrete, dtype=np.bool))
assert_type(bsr_array(_data2_concrete, dtype=np.int_), bsr_array[np.int_])
assert_type(bsr_array(_data2_concrete, dtype=np.float64), bsr_array[np.float64])
assert_type(bsr_array(_data2_concrete, dtype=np.complex128), bsr_array[np.complex128])

assert_type(bsr_matrix(_data2), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_data2, dtype=_dtype), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[bsr_matrix[np.bool]](bsr_matrix(_data2_concrete, dtype=np.bool))  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_data2_concrete, dtype=np.int_), bsr_matrix[np.int_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_data2_concrete, dtype=np.float64), bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_data2_concrete, dtype=np.complex128), bsr_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# sparse-to-sparse conversion

assert_type(bsr_array(csr_arr), bsr_array[ScalarType])
assert_type(bsr_array(csr_mat), bsr_array[ScalarType])
assert_type(bsr_array(csr_arr, dtype=np.float64), bsr_array[np.float64])
assert_type(bsr_array(csr_arr, dtype=float), bsr_array[Any])
assert_type(bsr_matrix(csr_arr), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(csr_mat), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(csr_mat, dtype=np.float64), bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(csr_mat, dtype=float), bsr_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# (data, (row, col)), [shape=(M, N)]

assert_type(bsr_array(_bsr_spec2, _shape2), bsr_array[ScalarType])
assert_type(bsr_matrix(_bsr_spec2, _shape2), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_array(_bsr_spec2, _shape_nd), bsr_array[ScalarType])
assert_type(bsr_matrix(_bsr_spec2, _shape_nd), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_array(_bsr_spec2, dtype=np.float64), bsr_array[np.float64])
assert_type(bsr_matrix(_bsr_spec2, dtype=np.float64), bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_array((_f32_1d, [_i64_1d, _i64_1d])), bsr_array[np.float32])
assert_type(bsr_matrix((_f32_1d, [_i64_1d, _i64_1d])), bsr_matrix[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_array((_py_i_1d, (_py_i_1d, _py_i_1d))), bsr_array[Any])
assert_type(bsr_matrix((_py_i_1d, (_py_i_1d, _py_i_1d))), bsr_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# (data, indices, indptr), [shape=(M, N)], [blocksize]

# pyrefly: ignore [assert-type]
assert_type(bsr_array(_bsr_spec3), bsr_array[ScalarType])  # type: ignore[assert-type]
# pyrefly: ignore [assert-type]
assert_type(bsr_array(_bsr_spec3, _shape2), bsr_array[ScalarType])  # type: ignore[assert-type]
# pyrefly: ignore [assert-type]
assert_type(bsr_array(_bsr_spec3, shape=_shape2), bsr_array[ScalarType])  # type: ignore[assert-type]
# pyrefly: ignore [assert-type]
assert_type(bsr_array(_bsr_spec3, blocksize=(2, 2)), bsr_array[ScalarType])  # type: ignore[assert-type]
assert_type(bsr_array((_py_i_3d, _py_i_1d, _py_i_1d)), bsr_array[Any])

# pyrefly: ignore [assert-type]
assert_type(bsr_matrix(_bsr_spec3), bsr_matrix[ScalarType])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
# pyrefly: ignore [assert-type]
assert_type(bsr_matrix(_bsr_spec3, _shape2), bsr_matrix[ScalarType])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
# pyrefly: ignore [assert-type]
assert_type(bsr_matrix(_bsr_spec3, shape=_shape2), bsr_matrix[ScalarType])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
# pyrefly: ignore [assert-type]
assert_type(bsr_matrix(_bsr_spec3, blocksize=(2, 2)), bsr_matrix[ScalarType])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# BSR-specific tests

# .format
assert_type(bsr_arr.format, Literal["bsr"])
assert_type(bsr_mat.format, Literal["bsr"])

# .ndim (BSR is always 2-D)
assert_type(bsr_arr.ndim, Literal[2])
assert_type(bsr_mat.ndim, Literal[2])

# .shape
assert_type(bsr_arr.shape, tuple[int, int])
assert_type(bsr_mat.shape, tuple[int, int])

# .blocksize
assert_type(bsr_arr.blocksize, tuple[int, int])
assert_type(bsr_mat.blocksize, tuple[int, int])

# .data (3-D block data)
assert_type(bsr_arr.data, onp.Array3D[ScalarType])
assert_type(bsr_mat.data, onp.Array3D[ScalarType])

# .count_nonzero()
assert_type(bsr_arr.count_nonzero(), np.intp)
assert_type(bsr_mat.count_nonzero(), np.intp)

# T / transpose (BSR stays BSR)
assert_type(bsr_arr.T, bsr_array[ScalarType])
assert_type(bsr_arr.transpose(), bsr_array[ScalarType])
assert_type(bsr_mat.T, bsr_matrix[ScalarType])
assert_type(bsr_mat.transpose(), bsr_matrix[ScalarType])

# isspmatrix_bsr
assert_type(isspmatrix_bsr(bsr_arr), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(isspmatrix_bsr(bsr_mat), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(isspmatrix_bsr(object()), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# blocksize with matrix-like data (not just _bsr_spec3)

assert_type(bsr_array(_py_i_2d, blocksize=(2, 2)), bsr_array[np.int_])
assert_type(bsr_array(_data2, blocksize=(2, 2)), bsr_array[ScalarType])
assert_type(bsr_matrix(_py_i_2d, blocksize=(2, 2)), bsr_matrix[np.int_])  # type: ignore[assert-type] # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_matrix(_data2, blocksize=(2, 2)), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(bsr_array(_data2, blocksize=_blocksize), bsr_array[ScalarType])
assert_type(bsr_matrix(_data2, blocksize=_blocksize), bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# bsr_matrix (M, N) shape constructor — only supports dtype=None per stub

assert_type(bsr_matrix(_shape2, None, None), bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# __getitem__ / __setitem__ are `Never` (BSR does not support indexing)

# pyrefly: ignore [bad-index]
bsr_arr[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]
# pyrefly: ignore [bad-index]
bsr_mat[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]
