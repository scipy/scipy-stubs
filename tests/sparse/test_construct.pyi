from typing import Any, assert_type

import numpy as np
import optype.numpy.compat as npc
from optype.test import assert_subtype

import scipy.sparse as sparse
from ._types import (
    ScalarType,
    any_arr,
    any_mat,
    bsr_arr,
    bsr_mat,
    coo_arr,
    coo_mat,
    coo_vec,
    csc_arr,
    csc_mat,
    csr_arr,
    csr_mat,
    csr_vec,
    dia_arr,
    dia_mat,
    dok_arr,
    dok_mat,
    dok_vec,
    lil_arr,
    lil_mat,
)
from scipy.sparse._base import _spbase

shape_1d: tuple[int]
shape_2d: tuple[int, int]
shape_3d: tuple[int, int, int]
shape_nd: tuple[int, ...]
_coo_1d: sparse.coo_array[ScalarType, tuple[int]]
_coo_3d: sparse.coo_array[ScalarType, tuple[int, int, int]]
_coo_4d: sparse.coo_array[ScalarType, tuple[int, int, int, int]]
_sparray_nd: sparse.sparray[ScalarType]
_spbase_2d: _spbase[ScalarType, tuple[int, int]]
_blocks_mixed: list[list[sparse.spmatrix[ScalarType] | sparse.sparray[ScalarType, tuple[int, int]] | None]]

dense_1d: np.ndarray[tuple[int], np.dtype[ScalarType]]
dense_1d_f128: np.ndarray[tuple[int], np.dtype[np.float128]]
dense_1d_c128: np.ndarray[tuple[int], np.dtype[np.complex128]]
_f64_1d: np.ndarray[tuple[int], np.dtype[np.float64]]
_c64_1d: np.ndarray[tuple[int], np.dtype[np.complex64]]
_f32_2d: np.ndarray[tuple[int, int], np.dtype[np.float32]]
_f64_2d: np.ndarray[tuple[int, int], np.dtype[np.float64]]
_f32_mat: np.matrix[tuple[int, int], np.dtype[np.float32]]
_f64_mat: np.matrix[tuple[int, int], np.dtype[np.float64]]
dense_2d: np.ndarray[tuple[int, int], np.dtype[ScalarType]]
dense_1d_list: list[np.ndarray[tuple[int], np.dtype[ScalarType]]]
dense_nd: np.ndarray[tuple[int, ...], np.dtype[ScalarType]]

sctype: type[ScalarType]
_dtype_str: str
_dtype_str_opt: str | None
_dtype_any: np.dtype[Any]

int_list: list[int]
_int_2d: list[list[int]]
_i64: np.int64
_i64_nd: np.ndarray[tuple[int, ...], np.dtype[np.int64]]

type _SpMatrix[ScalarT: npc.number | np.bool] = (
    sparse.bsr_matrix[ScalarT]
    | sparse.coo_matrix[ScalarT]
    | sparse.csc_matrix[ScalarT]
    | sparse.csr_matrix[ScalarT]
    | sparse.dia_matrix[ScalarT]
    | sparse.dok_matrix[ScalarT]
    | sparse.lil_matrix[ScalarT]
)

###
# diags_array
assert_type(sparse.diags_array([1, 2]), sparse.dia_array[Any])
assert_type(sparse.diags_array([[1, 2], 2.0], offsets=[0, 1]), sparse.dia_array[Any])
assert_type(sparse.diags_array([[1, 2.0], [2]], offsets=[0, 1]), sparse.dia_array[Any])
assert_type(sparse.diags_array([3j, 5j]), sparse.dia_array[Any])
assert_type(sparse.diags_array([[1, 2.0], [3j]], offsets=[0, 1]), sparse.dia_array[Any])
assert_type(sparse.diags_array([[1, 2.0], 3j], offsets=[0, 1]), sparse.dia_array[Any])
assert_type(sparse.diags_array([_f64_1d, _c64_1d], offsets=[0, 1]), sparse.dia_array[Any])
assert_type(sparse.diags_array([dense_1d, [1.0, 2.0]], offsets=[0, 1]), sparse.dia_array[Any])
assert_type(sparse.diags_array([dense_1d, [1.0, 2.0]], offsets=[0, 1], format="csr"), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.diags_array(dense_1d), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array(dense_1d_f128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(dense_1d_c128), sparse.dia_array[np.complex128])
assert_type(sparse.diags_array(dense_2d, offsets=int_list), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array(dense_1d, dtype="bool"), sparse.dia_array[np.bool])
assert_type(sparse.diags_array(dense_2d, dtype="bool"), sparse.dia_array[np.bool])
assert_type(sparse.diags_array(dense_1d, dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.diags_array(dense_2d, dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.diags_array(dense_1d, dtype=np.float128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(dense_2d, dtype=np.float128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(dense_1d, dtype="<c16"), sparse.dia_array[np.complex128])
assert_type(sparse.diags_array(dense_2d, dtype="<c16"), sparse.dia_array[np.complex128])
assert_type(sparse.diags_array(dense_2d, format="bsr"), sparse.bsr_array[ScalarType])
assert_type(sparse.diags_array(dense_2d, format="coo"), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.diags_array(dense_2d, format="csc"), sparse.csc_array[ScalarType])
assert_type(sparse.diags_array(dense_2d, format="csr"), sparse.csr_array[ScalarType, tuple[int, int]])
assert_type(sparse.diags_array(dense_2d, format="dia"), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array(dense_2d, format="dok"), sparse.dok_array[ScalarType, tuple[int, int]])
assert_type(sparse.diags_array(dense_2d, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.diags_array(dense_1d_list, offsets=int_list), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array(dense_1d_list, offsets=int_list, dtype=np.float128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(dense_nd), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array(dense_nd, dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.diags_array(dense_1d_list, offsets=_i64_nd), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array(dense_1d, shape=[5, 5]), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array(dense_1d, offsets=_i64), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array([dense_1d, dense_1d], offsets=[_i64, 0]), sparse.dia_array[ScalarType])
assert_type(sparse.diags_array([_i64, _i64], offsets=[0, 1], shape=(2, 2), dtype=np.float32), sparse.dia_array[np.float32])
assert_subtype[sparse.dia_array[np.float64]](sparse.diags_array(dense_1d, dtype=_dtype_any))
# diags (legacy, `diags_array` is preferred)
assert_type(sparse.diags(dense_1d), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d, int_list, (5, 5), format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_2d, format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(dense_1d_list, int_list), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags([dense_1d, [1.0, 2.0]], offsets=[0, 1]), sparse.dia_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags([_f64_1d, _c64_1d], offsets=[0, 1]), sparse.dia_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
# spdiags (legacy, `diags_array` is preferred)
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, 4, 4, format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, shape_2d, format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, 4, 4, format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_2d, int_list, shape_2d, format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d_list, int_list, 4, 4), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(dense_1d, int_list, _i64, _i64), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# eye_array
assert_type(sparse.eye_array(5), sparse.dia_array[np.float64])
assert_type(sparse.eye_array(5, format="bsr"), sparse.bsr_array[np.float64])
assert_type(sparse.eye_array(5, format="coo"), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.eye_array(5, format="csc"), sparse.csc_array[np.float64])
assert_type(sparse.eye_array(5, format="csr"), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(sparse.eye_array(5, format="dia"), sparse.dia_array[np.float64])
assert_type(sparse.eye_array(5, format="dok"), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.eye_array(5, format="lil"), sparse.lil_array[np.float64])
assert_type(sparse.eye_array(5, 4, dtype=sctype), sparse.dia_array[ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=sctype, format="bsr"), sparse.bsr_array[ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=sctype, format="coo"), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.eye_array(5, 4, dtype=sctype, format="csc"), sparse.csc_array[ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=sctype, format="csr"), sparse.csr_array[ScalarType, tuple[int, int]])
assert_type(sparse.eye_array(5, 4, dtype=sctype, format="dia"), sparse.dia_array[ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=sctype, format="dok"), sparse.dok_array[ScalarType, tuple[int, int]])
assert_type(sparse.eye_array(5, 4, dtype=sctype, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.eye_array(_i64, _i64, k=_i64), sparse.dia_array[np.float64])
# eye (legacy, `eye_array` is preferred)
assert_type(sparse.eye(5), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, format="bsr"), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, format="coo"), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, format="csc"), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, format="dia"), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, format="dok"), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, format="lil"), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, format="bsr"), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, format="coo"), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, format="csc"), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, format="dia"), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, format="dok"), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, format="lil"), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=sctype, format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(_i64, _i64, _i64), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
# identity (legacy, `eye_array` is preferred)
assert_type(sparse.identity(5), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, format="bsr"), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, format="coo"), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, format="csc"), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, format="dia"), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, format="dok"), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, format="lil"), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype, format="bsr"), sparse.bsr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype, format="coo"), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype, format="csc"), sparse.csc_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype, format="csr"), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype, format="dia"), sparse.dia_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype, format="dok"), sparse.dok_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=sctype, format="lil"), sparse.lil_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(_i64), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# kron
assert_type(sparse.kron(any_mat, any_mat), sparse.bsr_matrix[ScalarType] | sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kron(dense_2d, dense_2d), sparse.bsr_matrix[ScalarType] | sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kron(any_mat, any_arr), sparse.bsr_array[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(any_arr, any_arr), sparse.bsr_array[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(any_arr, any_mat), sparse.bsr_array[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(dense_2d, any_arr), sparse.bsr_array[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(any_arr, dense_2d), sparse.bsr_array[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(any_arr, any_arr, format="bsr"), sparse.bsr_array[ScalarType])
assert_type(sparse.kron(any_arr, any_arr, format="coo"), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(any_arr, any_arr, format="csc"), sparse.csc_array[ScalarType])
assert_type(sparse.kron(any_arr, any_arr, format="csr"), sparse.csr_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(any_arr, any_arr, format="dia"), sparse.dia_array[ScalarType])
assert_type(sparse.kron(any_arr, any_arr, format="dok"), sparse.dok_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(any_arr, any_arr, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.kron(any_arr, dense_2d, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.kron(dense_2d, any_arr, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.kron(_coo_1d, _coo_1d), sparse.coo_array[ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, _coo_1d, format="coo"), sparse.coo_array[ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, _coo_1d, format="csr"), sparse.csr_array[ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, _coo_1d, format="dok"), sparse.dok_array[ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, csr_arr), sparse.bsr_array[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(csr_arr, _coo_1d, format="csr"), sparse.csr_array[ScalarType, tuple[int, int]])
assert_type(sparse.kron(_coo_3d, _coo_3d), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.kron(_coo_3d, _coo_3d, format="coo"), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.kron(_sparray_nd, _sparray_nd, format="coo"), sparse.coo_array[ScalarType, tuple[Any, ...]])
assert_type(sparse.kron(_sparray_nd, _sparray_nd, format="csr"), sparse.csr_array[ScalarType, tuple[Any, ...]])
assert_type(sparse.kron(_sparray_nd, _sparray_nd, format="dok"), sparse.dok_array[ScalarType, tuple[Any, ...]])
assert_type(sparse.kron(csr_arr, _int_2d), Any)
assert_type(sparse.kron(_int_2d, csr_mat), Any)
assert_type(sparse.kron(csr_arr, int_list), Any)
assert_type(sparse.kron(int_list, csr_mat), Any)
sparse.kron(csr_arr, [[csr_arr, None]])  # type: ignore[arg-type, type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(sparse.kron(_f32_2d, _f64_2d), Any)
assert_type(sparse.kron(_f32_mat, _f64_mat), Any)
assert_type(sparse.kron(_f64_mat, _f64_2d, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kron(dense_2d, _coo_3d), Any)

# kronsum
assert_type(sparse.kronsum(any_mat, any_mat), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kronsum(dense_2d, dense_2d), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kronsum(any_mat, any_arr), sparse.csr_array[ScalarType])
assert_type(sparse.kronsum(any_arr, any_mat), sparse.csr_array[ScalarType])
assert_type(sparse.kronsum(any_arr, any_arr), sparse.csr_array[ScalarType])
assert_type(sparse.kronsum(dense_2d, any_arr), sparse.csr_array[ScalarType])
assert_type(sparse.kronsum(any_arr, dense_2d), sparse.csr_array[ScalarType])
assert_type(sparse.kronsum(any_arr, any_arr, format="bsr"), sparse.bsr_array[ScalarType])
assert_type(sparse.kronsum(any_arr, any_arr, format="coo"), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.kronsum(any_arr, any_arr, format="csc"), sparse.csc_array[ScalarType])
assert_type(sparse.kronsum(any_arr, any_arr, format="csr"), sparse.csr_array[ScalarType, tuple[int, int]])
assert_type(sparse.kronsum(any_arr, any_arr, format="dia"), sparse.dia_array[ScalarType])
assert_type(sparse.kronsum(any_arr, any_arr, format="dok"), sparse.dok_array[ScalarType, tuple[int, int]])
assert_type(sparse.kronsum(any_arr, any_arr, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.kronsum(any_arr, dense_2d, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.kronsum(dense_2d, any_arr, format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.kronsum(csr_arr, _int_2d), Any)
assert_type(sparse.kronsum(_int_2d, csr_mat), Any)
assert_type(sparse.kronsum(_f32_2d, _f64_2d), Any)
assert_type(sparse.kronsum(_f64_mat, _f64_mat), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# expand_dims
assert_type(sparse.expand_dims(coo_vec), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(coo_vec, axis=1), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(csr_vec), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(dok_vec), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(csr_arr), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(csr_arr, axis=1), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(csr_arr, axis=_i64), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(coo_arr), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(_coo_3d), sparse.coo_array[ScalarType, tuple[int, int, int, int]])
assert_type(sparse.expand_dims(_coo_3d, axis=2), sparse.coo_array[ScalarType, tuple[int, int, int, int]])
assert_type(sparse.expand_dims(_coo_4d), sparse.coo_array[ScalarType, tuple[int, int, int, int, int, *tuple[Any, ...]]])
assert_type(sparse.expand_dims(csr_mat), sparse.coo_matrix[ScalarType])
assert_type(sparse.expand_dims(csr_mat, axis=1), sparse.coo_matrix[ScalarType])

###
# swapaxes
assert_type(sparse.swapaxes(coo_vec, 0, 0), sparse.coo_array[ScalarType, tuple[int]])
assert_type(sparse.swapaxes(csr_arr, 0, 1), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.swapaxes(csr_arr, 0, _i64), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.swapaxes(_coo_3d, 0, 2), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.swapaxes(csr_mat, 0, 1), sparse.coo_matrix[ScalarType])

###
# permute_dims
assert_type(sparse.permute_dims(csr_arr, (1, 0)), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.permute_dims(_coo_1d, (_i64,)), sparse.coo_array[ScalarType, tuple[int]])
assert_type(sparse.permute_dims(csr_arr), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.permute_dims(csr_arr, None, copy=True), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.permute_dims(_coo_3d, (2, 0, 1)), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.permute_dims(csr_mat, (1, 0)), sparse.coo_matrix[ScalarType])
assert_type(sparse.permute_dims(csr_mat), sparse.coo_matrix[ScalarType])

###
# matrix_transpose
assert_type(sparse.matrix_transpose(coo_arr), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.matrix_transpose(coo_mat), sparse.coo_matrix[ScalarType])

###
# hstack (same as vstack)
assert_type(sparse.hstack([bsr_mat, bsr_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.hstack([coo_mat, coo_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.hstack([csc_mat, csc_mat]), sparse.csc_matrix[ScalarType])
assert_type(sparse.hstack([csr_mat, csr_mat]), sparse.csr_matrix[ScalarType])
assert_type(sparse.hstack([dia_mat, dia_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.hstack([dok_mat, dok_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.hstack([lil_mat, lil_mat]), sparse.coo_matrix[ScalarType])

assert_type(sparse.hstack([bsr_arr, bsr_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.hstack([coo_arr, coo_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.hstack([csc_arr, csc_arr]), sparse.csc_array[ScalarType])
assert_type(sparse.hstack([csr_arr, csr_arr]), sparse.csr_array[ScalarType])
assert_type(sparse.hstack([dia_arr, dia_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.hstack([dok_arr, dok_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.hstack([lil_arr, lil_arr]), sparse.coo_array[ScalarType, tuple[int, int]])

assert_type(sparse.hstack([bsr_arr, bsr_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([coo_arr, coo_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([csc_arr, csc_arr], dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.hstack([csr_arr, csr_arr], dtype=np.complex64), sparse.csr_array[np.complex64])
assert_type(sparse.hstack([dia_arr, dia_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([dok_arr, dok_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([lil_arr, lil_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])

assert_type(sparse.hstack([bsr_arr, bsr_arr], dtype=sctype), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.hstack([coo_arr, coo_arr], dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.hstack([csc_arr, csc_arr], dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.hstack([csr_arr, csr_arr], dtype=float), sparse.csr_array[np.float64])
assert_type(sparse.hstack([dia_arr, dia_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.hstack([dok_arr, dok_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.hstack([lil_arr, lil_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])

assert_type(sparse.hstack([coo_arr, coo_arr], format="bsr"), sparse.bsr_array[ScalarType])
assert_type(sparse.hstack([csc_arr, csc_arr], format="bsr", dtype=np.complex64), sparse.bsr_array[np.complex64])
assert_type(sparse.hstack([csr_arr, csr_arr], format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.hstack([dia_arr, dia_arr], format="bsr", dtype=float), sparse.bsr_array[np.float64])
assert_type(sparse.hstack([dok_arr, dok_arr], format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(sparse.hstack([csc_arr, csc_arr], format="coo", dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([csc_arr, csc_arr], format="csc", dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.hstack([csc_arr, csc_arr], format="csr", dtype=np.complex64), sparse.csr_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([csc_arr, csc_arr], format="dia", dtype=np.complex64), sparse.dia_array[np.complex64])
assert_type(sparse.hstack([csc_arr, csc_arr], format="dok", dtype=np.complex64), sparse.dok_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([csc_arr, csc_arr], format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_type(sparse.hstack([csr_mat, dense_2d]), Any)
sparse.hstack([dia_arr, csr_arr]).tocsr()
assert_type(sparse.hstack([csr_arr, None]), Any)
assert_subtype[sparse.csr_array[np.float64]](sparse.hstack([csr_arr, csr_arr], format="csr", dtype=_dtype_any))

###
# vstack
assert_type(sparse.vstack([bsr_mat, bsr_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.vstack([coo_mat, coo_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.vstack([csc_mat, csc_mat]), sparse.csc_matrix[ScalarType])
assert_type(sparse.vstack([csr_mat, csr_mat]), sparse.csr_matrix[ScalarType])
assert_type(sparse.vstack([dia_mat, dia_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.vstack([dok_mat, dok_mat]), sparse.coo_matrix[ScalarType])
assert_type(sparse.vstack([lil_mat, lil_mat]), sparse.coo_matrix[ScalarType])

assert_type(sparse.vstack([bsr_arr, bsr_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.vstack([coo_arr, coo_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.vstack([csc_arr, csc_arr]), sparse.csc_array[ScalarType])
assert_type(sparse.vstack([csr_arr, csr_arr]), sparse.csr_array[ScalarType])
assert_type(sparse.vstack([dia_arr, dia_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.vstack([dok_arr, dok_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.vstack([lil_arr, lil_arr]), sparse.coo_array[ScalarType, tuple[int, int]])

assert_type(sparse.vstack([bsr_arr, bsr_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([coo_arr, coo_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([csc_arr, csc_arr], dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.vstack([csr_arr, csr_arr], dtype=np.complex64), sparse.csr_array[np.complex64])
assert_type(sparse.vstack([dia_arr, dia_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([dok_arr, dok_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([lil_arr, lil_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])

assert_type(sparse.vstack([bsr_arr, bsr_arr], dtype=sctype), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.vstack([coo_arr, coo_arr], dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.vstack([csc_arr, csc_arr], dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.vstack([csr_arr, csr_arr], dtype=float), sparse.csr_array[np.float64])
assert_type(sparse.vstack([dia_arr, dia_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.vstack([dok_arr, dok_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.vstack([lil_arr, lil_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])

assert_type(sparse.vstack([coo_arr, coo_arr], format="bsr"), sparse.bsr_array[ScalarType])
assert_type(sparse.vstack([csc_arr, csc_arr], format="bsr", dtype=np.complex64), sparse.bsr_array[np.complex64])
assert_type(sparse.vstack([csr_arr, csr_arr], format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.vstack([dia_arr, dia_arr], format="bsr", dtype=float), sparse.bsr_array[np.float64])
assert_type(sparse.vstack([dok_arr, dok_arr], format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(sparse.vstack([csc_arr, csc_arr], format="coo", dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([csc_arr, csc_arr], format="csc", dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.vstack([csc_arr, csc_arr], format="csr", dtype=np.complex64), sparse.csr_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([csc_arr, csc_arr], format="dia", dtype=np.complex64), sparse.dia_array[np.complex64])
assert_type(sparse.vstack([csc_arr, csc_arr], format="dok", dtype=np.complex64), sparse.dok_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([csc_arr, csc_arr], format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_type(sparse.vstack([csr_arr, dense_1d], format="csr"), Any)
assert_type(sparse.vstack([csr_arr, None], format="csr"), Any)
assert_subtype[sparse.csr_array[np.float64]](sparse.vstack([csr_arr, csr_arr], format="csr", dtype=_dtype_any))
sparse.vstack([dia_arr, csr_arr]).tocsr()

###
# block_array
assert_type(sparse.block_array([[bsr_mat]]), sparse.coo_array[ScalarType, tuple[int, int]] | Any)
assert_type(sparse.block_array([[lil_mat]], dtype=_dtype_str_opt), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[lil_mat]], dtype=_i64), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[bsr_arr]]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.block_array([[coo_arr]], dtype=int), sparse.coo_array[np.int64, tuple[int, int]])
assert_type(sparse.block_array([[csr_arr]], dtype=sctype), sparse.csr_array[ScalarType, tuple[int, int]])
assert_type(sparse.block_array([[lil_arr]], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.block_array([[csr_arr]], format="lil"), sparse.lil_array[ScalarType])
assert_type(sparse.block_array([[csr_arr, None]]), sparse.coo_array[ScalarType, tuple[int, int]] | Any)
assert_type(sparse.block_array([[csr_arr, None]], dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[csr_arr, dense_2d]]), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[csr_arr, dense_2d]], format="csr"), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.block_array(_blocks_mixed, dtype=float), sparse.coo_array[Any, tuple[int, int]] | Any)
# https://github.com/facebook/pyrefly/issues/2527
assert_type(sparse.block_array([[coo_arr, None]], format="bsr", dtype="float"), sparse.bsr_array[np.float64])
assert_type(sparse.block_array([[dia_arr], [None]], format="dok", dtype=complex), sparse.dok_array[np.complex128])
# NOTE: mypy reports false positive errors here, because of join vs. union approach
assert_type(sparse.block_array([[csr_arr, None], [None, dok_arr]], format="dia"), sparse.dia_array[ScalarType])  # type: ignore[assert-type]
assert_subtype[sparse.csr_array[np.float64]](sparse.block_array([[csr_arr, csr_arr]], format="csr", dtype=_dtype_any))

# bmat (legacy, `block_array` is preferred)
assert_type(sparse.bmat([[bsr_mat]]), sparse.coo_matrix[ScalarType])
assert_type(sparse.bmat([[dia_mat]], dtype=np.int_), sparse.coo_matrix[np.int_])
assert_type(sparse.bmat([[bsr_arr]]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.bmat([[dia_arr]], dtype=np.int_), sparse.coo_array[np.int_, tuple[int, int]])
# NOTE: mypy reports false positive errors here, because of join vs. union approach
assert_type(sparse.bmat([[csr_mat], [None]]), sparse.coo_matrix[ScalarType] | Any)  # type: ignore[assert-type]
assert_type(sparse.bmat([[dok_mat], [None]], dtype=np.complex64), sparse.coo_matrix[np.complex64] | Any)
assert_type(sparse.bmat([[csr_arr], [None]]), sparse.coo_array[ScalarType, tuple[int, int]] | Any)  # type: ignore[assert-type]
assert_type(sparse.bmat([[dok_arr], [None]], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_spbase_2d, None]]), sparse.coo_array[ScalarType, tuple[int, int]] | Any)
assert_type(sparse.bmat(_blocks_mixed), sparse.coo_array[ScalarType, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_spbase_2d, None]], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]] | Any)
assert_type(sparse.bmat(_blocks_mixed, dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]] | Any)
assert_type(sparse.bmat([[csr_mat]], format="csr"), _SpMatrix[ScalarType])
assert_type(sparse.bmat([[csr_arr, None], [None, csr_arr]], format="csr"), Any)
assert_type(sparse.bmat(_blocks_mixed, format="csr"), Any)
assert_type(sparse.bmat([[csr_mat]], format="csc", dtype=sctype), _SpMatrix[ScalarType])
assert_type(sparse.bmat([[csr_mat]], format="csc", dtype=np.float64), _SpMatrix[np.float64])
assert_type(
    sparse.bmat([[csr_arr]], format="csc", dtype=np.complex64),
    _SpMatrix[np.complex64] | sparse.sparray[np.complex64, tuple[int, int]],
)
assert_type(sparse.bmat([[csr_mat]], format="coo", dtype=_dtype_str), _SpMatrix[Any])
assert_type(sparse.bmat([[csr_arr]], format="coo", dtype=_dtype_str), _SpMatrix[Any] | sparse.sparray[Any, tuple[int, int]])
assert_type(sparse.bmat([[csr_mat]], dtype=_dtype_str), sparse.csr_matrix[Any])
assert_type(sparse.bmat([[csr_mat, None]], dtype=_dtype_str), sparse.coo_matrix[Any] | Any)
assert_type(sparse.bmat([[csr_arr, None]], dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_spbase_2d, None]], dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.bmat(_blocks_mixed, dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.bmat([[csr_arr, dense_2d]]), Any)
assert_type(sparse.bmat([[csr_arr, dense_2d]], dtype=np.complex64), Any)
sparse.bmat([[dia_arr, csr_arr]]).tocsr()

# block_diag
assert_type(sparse.block_diag([any_arr, any_arr]), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.block_diag([any_arr, any_mat]), sparse.coo_matrix[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.block_diag([dense_2d]), sparse.coo_matrix[ScalarType] | sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.block_diag([any_arr, _i64]), sparse.coo_matrix | sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.block_diag([any_arr, any_arr], dtype="bool"), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.block_diag([any_arr, any_arr], dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(
    sparse.block_diag([any_arr, any_mat], dtype=np.complex64),
    sparse.coo_matrix[np.complex64] | sparse.coo_array[np.complex64, tuple[int, int]],
)
assert_type(sparse.block_diag([any_arr, any_arr], format="bsr"), sparse.bsr_array[ScalarType])
assert_type(sparse.block_diag([any_arr, any_arr], format="csc", dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.block_diag([any_arr, any_arr], format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(sparse.block_diag([any_arr, any_arr], format="dia", dtype="int"), sparse.dia_array[np.int_])
assert_type(sparse.block_diag([any_arr, any_arr], format="dok", dtype="bool"), sparse.dok_array[np.bool, tuple[int, int]])
assert_type(sparse.block_diag([any_arr, any_arr], format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_subtype[sparse.csr_array[np.float64]](sparse.block_diag([csr_arr, csr_arr], format="csr", dtype=_dtype_any))

###
# random_array
assert_type(sparse.random_array(shape_1d), sparse.coo_array[np.float64, tuple[int]])
assert_type(sparse.random_array(shape_2d), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(shape_3d), sparse.coo_array[np.float64, tuple[int, int, int]])
assert_type(sparse.random_array(shape_1d, dtype=sctype), sparse.coo_array[ScalarType, tuple[int]])
assert_type(sparse.random_array(shape_2d, dtype=sctype), sparse.coo_array[ScalarType, tuple[int, int]])
assert_type(sparse.random_array(shape_3d, dtype=sctype), sparse.coo_array[ScalarType, tuple[int, int, int]])
assert_type(sparse.random_array(shape_2d, format="bsr"), sparse.bsr_array[np.float64])
assert_type(sparse.random_array(shape_2d, format="coo"), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(shape_2d, format="csc"), sparse.csc_array[np.float64])
assert_type(sparse.random_array(shape_2d, format="csr"), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(shape_2d, format="dia"), sparse.dia_array[np.float64])
assert_type(sparse.random_array(shape_2d, format="dok"), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(shape_2d, format="lil"), sparse.lil_array[np.float64])
assert_type(sparse.random_array(shape_2d, format="csr", dtype=sctype), sparse.csr_array[ScalarType, tuple[int, int]])
assert_type(sparse.random_array(shape_2d, format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.random_array(shape_2d, format="lil", dtype="int"), sparse.lil_array[Any])
assert_type(sparse.random_array(shape_1d, format="csr"), sparse.csr_array[np.float64, tuple[int]])
assert_type(sparse.random_array(shape_1d, format="dok"), sparse.dok_array[np.float64, tuple[int]])
assert_type(sparse.random_array(shape_3d, format="coo"), sparse.coo_array[np.float64, tuple[int, int, int]])
assert_type(sparse.random_array(shape_nd), sparse.coo_array[Any, tuple[Any, ...]] | Any)
assert_type(sparse.random_array(shape_nd, format="csr", dtype=sctype), sparse.coo_array[Any, tuple[Any, ...]] | Any)
assert_type(sparse.random_array([5, 5], format="csc"), sparse.coo_array[Any, tuple[Any, ...]] | Any)
assert_type(
    sparse.random_array(shape_2d, random_state=0),  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    sparse.coo_array[Any, tuple[Any, ...]] | Any,
)

# random
assert_type(sparse.random(4, 2), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, dtype=sctype), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="bsr"), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="coo"), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="csc"), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="dia"), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="dok"), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="lil"), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="csr", dtype=sctype), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="lil", dtype=complex), sparse.lil_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="dia", dtype="int"), sparse.dia_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, 0.5, "csc"), sparse.csc_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, 0.5, "bsr", complex), sparse.bsr_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, 0.5, "coo", sctype), sparse.coo_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, dtype=_dtype_str), sparse.coo_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(_i64, _i64), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# rand
assert_type(sparse.rand(4, 2), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, dtype=sctype), sparse.coo_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="bsr"), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="coo"), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="csc"), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="dia"), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="dok"), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="lil"), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="csr", dtype=sctype), sparse.csr_matrix[ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="lil", dtype=complex), sparse.lil_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="dia", dtype="int"), sparse.dia_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, 0.5, "csc"), sparse.csc_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, 0.5, "bsr", complex), sparse.bsr_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(_i64, _i64), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
