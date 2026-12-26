from typing import Any, assert_type

import numpy as np
import optype.numpy.compat as npc
from optype.test import assert_subtype

import scipy.sparse as sparse
from ._types import (
    _ScalarType,
    _any_arr,
    _any_mat,
    _bsr_arr,
    _bsr_mat,
    _coo_arr,
    _coo_mat,
    _coo_vec,
    _csc_arr,
    _csc_mat,
    _csr_arr,
    _csr_mat,
    _csr_vec,
    _dia_arr,
    _dia_mat,
    _dok_arr,
    _dok_mat,
    _dok_vec,
    _lil_arr,
    _lil_mat,
)
from scipy.sparse._base import _spbase

_shape_1d: tuple[int]
_shape_2d: tuple[int, int]
_shape_3d: tuple[int, int, int]
_shape_nd: tuple[int, ...]
_coo_1d: sparse.coo_array[_ScalarType, tuple[int]]
_coo_3d: sparse.coo_array[_ScalarType, tuple[int, int, int]]
_coo_4d: sparse.coo_array[_ScalarType, tuple[int, int, int, int]]
_sparray_nd: sparse.sparray[_ScalarType]
_spbase_2d: _spbase[_ScalarType, tuple[int, int]]
_blocks_mixed: list[list[sparse.spmatrix[_ScalarType] | sparse.sparray[_ScalarType, tuple[int, int]] | None]]

_dense_1d: np.ndarray[tuple[int], np.dtype[_ScalarType]]
_dense_1d_f128: np.ndarray[tuple[int], np.dtype[np.float128]]
_dense_1d_c128: np.ndarray[tuple[int], np.dtype[np.complex128]]
_f64_1d: np.ndarray[tuple[int], np.dtype[np.float64]]
_c64_1d: np.ndarray[tuple[int], np.dtype[np.complex64]]
_f32_2d: np.ndarray[tuple[int, int], np.dtype[np.float32]]
_f64_2d: np.ndarray[tuple[int, int], np.dtype[np.float64]]
_f32_mat: np.matrix[tuple[int, int], np.dtype[np.float32]]
_f64_mat: np.matrix[tuple[int, int], np.dtype[np.float64]]
_dense_2d: np.ndarray[tuple[int, int], np.dtype[_ScalarType]]
_dense_1d_list: list[np.ndarray[tuple[int], np.dtype[_ScalarType]]]
_dense_nd: np.ndarray[tuple[int, ...], np.dtype[_ScalarType]]

_sctype: type[_ScalarType]
_dtype_str: str
_dtype_str_opt: str | None
_dtype_any: np.dtype[Any]

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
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
assert_type(sparse.diags_array([_dense_1d, [1.0, 2.0]], offsets=[0, 1]), sparse.dia_array[Any])
assert_type(sparse.diags_array([_dense_1d, [1.0, 2.0]], offsets=[0, 1], format="csr"), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array(_dense_1d_f128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(_dense_1d_c128), sparse.dia_array[np.complex128])
assert_type(sparse.diags_array(_dense_2d, offsets=_py_i_1d), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array(_dense_1d, dtype="bool"), sparse.dia_array[np.bool])
assert_type(sparse.diags_array(_dense_2d, dtype="bool"), sparse.dia_array[np.bool])
assert_type(sparse.diags_array(_dense_1d, dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.diags_array(_dense_2d, dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.diags_array(_dense_1d, dtype=np.float128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(_dense_2d, dtype=np.float128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(_dense_1d, dtype="<c16"), sparse.dia_array[np.complex128])
assert_type(sparse.diags_array(_dense_2d, dtype="<c16"), sparse.dia_array[np.complex128])
assert_type(sparse.diags_array(_dense_2d, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.diags_array(_dense_2d, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.diags_array(_dense_2d, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.diags_array(_dense_2d, format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.diags_array(_dense_2d, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array(_dense_2d, format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.diags_array(_dense_2d, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.diags_array(_dense_1d_list, offsets=_py_i_1d), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array(_dense_1d_list, offsets=_py_i_1d, dtype=np.float128), sparse.dia_array[np.float128])
assert_type(sparse.diags_array(_dense_nd), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array(_dense_nd, dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.diags_array(_dense_1d_list, offsets=_i64_nd), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array(_dense_1d, shape=[5, 5]), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array(_dense_1d, offsets=_i64), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array([_dense_1d, _dense_1d], offsets=[_i64, 0]), sparse.dia_array[_ScalarType])
assert_type(sparse.diags_array([_i64, _i64], offsets=[0, 1], shape=(2, 2), dtype=np.float32), sparse.dia_array[np.float32])
assert_subtype[sparse.dia_array[np.float64]](sparse.diags_array(_dense_1d, dtype=_dtype_any))
assert_type(sparse.diags_array(_dense_1d, format="bsr", dtype=float), sparse.bsr_array[np.float64])
assert_type(sparse.diags_array(_dense_1d, format="coo", dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="csc", dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.diags_array(_dense_1d, format="csr", dtype=float), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="dok", dtype=float), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="lil", dtype=float), sparse.lil_array[np.float64])
assert_type(sparse.diags_array(_dense_1d, format="bsr", dtype=bool), sparse.bsr_array[np.bool])
assert_type(sparse.diags_array(_dense_1d, format="coo", dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="csc", dtype=bool), sparse.csc_array[np.bool])
assert_type(sparse.diags_array(_dense_1d, format="csr", dtype=bool), sparse.csr_array[np.bool, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="dok", dtype=bool), sparse.dok_array[np.bool, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="lil", dtype=bool), sparse.lil_array[np.bool])
assert_type(sparse.diags_array(_dense_1d, format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.diags_array(_dense_1d, format="coo", dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="csc", dtype=int), sparse.csc_array[np.int_])
assert_type(sparse.diags_array(_dense_1d, format="csr", dtype=int), sparse.csr_array[np.int_, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="dok", dtype=int), sparse.dok_array[np.int_, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="lil", dtype=int), sparse.lil_array[np.int_])
assert_type(sparse.diags_array(_dense_1d, format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(sparse.diags_array(_dense_1d, format="coo", dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.diags_array(_dense_1d, format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="dok", dtype=complex), sparse.dok_array[np.complex128, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="lil", dtype=complex), sparse.lil_array[np.complex128])
assert_type(sparse.diags_array(_dense_1d, format="bsr", dtype=np.complex64), sparse.bsr_array[np.complex64])
assert_type(sparse.diags_array(_dense_1d, format="coo", dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="csc", dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.diags_array(_dense_1d, format="csr", dtype=np.complex64), sparse.csr_array[np.complex64, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="dok", dtype=np.complex64), sparse.dok_array[np.complex64, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_type(sparse.diags_array(_dense_1d, format="bsr", dtype=_dtype_str), sparse.bsr_array[Any])
assert_type(sparse.diags_array(_dense_1d, format="coo", dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="csc", dtype=_dtype_str), sparse.csc_array[Any])
assert_type(sparse.diags_array(_dense_1d, format="dok", dtype=_dtype_str), sparse.dok_array[Any, tuple[int, int]])
assert_type(sparse.diags_array(_dense_1d, format="lil", dtype=_dtype_str), sparse.lil_array[Any])
# diags (legacy, `diags_array` is preferred)
assert_type(sparse.diags(_dense_1d), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, _py_i_1d, (5, 5), format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, _py_i_1d, (5, 5), format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, _py_i_1d, (5, 5), format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, _py_i_1d, (5, 5), format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, _py_i_1d, (5, 5), format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, _py_i_1d, (5, 5), format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d, _py_i_1d, (5, 5), format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_2d, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags(_dense_1d_list, _py_i_1d), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags([_dense_1d, [1.0, 2.0]], offsets=[0, 1]), sparse.dia_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.diags([_f64_1d, _c64_1d], offsets=[0, 1]), sparse.dia_matrix[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
# spdiags (legacy, `diags_array` is preferred)
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, 4, 4, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _shape_2d, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, 4, 4, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_2d, _py_i_1d, _shape_2d, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d_list, _py_i_1d, 4, 4), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.spdiags(_dense_1d, _py_i_1d, _i64, _i64), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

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
assert_type(sparse.eye_array(5, 4, dtype=_sctype), sparse.dia_array[_ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=_sctype, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=_sctype, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.eye_array(5, 4, dtype=_sctype, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=_sctype, format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.eye_array(5, 4, dtype=_sctype, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.eye_array(5, 4, dtype=_sctype, format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.eye_array(5, 4, dtype=_sctype, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.eye_array(_i64, _i64, k=_i64), sparse.dia_array[np.float64])
assert_type(sparse.eye_array(5, dtype=bool), sparse.dia_array[np.bool])
assert_type(sparse.eye_array(5, format="bsr", dtype=bool), sparse.bsr_array[np.bool])
assert_type(sparse.eye_array(5, format="coo", dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.eye_array(5, format="csc", dtype=bool), sparse.csc_array[np.bool])
assert_type(sparse.eye_array(5, format="csr", dtype=bool), sparse.csr_array[np.bool, tuple[int, int]])
assert_type(sparse.eye_array(5, format="dok", dtype=bool), sparse.dok_array[np.bool, tuple[int, int]])
assert_type(sparse.eye_array(5, format="lil", dtype=bool), sparse.lil_array[np.bool])
assert_type(sparse.eye_array(5, dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.eye_array(5, format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.eye_array(5, format="coo", dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(sparse.eye_array(5, format="csc", dtype=int), sparse.csc_array[np.int_])
assert_type(sparse.eye_array(5, format="csr", dtype=int), sparse.csr_array[np.int_, tuple[int, int]])
assert_type(sparse.eye_array(5, format="dok", dtype=int), sparse.dok_array[np.int_, tuple[int, int]])
assert_type(sparse.eye_array(5, format="lil", dtype=int), sparse.lil_array[np.int_])
assert_type(sparse.eye_array(5, dtype=complex), sparse.dia_array[np.complex128])
assert_type(sparse.eye_array(5, format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(sparse.eye_array(5, format="coo", dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.eye_array(5, format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.eye_array(5, format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(sparse.eye_array(5, format="dok", dtype=complex), sparse.dok_array[np.complex128, tuple[int, int]])
assert_type(sparse.eye_array(5, format="lil", dtype=complex), sparse.lil_array[np.complex128])
assert_type(sparse.eye_array(5, dtype=_dtype_str), sparse.dia_array[Any])
assert_type(sparse.eye_array(5, format="bsr", dtype=_dtype_str), sparse.bsr_array[Any])
assert_type(sparse.eye_array(5, format="coo", dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.eye_array(5, format="csc", dtype=_dtype_str), sparse.csc_array[Any])
assert_type(sparse.eye_array(5, format="csr", dtype=_dtype_str), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.eye_array(5, format="dok", dtype=_dtype_str), sparse.dok_array[Any, tuple[int, int]])
assert_type(sparse.eye_array(5, format="lil", dtype=_dtype_str), sparse.lil_array[Any])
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
assert_type(sparse.eye(5, 4, dtype=_sctype), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=_sctype, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=_sctype, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=_sctype, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=_sctype, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=_sctype, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=_sctype, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.eye(5, 4, dtype=_sctype, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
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
assert_type(sparse.identity(5, dtype=_sctype), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=_sctype, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=_sctype, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=_sctype, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=_sctype, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=_sctype, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=_sctype, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(5, dtype=_sctype, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.identity(_i64), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# kron
assert_type(sparse.kron(_any_mat, _any_mat), sparse.bsr_matrix[_ScalarType] | sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kron(_dense_2d, _dense_2d), sparse.bsr_matrix[_ScalarType] | sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kron(_any_mat, _any_arr), sparse.bsr_array[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_any_arr, _any_arr), sparse.bsr_array[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_any_arr, _any_mat), sparse.bsr_array[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_dense_2d, _any_arr), sparse.bsr_array[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_any_arr, _dense_2d), sparse.bsr_array[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_any_arr, _any_arr, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.kron(_any_arr, _any_arr, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_any_arr, _any_arr, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.kron(_any_arr, _any_arr, format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_any_arr, _any_arr, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.kron(_any_arr, _any_arr, format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_any_arr, _any_arr, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.kron(_any_arr, _dense_2d, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.kron(_dense_2d, _any_arr, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.kron(_coo_1d, _coo_1d), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, _coo_1d, format="coo"), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, _coo_1d, format="csr"), sparse.csr_array[_ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, _coo_1d, format="dok"), sparse.dok_array[_ScalarType, tuple[int]])
assert_type(sparse.kron(_coo_1d, _csr_arr), sparse.bsr_array[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_csr_arr, _coo_1d, format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_coo_3d, _coo_3d), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.kron(_coo_3d, _coo_3d, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.kron(_sparray_nd, _sparray_nd, format="coo"), sparse.coo_array[_ScalarType, tuple[Any, ...]])
assert_type(sparse.kron(_sparray_nd, _sparray_nd, format="csr"), sparse.csr_array[_ScalarType, tuple[Any, ...]])
assert_type(sparse.kron(_sparray_nd, _sparray_nd, format="dok"), sparse.dok_array[_ScalarType, tuple[Any, ...]])
assert_type(sparse.kron(_csr_arr, _py_i_2d), Any)
assert_type(sparse.kron(_py_i_2d, _csr_mat), Any)
assert_type(sparse.kron(_csr_arr, _py_i_1d), Any)
assert_type(sparse.kron(_py_i_1d, _csr_mat), Any)
sparse.kron(_csr_arr, [[_csr_arr, None]])  # type: ignore[arg-type, type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(sparse.kron(_f32_2d, _f64_2d), Any)
assert_type(sparse.kron(_f32_mat, _f64_mat), Any)
assert_type(sparse.kron(_f64_mat, _f64_2d, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kron(_dense_2d, _coo_3d), Any)
assert_type(sparse.kron(_csr_mat, _csr_arr, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.kron(_csr_mat, _csr_arr, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_csr_mat, _csr_arr, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.kron(_csr_mat, _csr_arr, format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kron(_csr_mat, _csr_arr, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.kron(_csr_mat, _csr_arr, format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])

# kronsum
assert_type(sparse.kronsum(_any_mat, _any_mat), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kronsum(_dense_2d, _dense_2d), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kronsum(_any_mat, _any_arr), sparse.csr_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _any_mat), sparse.csr_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _any_arr), sparse.csr_array[_ScalarType])
assert_type(sparse.kronsum(_dense_2d, _any_arr), sparse.csr_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _dense_2d), sparse.csr_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _any_arr, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _any_arr, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kronsum(_any_arr, _any_arr, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _any_arr, format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kronsum(_any_arr, _any_arr, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _any_arr, format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kronsum(_any_arr, _any_arr, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.kronsum(_any_arr, _dense_2d, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.kronsum(_dense_2d, _any_arr, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.kronsum(_csr_arr, _py_i_2d), Any)
assert_type(sparse.kronsum(_py_i_2d, _csr_mat), Any)
assert_type(sparse.kronsum(_f32_2d, _f64_2d), Any)
assert_type(sparse.kronsum(_f64_mat, _f64_mat), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.kronsum(_csr_mat, _csr_arr, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.kronsum(_csr_mat, _csr_arr, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.kronsum(_csr_mat, _csr_arr, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.kronsum(_csr_mat, _csr_arr, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.kronsum(_csr_mat, _csr_arr, format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])

###
# expand_dims
assert_type(sparse.expand_dims(_coo_vec), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(_coo_vec, axis=1), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(_csr_vec), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(_dok_vec), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.expand_dims(_csr_arr), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(_csr_arr, axis=1), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(_csr_arr, axis=_i64), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(_coo_arr), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.expand_dims(_coo_3d), sparse.coo_array[_ScalarType, tuple[int, int, int, int]])
assert_type(sparse.expand_dims(_coo_3d, axis=2), sparse.coo_array[_ScalarType, tuple[int, int, int, int]])
assert_type(sparse.expand_dims(_coo_4d), sparse.coo_array[_ScalarType, tuple[int, int, int, int, int, *tuple[Any, ...]]])
assert_type(sparse.expand_dims(_csr_mat), sparse.coo_matrix[_ScalarType])
assert_type(sparse.expand_dims(_csr_mat, axis=1), sparse.coo_matrix[_ScalarType])
assert_type(sparse.expand_dims(_sparray_nd), sparse.coo_array[_ScalarType, tuple[int, int, *tuple[Any, ...]]])

###
# swapaxes
assert_type(sparse.swapaxes(_coo_vec, 0, 0), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(sparse.swapaxes(_csr_arr, 0, 1), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.swapaxes(_csr_arr, 0, _i64), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.swapaxes(_coo_3d, 0, 2), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.swapaxes(_csr_mat, 0, 1), sparse.coo_matrix[_ScalarType])

###
# permute_dims
assert_type(sparse.permute_dims(_csr_arr, (1, 0)), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.permute_dims(_coo_1d, (_i64,)), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(sparse.permute_dims(_csr_arr), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.permute_dims(_csr_arr, None, copy=True), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.permute_dims(_coo_3d, (2, 0, 1)), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.permute_dims(_csr_mat, (1, 0)), sparse.coo_matrix[_ScalarType])
assert_type(sparse.permute_dims(_csr_mat), sparse.coo_matrix[_ScalarType])

###
# matrix_transpose
assert_type(sparse.matrix_transpose(_coo_arr), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.matrix_transpose(_coo_mat), sparse.coo_matrix[_ScalarType])

###
# hstack (same as vstack)
assert_type(sparse.hstack([_bsr_mat, _bsr_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.hstack([_coo_mat, _coo_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.hstack([_csc_mat, _csc_mat]), sparse.csc_matrix[_ScalarType])
assert_type(sparse.hstack([_csr_mat, _csr_mat]), sparse.csr_matrix[_ScalarType])
assert_type(sparse.hstack([_dia_mat, _dia_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.hstack([_dok_mat, _dok_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.hstack([_lil_mat, _lil_mat]), sparse.coo_matrix[_ScalarType])

assert_type(sparse.hstack([_bsr_arr, _bsr_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_coo_arr, _coo_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_csc_arr, _csc_arr]), sparse.csc_array[_ScalarType])
assert_type(sparse.hstack([_csr_arr, _csr_arr]), sparse.csr_array[_ScalarType])
assert_type(sparse.hstack([_dia_arr, _dia_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_dok_arr, _dok_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_lil_arr, _lil_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])

assert_type(sparse.hstack([_bsr_arr, _bsr_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([_coo_arr, _coo_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([_csc_arr, _csc_arr], dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.hstack([_csr_arr, _csr_arr], dtype=np.complex64), sparse.csr_array[np.complex64])
assert_type(sparse.hstack([_dia_arr, _dia_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([_dok_arr, _dok_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.hstack([_lil_arr, _lil_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])

assert_type(sparse.hstack([_bsr_arr, _bsr_arr], dtype=_sctype), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_coo_arr, _coo_arr], dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.hstack([_csc_arr, _csc_arr], dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.hstack([_csr_arr, _csr_arr], dtype=float), sparse.csr_array[np.float64])
assert_type(sparse.hstack([_dia_arr, _dia_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.hstack([_dok_arr, _dok_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.hstack([_lil_arr, _lil_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])

assert_type(sparse.hstack([_coo_arr, _coo_arr], format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.hstack([_csc_arr, _csc_arr], format="bsr", dtype=np.complex64), sparse.bsr_array[np.complex64])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.hstack([_dia_arr, _dia_arr], format="bsr", dtype=float), sparse.bsr_array[np.float64])
assert_type(sparse.hstack([_dok_arr, _dok_arr], format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(
    sparse.hstack([_csc_arr, _csc_arr], format="coo", dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.hstack([_csc_arr, _csc_arr], format="csc", dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(
    sparse.hstack([_csc_arr, _csc_arr], format="csr", dtype=np.complex64), sparse.csr_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.hstack([_csc_arr, _csc_arr], format="dia", dtype=np.complex64), sparse.dia_array[np.complex64])
assert_type(
    sparse.hstack([_csc_arr, _csc_arr], format="dok", dtype=np.complex64), sparse.dok_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.hstack([_csc_arr, _csc_arr], format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_type(sparse.hstack([_csr_mat, _dense_2d]), Any)
sparse.hstack([_dia_arr, _csr_arr]).tocsr()
assert_type(sparse.hstack([_csr_arr, None]), Any)
assert_subtype[sparse.csr_array[np.float64]](sparse.hstack([_csr_arr, _csr_arr], format="csr", dtype=_dtype_any))
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="coo", dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csc", dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dia", dtype=float), sparse.dia_array[np.float64])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dok", dtype=float), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="lil", dtype=float), sparse.lil_array[np.float64])
assert_type(sparse.hstack([_bsr_arr, _bsr_arr], dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="bsr", dtype=bool), sparse.bsr_array[np.bool])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="coo", dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csc", dtype=bool), sparse.csc_array[np.bool])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csr", dtype=bool), sparse.csr_array[np.bool, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dia", dtype=bool), sparse.dia_array[np.bool])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dok", dtype=bool), sparse.dok_array[np.bool, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="lil", dtype=bool), sparse.lil_array[np.bool])
assert_type(sparse.hstack([_bsr_arr, _bsr_arr], dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="coo", dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csc", dtype=int), sparse.csc_array[np.int_])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csr", dtype=int), sparse.csr_array[np.int_, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dia", dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dok", dtype=int), sparse.dok_array[np.int_, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="lil", dtype=int), sparse.lil_array[np.int_])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="coo", dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dia", dtype=complex), sparse.dia_array[np.complex128])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dok", dtype=complex), sparse.dok_array[np.complex128, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="lil", dtype=complex), sparse.lil_array[np.complex128])
assert_type(sparse.hstack([_csr_arr, _csr_arr], dtype=_dtype_str), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="bsr", dtype=_dtype_str), sparse.bsr_array[Any])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="coo", dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csc", dtype=_dtype_str), sparse.csc_array[Any])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="csr", dtype=_dtype_str), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dia", dtype=_dtype_str), sparse.dia_array[Any])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="dok", dtype=_dtype_str), sparse.dok_array[Any, tuple[int, int]])
assert_type(sparse.hstack([_csr_arr, _csr_arr], format="lil", dtype=_dtype_str), sparse.lil_array[Any])

###
# vstack
assert_type(sparse.vstack([_bsr_mat, _bsr_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.vstack([_coo_mat, _coo_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.vstack([_csc_mat, _csc_mat]), sparse.csc_matrix[_ScalarType])
assert_type(sparse.vstack([_csr_mat, _csr_mat]), sparse.csr_matrix[_ScalarType])
assert_type(sparse.vstack([_dia_mat, _dia_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.vstack([_dok_mat, _dok_mat]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.vstack([_lil_mat, _lil_mat]), sparse.coo_matrix[_ScalarType])

assert_type(sparse.vstack([_bsr_arr, _bsr_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_coo_arr, _coo_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_csc_arr, _csc_arr]), sparse.csc_array[_ScalarType])
assert_type(sparse.vstack([_csr_arr, _csr_arr]), sparse.csr_array[_ScalarType])
assert_type(sparse.vstack([_dia_arr, _dia_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_dok_arr, _dok_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_lil_arr, _lil_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])

assert_type(sparse.vstack([_bsr_arr, _bsr_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([_coo_arr, _coo_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([_csc_arr, _csc_arr], dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.vstack([_csr_arr, _csr_arr], dtype=np.complex64), sparse.csr_array[np.complex64])
assert_type(sparse.vstack([_dia_arr, _dia_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([_dok_arr, _dok_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.vstack([_lil_arr, _lil_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])

assert_type(sparse.vstack([_bsr_arr, _bsr_arr], dtype=_sctype), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_coo_arr, _coo_arr], dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.vstack([_csc_arr, _csc_arr], dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.vstack([_csr_arr, _csr_arr], dtype=float), sparse.csr_array[np.float64])
assert_type(sparse.vstack([_dia_arr, _dia_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.vstack([_dok_arr, _dok_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.vstack([_lil_arr, _lil_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])

assert_type(sparse.vstack([_coo_arr, _coo_arr], format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.vstack([_csc_arr, _csc_arr], format="bsr", dtype=np.complex64), sparse.bsr_array[np.complex64])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.vstack([_dia_arr, _dia_arr], format="bsr", dtype=float), sparse.bsr_array[np.float64])
assert_type(sparse.vstack([_dok_arr, _dok_arr], format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(
    sparse.vstack([_csc_arr, _csc_arr], format="coo", dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.vstack([_csc_arr, _csc_arr], format="csc", dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(
    sparse.vstack([_csc_arr, _csc_arr], format="csr", dtype=np.complex64), sparse.csr_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.vstack([_csc_arr, _csc_arr], format="dia", dtype=np.complex64), sparse.dia_array[np.complex64])
assert_type(
    sparse.vstack([_csc_arr, _csc_arr], format="dok", dtype=np.complex64), sparse.dok_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.vstack([_csc_arr, _csc_arr], format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_type(sparse.vstack([_csr_arr, _dense_1d], format="csr"), Any)
assert_type(sparse.vstack([_csr_arr, None], format="csr"), Any)
assert_subtype[sparse.csr_array[np.float64]](sparse.vstack([_csr_arr, _csr_arr], format="csr", dtype=_dtype_any))
sparse.vstack([_dia_arr, _csr_arr]).tocsr()
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="coo", dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csc", dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dia", dtype=float), sparse.dia_array[np.float64])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dok", dtype=float), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="lil", dtype=float), sparse.lil_array[np.float64])
assert_type(sparse.vstack([_bsr_arr, _bsr_arr], dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="bsr", dtype=bool), sparse.bsr_array[np.bool])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="coo", dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csc", dtype=bool), sparse.csc_array[np.bool])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csr", dtype=bool), sparse.csr_array[np.bool, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dia", dtype=bool), sparse.dia_array[np.bool])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dok", dtype=bool), sparse.dok_array[np.bool, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="lil", dtype=bool), sparse.lil_array[np.bool])
assert_type(sparse.vstack([_bsr_arr, _bsr_arr], dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="coo", dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csc", dtype=int), sparse.csc_array[np.int_])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csr", dtype=int), sparse.csr_array[np.int_, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dia", dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dok", dtype=int), sparse.dok_array[np.int_, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="lil", dtype=int), sparse.lil_array[np.int_])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="coo", dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dia", dtype=complex), sparse.dia_array[np.complex128])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dok", dtype=complex), sparse.dok_array[np.complex128, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="lil", dtype=complex), sparse.lil_array[np.complex128])
assert_type(sparse.vstack([_csr_arr, _csr_arr], dtype=_dtype_str), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="bsr", dtype=_dtype_str), sparse.bsr_array[Any])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="coo", dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csc", dtype=_dtype_str), sparse.csc_array[Any])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="csr", dtype=_dtype_str), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dia", dtype=_dtype_str), sparse.dia_array[Any])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="dok", dtype=_dtype_str), sparse.dok_array[Any, tuple[int, int]])
assert_type(sparse.vstack([_csr_arr, _csr_arr], format="lil", dtype=_dtype_str), sparse.lil_array[Any])

###
# block_array
assert_type(sparse.block_array([[_bsr_mat]]), sparse.coo_array[_ScalarType, tuple[int, int]] | Any)
assert_type(sparse.block_array([[_lil_mat]], dtype=_dtype_str_opt), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[_lil_mat]], dtype=_i64), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[_bsr_arr]]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_array([[_coo_arr]], dtype=int), sparse.coo_array[np.int64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], dtype=_sctype), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_array([[_lil_arr]], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.block_array([[_csr_arr, None]]), sparse.coo_array[_ScalarType, tuple[int, int]] | Any)
assert_type(sparse.block_array([[_csr_arr, None]], dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[_csr_arr, _dense_2d]]), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.block_array([[_csr_arr, _dense_2d]], format="csr"), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.block_array(_blocks_mixed, dtype=float), sparse.coo_array[Any, tuple[int, int]] | Any)
# https://github.com/facebook/pyrefly/issues/2527
assert_type(sparse.block_array([[_coo_arr, None]], format="bsr", dtype="float"), sparse.bsr_array[np.float64])
assert_type(sparse.block_array([[_dia_arr], [None]], format="dok", dtype=complex), sparse.dok_array[np.complex128])
# NOTE: mypy reports false positive errors here, because of join vs. union approach
assert_type(sparse.block_array([[_csr_arr, None], [None, _dok_arr]], format="dia"), sparse.dia_array[_ScalarType])  # type: ignore[assert-type]
assert_subtype[sparse.csr_array[np.float64]](sparse.block_array([[_csr_arr, _csr_arr]], format="csr", dtype=_dtype_any))
assert_type(sparse.block_array([[_csr_arr]], format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.block_array([[_csr_arr]], format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.block_array([[_csr_arr]], format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.block_array([[_csr_arr]], format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_array([[_bsr_arr]], dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="coo", dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="csc", dtype=float), sparse.csc_array[np.float64])
assert_type(sparse.block_array([[_csr_arr]], format="dia", dtype=float), sparse.dia_array[np.float64])
assert_type(sparse.block_array([[_csr_arr]], format="dok", dtype=float), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="lil", dtype=float), sparse.lil_array[np.float64])
assert_type(sparse.block_array([[_bsr_arr]], dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="bsr", dtype=bool), sparse.bsr_array[np.bool])
assert_type(sparse.block_array([[_csr_arr]], format="coo", dtype=bool), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="csc", dtype=bool), sparse.csc_array[np.bool])
assert_type(sparse.block_array([[_csr_arr]], format="csr", dtype=bool), sparse.csr_array[np.bool, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="dia", dtype=bool), sparse.dia_array[np.bool])
assert_type(sparse.block_array([[_csr_arr]], format="dok", dtype=bool), sparse.dok_array[np.bool, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="lil", dtype=bool), sparse.lil_array[np.bool])
assert_type(sparse.block_array([[_csr_arr]], format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.block_array([[_csr_arr]], format="coo", dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="csc", dtype=int), sparse.csc_array[np.int_])
assert_type(sparse.block_array([[_csr_arr]], format="csr", dtype=int), sparse.csr_array[np.int_, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="dia", dtype=int), sparse.dia_array[np.int_])
assert_type(sparse.block_array([[_csr_arr]], format="dok", dtype=int), sparse.dok_array[np.int_, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="lil", dtype=int), sparse.lil_array[np.int_])
assert_type(sparse.block_array([[_bsr_arr]], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(sparse.block_array([[_csr_arr]], format="coo", dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.block_array([[_csr_arr]], format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="dia", dtype=complex), sparse.dia_array[np.complex128])
assert_type(sparse.block_array([[_csr_arr]], format="lil", dtype=complex), sparse.lil_array[np.complex128])
assert_type(sparse.block_array([[_csr_arr]], format="bsr", dtype=np.complex64), sparse.bsr_array[np.complex64])
assert_type(sparse.block_array([[_csr_arr]], format="coo", dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="csc", dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(sparse.block_array([[_csr_arr]], format="csr", dtype=np.complex64), sparse.csr_array[np.complex64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="dia", dtype=np.complex64), sparse.dia_array[np.complex64])
assert_type(sparse.block_array([[_csr_arr]], format="dok", dtype=np.complex64), sparse.dok_array[np.complex64, tuple[int, int]])
assert_type(sparse.block_array([[_csr_arr]], format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_type(sparse.block_array([[_bsr_arr]], dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.block_array([[_csr_mat]], format="bsr"), sparse.bsr_array[Any])
assert_type(sparse.block_array([[_csr_mat]], format="csc"), sparse.csc_array[Any])
assert_type(sparse.block_array([[_csr_mat]], format="dok"), sparse.dok_array[Any, tuple[int, int]])
assert_type(sparse.block_array([[_csr_mat]], format="lil"), sparse.lil_array[Any])

# bmat (legacy, `block_array` is preferred)
assert_type(sparse.bmat([[_bsr_mat]]), sparse.coo_matrix[_ScalarType])
assert_type(sparse.bmat([[_dia_mat]], dtype=np.int_), sparse.coo_matrix[np.int_])
assert_type(sparse.bmat([[_bsr_arr]]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.bmat([[_dia_arr]], dtype=np.int_), sparse.coo_array[np.int_, tuple[int, int]])
# NOTE: mypy reports false positive errors here, because of join vs. union approach
assert_type(sparse.bmat([[_csr_mat], [None]]), sparse.coo_matrix[_ScalarType] | Any)  # type: ignore[assert-type]
assert_type(sparse.bmat([[_dok_mat], [None]], dtype=np.complex64), sparse.coo_matrix[np.complex64] | Any)
assert_type(sparse.bmat([[_csr_arr], [None]]), sparse.coo_array[_ScalarType, tuple[int, int]] | Any)  # type: ignore[assert-type]
assert_type(sparse.bmat([[_dok_arr], [None]], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_spbase_2d, None]]), sparse.coo_array[_ScalarType, tuple[int, int]] | Any)
assert_type(sparse.bmat(_blocks_mixed), sparse.coo_array[_ScalarType, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_spbase_2d, None]], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]] | Any)
assert_type(sparse.bmat(_blocks_mixed, dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_csr_mat]], format="csr"), _SpMatrix[_ScalarType])
assert_type(sparse.bmat([[_csr_arr, None], [None, _csr_arr]], format="csr"), Any)
assert_type(sparse.bmat(_blocks_mixed, format="csr"), Any)
assert_type(sparse.bmat([[_csr_mat]], format="csc", dtype=_sctype), _SpMatrix[_ScalarType])
assert_type(sparse.bmat([[_csr_mat]], format="csc", dtype=np.float64), _SpMatrix[np.float64])
assert_type(
    sparse.bmat([[_csr_arr]], format="csc", dtype=np.complex64),
    _SpMatrix[np.complex64] | sparse.sparray[np.complex64, tuple[int, int]],
)
assert_type(sparse.bmat([[_csr_mat]], format="coo", dtype=_dtype_str), _SpMatrix[Any])
assert_type(sparse.bmat([[_csr_arr]], format="coo", dtype=_dtype_str), _SpMatrix[Any] | sparse.sparray[Any, tuple[int, int]])
assert_type(sparse.bmat([[_csr_mat]], dtype=_dtype_str), sparse.csr_matrix[Any])
assert_type(sparse.bmat([[_csr_mat, None]], dtype=_dtype_str), sparse.coo_matrix[Any] | Any)
assert_type(sparse.bmat([[_csr_arr, None]], dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_spbase_2d, None]], dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.bmat(_blocks_mixed, dtype=_dtype_str), sparse.coo_array[Any, tuple[int, int]] | Any)
assert_type(sparse.bmat([[_csr_arr, _dense_2d]]), Any)
assert_type(sparse.bmat([[_csr_arr, _dense_2d]], dtype=np.complex64), Any)
sparse.bmat([[_dia_arr, _csr_arr]]).tocsr()
assert_type(sparse.bmat([[_csr_mat, None]]), sparse.coo_matrix[_ScalarType] | Any)

# block_diag
assert_type(sparse.block_diag([_any_arr, _any_arr]), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(
    sparse.block_diag([_any_arr, _any_mat]), sparse.coo_matrix[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]]
)
assert_type(sparse.block_diag([_dense_2d]), sparse.coo_matrix[_ScalarType] | sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _i64]), sparse.coo_matrix | sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], dtype="bool"), sparse.coo_array[np.bool, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], dtype=int), sparse.coo_array[np.int_, tuple[int, int]])
assert_type(
    sparse.block_diag([_any_arr, _any_mat], dtype=np.complex64),
    sparse.coo_matrix[np.complex64] | sparse.coo_array[np.complex64, tuple[int, int]],
)
assert_type(sparse.block_diag([_any_arr, _any_arr], format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csc", dtype=float), sparse.csc_array[np.float64])
assert_type(
    sparse.block_diag([_any_arr, _any_arr], format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]]
)
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dia", dtype="int"), sparse.dia_array[np.int_])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dok", dtype="bool"), sparse.dok_array[np.bool, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="lil", dtype=np.complex64), sparse.lil_array[np.complex64])
assert_subtype[sparse.csr_array[np.float64]](sparse.block_diag([_csr_arr, _csr_arr], format="csr", dtype=_dtype_any))
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.block_diag([_any_arr, _any_arr], dtype=float), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="bsr", dtype=float), sparse.bsr_array[np.float64])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dia", dtype=float), sparse.dia_array[np.float64])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dok", dtype=float), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="lil", dtype=float), sparse.lil_array[np.float64])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="bsr", dtype=bool), sparse.bsr_array[np.bool])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csc", dtype=bool), sparse.csc_array[np.bool])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csr", dtype=bool), sparse.csr_array[np.bool, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dia", dtype=bool), sparse.dia_array[np.bool])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="lil", dtype=bool), sparse.lil_array[np.bool])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="bsr", dtype=int), sparse.bsr_array[np.int_])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csc", dtype=int), sparse.csc_array[np.int_])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csr", dtype=int), sparse.csr_array[np.int_, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dok", dtype=int), sparse.dok_array[np.int_, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="lil", dtype=int), sparse.lil_array[np.int_])
assert_type(sparse.block_diag([_any_arr, _any_arr], dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dia", dtype=complex), sparse.dia_array[np.complex128])
assert_type(
    sparse.block_diag([_any_arr, _any_arr], format="dok", dtype=complex), sparse.dok_array[np.complex128, tuple[int, int]]
)
assert_type(sparse.block_diag([_any_arr, _any_arr], format="lil", dtype=complex), sparse.lil_array[np.complex128])
assert_type(sparse.block_diag([_any_arr, _any_arr], dtype=np.complex64), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="bsr", dtype=np.complex64), sparse.bsr_array[np.complex64])
assert_type(sparse.block_diag([_any_arr, _any_arr], format="csc", dtype=np.complex64), sparse.csc_array[np.complex64])
assert_type(
    sparse.block_diag([_any_arr, _any_arr], format="csr", dtype=np.complex64), sparse.csr_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.block_diag([_any_arr, _any_arr], format="dia", dtype=np.complex64), sparse.dia_array[np.complex64])
assert_type(
    sparse.block_diag([_any_arr, _any_arr], format="dok", dtype=np.complex64), sparse.dok_array[np.complex64, tuple[int, int]]
)
assert_type(sparse.block_diag([_any_mat, _any_mat], format="bsr"), sparse.bsr_array[_ScalarType] | sparse.bsr_matrix[_ScalarType])
assert_type(sparse.block_diag([_any_mat, _any_mat], format="csc"), sparse.csc_array[_ScalarType] | sparse.csc_matrix[_ScalarType])
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="csr"),
    sparse.csr_array[_ScalarType, tuple[int, int]] | sparse.csr_matrix[_ScalarType],
)
assert_type(sparse.block_diag([_any_mat, _any_mat], format="dia"), sparse.dia_array[_ScalarType] | sparse.dia_matrix[_ScalarType])
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="dok"),
    sparse.dok_array[_ScalarType, tuple[int, int]] | sparse.dok_matrix[_ScalarType],
)
assert_type(sparse.block_diag([_any_mat, _any_mat], format="lil"), sparse.lil_array[_ScalarType] | sparse.lil_matrix[_ScalarType])
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="bsr", dtype=np.complex64),
    sparse.bsr_array[np.complex64] | sparse.bsr_matrix[np.complex64],
)
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="csc", dtype=np.complex64),
    sparse.csc_array[np.complex64] | sparse.csc_matrix[np.complex64],
)
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="csr", dtype=np.complex64),
    sparse.csr_array[np.complex64, tuple[int, int]] | sparse.csr_matrix[np.complex64],
)
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="dia", dtype=np.complex64),
    sparse.dia_array[np.complex64] | sparse.dia_matrix[np.complex64],
)
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="dok", dtype=np.complex64),
    sparse.dok_array[np.complex64, tuple[int, int]] | sparse.dok_matrix[np.complex64],
)
assert_type(
    sparse.block_diag([_any_mat, _any_mat], format="lil", dtype=np.complex64),
    sparse.lil_array[np.complex64] | sparse.lil_matrix[np.complex64],
)
assert_type(sparse.block_diag([_any_arr, _i64], format="bsr"), sparse.bsr_array[Any] | sparse.bsr_matrix[Any])
assert_type(sparse.block_diag([_any_arr, _i64], format="csc"), sparse.csc_array[Any] | sparse.csc_matrix[Any])
assert_type(sparse.block_diag([_any_arr, _i64], format="csr"), sparse.csr_array[Any, tuple[int, int]] | sparse.csr_matrix[Any])
assert_type(sparse.block_diag([_any_arr, _i64], format="dia"), sparse.dia_array[Any] | sparse.dia_matrix[Any])
assert_type(sparse.block_diag([_any_arr, _i64], format="dok"), sparse.dok_array[Any, tuple[int, int]] | sparse.dok_matrix[Any])
assert_type(sparse.block_diag([_any_arr, _i64], format="lil"), sparse.lil_array[Any] | sparse.lil_matrix[Any])

###
# random_array
assert_type(sparse.random_array(_shape_1d), sparse.coo_array[np.float64, tuple[int]])
assert_type(sparse.random_array(_shape_2d), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(_shape_3d), sparse.coo_array[np.float64, tuple[int, int, int]])
assert_type(sparse.random_array(_shape_1d, dtype=_sctype), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(sparse.random_array(_shape_2d, dtype=_sctype), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.random_array(_shape_3d, dtype=_sctype), sparse.coo_array[_ScalarType, tuple[int, int, int]])
assert_type(sparse.random_array(_shape_2d, format="bsr"), sparse.bsr_array[np.float64])
assert_type(sparse.random_array(_shape_2d, format="coo"), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="csc"), sparse.csc_array[np.float64])
assert_type(sparse.random_array(_shape_2d, format="csr"), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="dia"), sparse.dia_array[np.float64])
assert_type(sparse.random_array(_shape_2d, format="dok"), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="lil"), sparse.lil_array[np.float64])
assert_type(sparse.random_array(_shape_2d, format="csr", dtype=_sctype), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="csc", dtype=complex), sparse.csc_array[np.complex128])
assert_type(sparse.random_array(_shape_2d, format="lil", dtype="int"), sparse.lil_array[Any])
assert_type(sparse.random_array(_shape_1d, format="csr"), sparse.csr_array[np.float64, tuple[int]])
assert_type(sparse.random_array(_shape_1d, format="dok"), sparse.dok_array[np.float64, tuple[int]])
assert_type(sparse.random_array(_shape_3d, format="coo"), sparse.coo_array[np.float64, tuple[int, int, int]])
assert_type(sparse.random_array(_shape_nd), sparse.coo_array[Any, tuple[Any, ...]] | Any)
assert_type(sparse.random_array(_shape_nd, format="csr", dtype=_sctype), sparse.coo_array[Any, tuple[Any, ...]] | Any)
assert_type(sparse.random_array([5, 5], format="csc"), sparse.coo_array[Any, tuple[Any, ...]] | Any)
assert_type(
    sparse.random_array(_shape_2d, random_state=0),  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    sparse.coo_array[Any, tuple[Any, ...]] | Any,
)
assert_type(sparse.random_array(_shape_2d, format="bsr", dtype=_sctype), sparse.bsr_array[_ScalarType])
assert_type(sparse.random_array(_shape_2d, format="csc", dtype=_sctype), sparse.csc_array[_ScalarType])
assert_type(sparse.random_array(_shape_2d, format="dia", dtype=_sctype), sparse.dia_array[_ScalarType])
assert_type(sparse.random_array(_shape_2d, format="dok", dtype=_sctype), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="lil", dtype=_sctype), sparse.lil_array[_ScalarType])
assert_type(sparse.random_array(_shape_2d, dtype=complex), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="bsr", dtype=complex), sparse.bsr_array[np.complex128])
assert_type(sparse.random_array(_shape_2d, format="csr", dtype=complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="dia", dtype=complex), sparse.dia_array[np.complex128])
assert_type(sparse.random_array(_shape_2d, format="dok", dtype=complex), sparse.dok_array[np.complex128, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="lil", dtype=complex), sparse.lil_array[np.complex128])
assert_type(sparse.random_array(_shape_2d, dtype=bool), sparse.coo_array[Any, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="bsr", dtype=bool), sparse.bsr_array[Any])
assert_type(sparse.random_array(_shape_2d, format="csc", dtype=bool), sparse.csc_array[Any])
assert_type(sparse.random_array(_shape_2d, format="csr", dtype=bool), sparse.csr_array[Any, tuple[int, int]])
assert_type(sparse.random_array(_shape_2d, format="dia", dtype=bool), sparse.dia_array[Any])
assert_type(sparse.random_array(_shape_2d, format="dok", dtype=bool), sparse.dok_array[Any, tuple[int, int]])

# random
assert_type(sparse.random(4, 2), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, dtype=_sctype), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="bsr"), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="coo"), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="csc"), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="dia"), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="dok"), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="lil"), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="csr", dtype=_sctype), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="lil", dtype=complex), sparse.lil_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, format="dia", dtype="int"), sparse.dia_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, 0.5, "csc"), sparse.csc_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, 0.5, "bsr", complex), sparse.bsr_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, 0.5, "coo", _sctype), sparse.coo_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(4, 2, dtype=_dtype_str), sparse.coo_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.random(_i64, _i64), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# rand
assert_type(sparse.rand(4, 2), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, dtype=_sctype), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="bsr"), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="coo"), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="csc"), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="csr"), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="dia"), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="dok"), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="lil"), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="csr", dtype=_sctype), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="lil", dtype=complex), sparse.lil_matrix[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, format="dia", dtype="int"), sparse.dia_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, 0.5, "csc"), sparse.csc_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(4, 2, 0.5, "bsr", complex), sparse.bsr_matrix)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.rand(_i64, _i64), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
