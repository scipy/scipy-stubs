# ruff: file-ignore[commented-out-code]

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from optype.test import assert_subtype

import scipy.sparse as sparse
from ._types import (
    _ScalarType,
    _any_arr,
    _any_mat,
    _bsr_arr,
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
    _lil_arr,
    _lil_mat,
)
from scipy.sparse._base import _CanAsComplex128, _CanAsFloat64, _CanDataAsFloat64, _CanPromote, _spbase

_i64_1d: np.ndarray[tuple[int], np.dtype[np.int64]]
_i64_2d: np.ndarray[tuple[int, int], np.dtype[np.int64]]
_f64_2d: np.ndarray[tuple[int, int], np.dtype[np.float64]]

_shape_2d: tuple[int, int]
_dense_2d: np.ndarray[tuple[int, int], np.dtype[_ScalarType]]

_b_1d: np.ndarray[tuple[int], np.dtype[np.bool]]
_i8_1d: np.ndarray[tuple[int], np.dtype[np.int8]]
_i32_1d: np.ndarray[tuple[int], np.dtype[np.int32]]
_f32_1d: np.ndarray[tuple[int], np.dtype[np.float32]]
_f64_1d: np.ndarray[tuple[int], np.dtype[np.float64]]
_f80_1d: np.ndarray[tuple[int], np.dtype[npc.floating80]]
_c64_1d: np.ndarray[tuple[int], np.dtype[np.complex64]]
_c128_1d: np.ndarray[tuple[int], np.dtype[np.complex128]]
_any_1d: onp.Array1D[Any]

_csr_mat_bool: sparse.csr_matrix[np.bool]
_csr_mat_u8: sparse.csr_matrix[np.uint8]
_csr_mat_i8: sparse.csr_matrix[np.int8]
_csr_mat_i16: sparse.csr_matrix[np.int16]
_csr_mat_i64: sparse.csr_matrix[np.int64]
_csr_mat_f32: sparse.csr_matrix[np.float32]
_csr_mat_f64: sparse.csr_matrix[np.float64]
_csr_mat_c64: sparse.csr_matrix[np.complex64]
_csr_mat_c128: sparse.csr_matrix[np.complex128]
_csr_mat_f80: sparse.csr_matrix[npc.floating80]
_csr_mat_c160: sparse.csr_matrix[npc.complexfloating160]
_dia_mat_f32: sparse.dia_matrix[np.float32]
_dia_mat_f64: sparse.dia_matrix[np.float64]
_spmat_f32: sparse.spmatrix[np.float32]
_spmat_i64: sparse.spmatrix[np.int64]
_spmat_f64: sparse.spmatrix[np.float64]
_spmat_c128: sparse.spmatrix[np.complex128]
_sparr_1d_f64: sparse.sparray[np.float64, tuple[int]]
_sparr_f64: sparse.sparray[np.float64, tuple[int, int]]
_csr_arr_bool: sparse.csr_array[np.bool, tuple[int, int]]
_csr_arr_i8: sparse.csr_array[np.int8, tuple[int, int]]
_csr_arr_i64: sparse.csr_array[np.int64, tuple[int, int]]
_csr_arr_f32: sparse.csr_array[np.float32, tuple[int, int]]
_csr_arr_f64: sparse.csr_array[np.float64, tuple[int, int]]
_csr_arr_f80: sparse.csr_array[npc.floating80, tuple[int, int]]
_csr_arr_c128: sparse.csr_array[np.complex128, tuple[int, int]]
_csr_arr_c160: sparse.csr_array[npc.complexfloating160, tuple[int, int]]

_coo_arr_f64: sparse.coo_array[np.float64]
_csc_arr_f64: sparse.csc_array[np.float64]
_csc_mat_f64: sparse.csc_matrix[np.float64]
_bsr_mat_f64: sparse.bsr_matrix[np.float64]
_bsr_arr_f64: sparse.bsr_array[np.float64]
_dia_arr_f32: sparse.dia_array[np.float32]
_dia_arr_f64: sparse.dia_array[np.float64]
_csr_arr_1d_i8: sparse.csr_array[np.int8, tuple[int]]
_csr_arr_1d_i16: sparse.csr_array[np.int16, tuple[int]]
_csr_arr_1d_i32: sparse.csr_array[np.int32, tuple[int]]
_csr_arr_1d_i64: sparse.csr_array[np.int64, tuple[int]]
_csr_arr_1d_f32: sparse.csr_array[np.float32, tuple[int]]
_csr_arr_1d_f64: sparse.csr_array[np.float64, tuple[int]]
_csr_arr_1d_c64: sparse.csr_array[np.complex64, tuple[int]]
_csr_arr_1d_c128: sparse.csr_array[np.complex128, tuple[int]]
_coo_arr_1d_u8: sparse.coo_array[np.uint8, tuple[int]]
_coo_arr_1d_f32: sparse.coo_array[np.float32, tuple[int]]
_coo_arr_1d_f64: sparse.coo_array[np.float64, tuple[int]]
_dok_arr_1d_f64: sparse.dok_array[np.float64, tuple[int]]
_csr_arr_1d2d_f32: sparse.csr_array[np.float32, tuple[int] | tuple[int, int]]
_coo_arr_1d2d_f32: sparse.coo_array[np.float32, tuple[int] | tuple[int, int]]
_coo_arr_3d_u8: sparse.coo_array[np.uint8, tuple[int, int, int]]
_coo_arr_3d_f32: sparse.coo_array[np.float32, tuple[int, int, int]]
_coo_arr_3d_f64: sparse.coo_array[np.float64, tuple[int, int, int]]
_coo_arr_nd_f32: sparse.coo_array[np.float32, tuple[int, *tuple[int, ...]]]
_coo_arr_nd_f64: sparse.coo_array[np.float64, tuple[int, *tuple[int, ...]]]
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_f64_0d2d: float | onp.Array2D[np.float64]
_f64_np_0d2d: np.float64 | onp.Array2D[np.float64]
_csr_arr_nd_f32 = sparse.csr_array(_f32_nd)
_csr_arr_nd_f64 = sparse.csr_array(_f64_nd)

class _CSRSub(sparse.csr_array[np.float64, tuple[int, int]]): ...

_csr_sub: _CSRSub

_csr_inplace: sparse.csr_array[np.float64, tuple[int, int]]
_csr_inplace_f32: sparse.csr_array[np.float32, tuple[int, int]]
_coo_inplace: sparse.coo_array[np.float64, tuple[int, int]]
_dok_inplace: sparse.dok_array[np.float64, tuple[int, int]]

_dtype_str: str
_i64: np.int64

###
# utility functions

assert_type(sparse.issparse(_coo_mat), bool)
assert_type(sparse.issparse(_coo_arr), bool)
assert_type(sparse.issparse(_i64_2d), bool)

assert_type(sparse.isspmatrix_csr(_csr_mat), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.isspmatrix_csc(_csr_mat), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.isspmatrix_coo(_coo_mat), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.isspmatrix_dia(_dia_mat), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.isspmatrix_dok(_dok_mat), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.isspmatrix_lil(_lil_mat), bool)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(sparse.issparse("duck"), bool)

###
# constructors with different formats

assert_type(sparse.coo_matrix((_i64_1d, (_i64_1d, _i64_1d)), shape=_shape_2d), sparse.coo_matrix[np.int64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.csr_matrix(_f64_2d), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.csc_matrix(_f64_2d), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(sparse.bsr_matrix(_shape_2d), sparse.bsr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.coo_matrix(_shape_2d), sparse.coo_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.csc_matrix(_shape_2d), sparse.csc_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.csr_matrix(_shape_2d), sparse.csr_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.dia_matrix(_shape_2d), sparse.dia_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.dok_matrix(_shape_2d), sparse.dok_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.lil_matrix(_shape_2d), sparse.lil_matrix[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(sparse.coo_array((_i64_1d, (_i64_1d, _i64_1d)), shape=_shape_2d), sparse.coo_array[np.int64, tuple[int, int]])
assert_type(sparse.bsr_array(_f64_2d), sparse.bsr_array[np.float64])
assert_type(sparse.coo_array(_f64_2d), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(sparse.csc_array(_f64_2d), sparse.csc_array[np.float64])
assert_type(sparse.csr_array(_f64_2d), sparse.csr_array[np.float64])
assert_type(sparse.dia_array(_f64_2d), sparse.dia_array[np.float64])
assert_type(sparse.lil_array(_f64_2d), sparse.lil_array[np.float64])

###
# format conversion

assert_type(_any_mat.tobsr(), sparse.bsr_matrix[_ScalarType])
assert_type(_any_mat.tocoo(), sparse.coo_matrix[_ScalarType])
assert_type(_any_mat.tocsc(), sparse.csc_matrix[_ScalarType])
assert_type(_coo_mat.tocsr(), sparse.csr_matrix[_ScalarType])
assert_type(_coo_mat.todia(), sparse.dia_matrix[_ScalarType])
assert_type(_coo_mat.todok(), sparse.dok_matrix[_ScalarType])
assert_type(_coo_mat.toarray(), np.ndarray[tuple[int, int], np.dtype[_ScalarType]])

assert_type(_any_arr.tobsr(), sparse.bsr_array[_ScalarType])
assert_type(_csr_arr.tobsr((_i64, 1)), sparse.bsr_array[_ScalarType])
assert_type(_any_arr.tocoo(), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(_any_arr.tocsc(), sparse.csc_array[_ScalarType])
assert_type(_any_arr.tocsr(), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_any_arr.todia(), sparse.dia_array[_ScalarType])
assert_type(_any_arr.todok(), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(_any_arr.tolil(), sparse.lil_array[_ScalarType])
assert_type(_any_arr.toarray(), np.ndarray[tuple[int, int], np.dtype[_ScalarType]])
assert_type(_csr_arr.toarray(None, _dense_2d), onp.Array2D[_ScalarType])
assert_type(_csr_arr.toarray(out=_dense_2d), onp.Array2D[_ScalarType])

assert_type(_csr_arr.todense(), onp.Array2D[_ScalarType])
assert_type(_csr_arr.todense(None, _dense_2d), onp.Array2D[_ScalarType])
assert_type(_csr_arr.todense(out=_dense_2d), onp.Array2D[_ScalarType])
assert_type(_csr_mat.todense(), onp.Matrix[_ScalarType])
assert_type(_csr_mat.todense(None, _dense_2d), onp.Matrix[_ScalarType])
assert_type(_csr_mat.todense(out=_dense_2d), onp.Matrix[_ScalarType])

###
# arithmetic operations

# CSR matrix
assert_type(-_csr_mat, sparse.csr_matrix[_ScalarType])
assert_type(round(_csr_mat), sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat + 0, sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat - 0, sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat * 3, sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat**3, sparse.csr_matrix[_ScalarType])
# pyrefly: ignore [unsupported-operation]
_csr_mat + 1  # type: ignore[operator]  # pyright: ignore[reportOperatorIssue]
# pyrefly: ignore [unsupported-operation]
_csr_mat - 1  # type: ignore[operator]  # pyright: ignore[reportOperatorIssue]
assert_type(_csr_mat + _csr_mat, sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat - _csr_mat, sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat * _csr_mat, sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat @ _csr_mat, sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat / _csr_mat, np.matrix[tuple[int, int], np.dtype[np.float64]])
assert_type(_csr_mat.multiply(3), sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat.multiply(_csr_mat), sparse.csr_matrix[_ScalarType])
assert_type(_coo_mat.multiply(_coo_mat), sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat.multiply(_dense_2d), sparse.coo_matrix[_ScalarType])
assert_type(_csr_mat_bool.multiply(3), sparse.csr_matrix[Any])
assert_type(_csr_mat_bool.multiply(_csr_mat_i64), sparse.csr_matrix[np.int64])
assert_type(_csr_mat_bool.multiply(_i64_2d), sparse.coo_matrix[np.int64])
assert_type(_csr_mat_i64.multiply(0.5), sparse.csr_matrix[np.float64])
assert_type(_csr_mat.multiply(_c128_1d), sparse.coo_matrix[np.complex128])
assert_type(_csr_mat_i64.multiply(_dense_2d), sparse.coo_matrix[np.float64])
assert_type(_csr_mat_i64.multiply(np.float32(2)), sparse.csr_matrix[Any])
assert_type(_csr_mat.multiply(1.5j), sparse.csr_matrix[Any])
assert_type(_lil_mat.multiply(3), sparse.lil_matrix[_ScalarType])
assert_type(_dia_mat.multiply(_dia_mat), sparse.dia_matrix[_ScalarType])
assert_type(_csr_mat.multiply(np.complex64(1j)), sparse.csr_matrix[Any])
assert_type(_csr_mat_bool.multiply(np.int8(1)), sparse.csr_matrix[Any])
assert_type(_csr_mat_bool.multiply(_i64_1d), sparse.coo_matrix[np.int64])
assert_type(_csr_mat_i16.multiply(np.float32(2)), sparse.csr_matrix[Any])
assert_type(_csr_mat_i64.multiply(_csc_mat), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_i64.multiply(1j), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_f64.multiply(np.complex64(1j)), sparse.csr_matrix[Any])
assert_type(_csr_mat_f80.multiply(1j), sparse.csr_matrix[Any])
assert_type(_csr_mat_i64 * 0.5, sparse.csr_matrix[np.float64])
assert_type(_csr_mat_i64 * np.float32(2), sparse.csr_matrix[Any])
assert_type(1j * _csr_mat_f64, sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_bool.dot(2), sparse.csr_matrix[Any])
assert_type(_csr_mat_i64.multiply(_i64_1d), sparse.coo_matrix[np.int64])
assert_type(_csr_mat_f64.multiply(_f64_1d), sparse.coo_matrix[np.float64])
assert_type(_csr_mat_c128.multiply(_c128_1d), sparse.coo_matrix[np.complex128])
assert_type(_csr_mat_i16.multiply(_f32_1d), sparse.coo_matrix[np.float32])
assert_type(_csr_mat_i64.multiply(_c128_1d), sparse.coo_matrix[np.complex128])
assert_type(_csr_mat_f64.multiply(_b_1d), sparse.coo_matrix[np.float64])
assert_type(_csr_mat_i64.multiply(_i8_1d), sparse.coo_matrix[np.int64])
assert_type(_csr_mat_c128.multiply(_c64_1d), sparse.coo_matrix[np.complex128])
assert_type(_csr_mat_i64.multiply(_i32_1d), sparse.coo_matrix[np.int64])
assert_type(_csr_mat_f32.multiply(_f64_1d), sparse.coo_matrix[np.float64])
assert_type(_csr_mat_f32.multiply(_f32_1d), sparse.coo_matrix[np.float32])
assert_type(_csr_mat_f64.multiply(_i64_1d), sparse.coo_matrix[np.float64])
assert_type(_csr_mat_c64.multiply(_c64_1d), sparse.coo_matrix[np.complex64])
assert_type(_csr_mat_c128.multiply(_f64_1d), sparse.coo_matrix[np.complex128])
assert_type(_csr_mat_f32.multiply(_i64_1d), sparse.coo_matrix[Any])
assert_type(_csr_mat_c64.multiply(_f64_1d), sparse.coo_matrix[Any])
assert_type(_csr_mat_u8.multiply(_i8_1d), sparse.coo_matrix[Any])
assert_type(_csr_mat_f64.multiply(_f80_1d), sparse.coo_matrix[npc.floating80])
assert_subtype[sparse.coo_matrix[np.float64]](_csr_mat_f32.multiply(_any_1d))
assert_subtype[sparse.coo_matrix[np.float64]](_csr_mat_any.multiply(_i64_1d))

# CSR array
# assert_type(sparse.csr_array(_dense_2d), sparse.csr_array[_ScalarType])
assert_type(sparse.csr_array(_dense_2d), sparse.csr_array[_ScalarType])

assert_type(-_csr_arr, sparse.csr_array[_ScalarType])
assert_type(round(_csr_arr), sparse.csr_array[_ScalarType])
assert_type(_csr_arr + 0, sparse.csr_array[_ScalarType])
assert_type(_csr_arr - 0, sparse.csr_array[_ScalarType])
assert_type(_csr_arr * 3, sparse.csr_array[_ScalarType])
assert_type(_csr_arr**3, sparse.csr_array[_ScalarType])
assert_type(_csr_arr**0.5, Any)
assert_type(_csr_arr.power(0.5), Any)
# pyrefly: ignore [unsupported-operation]
_csr_arr + 1  # type: ignore[operator]  # pyright: ignore[reportOperatorIssue]
# pyrefly: ignore [unsupported-operation]
_csr_arr - 1  # type: ignore[operator]  # pyright: ignore[reportOperatorIssue]
assert_type(_csr_arr + _csr_arr, sparse.csr_array[_ScalarType])
assert_type(_csr_arr - _csr_arr, sparse.csr_array[_ScalarType])
assert_type(_csr_arr * _csr_arr, sparse.csr_array[_ScalarType])
assert_type(_csr_arr @ _csr_arr, sparse.csr_array[_ScalarType])
assert_type(_csr_arr / _csr_arr, np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(_csr_arr.multiply(3), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr.multiply(_csr_arr), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr.multiply(_dense_2d), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr_f64 * 1j, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_bool * 2, sparse.csr_array[Any, tuple[int, int]])
assert_type(0.5 * _csr_arr_i64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(2 * _csr_arr_bool, sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_arr_f32 * np.float64(2), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64 * np.complex128(2), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i64 * np.float32(2), sparse.csr_array[Any, tuple[int, int]])
assert_type(_dia_arr_f64 * _coo_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i64.dot(0.5), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i64.dot(np.float32(2)), sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_arr_f64.dot(1j), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_bool.multiply(2), sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_arr_i64.multiply(np.int8(2)), sparse.csr_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_c64.multiply(np.float64(2)), sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_arr_i64 * _i64_1d, sparse.coo_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f64 * _f64_1d, sparse.coo_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c128 * _c128_1d, sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i64 * _f64_1d, sparse.coo_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i64 * _i32_1d, sparse.coo_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f32 * _f32_1d, sparse.coo_array[np.float32, tuple[int, int]])
assert_type(_csr_arr_f64 * _i64_1d, sparse.coo_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64 * _c64_1d, sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(_csr_arr_c128 * _f64_1d, sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_f32 * _i64_1d, sparse.coo_array[Any, tuple[int, int]])
assert_subtype[sparse.coo_array[np.float64, tuple[int, int]]](_csr_arr_any * _i64_1d)
assert_type(_csr_arr_c64 * _f64_1d, sparse.coo_array[Any, tuple[int, int]])
assert_type(_csr_arr_i64 * _f80_1d, sparse.coo_array[npc.floating80, tuple[int, int]])
assert_type(_csr_arr_f80 * _i64_1d, sparse.coo_array[npc.floating80, tuple[int, int]])
assert_type(_csr_arr_c160 * _i64_1d, sparse.coo_array[npc.complexfloating160, tuple[int, int]])
assert_type(_csr_arr_i64.multiply(_i64_1d), sparse.coo_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f64.multiply(_f64_1d), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c128.multiply(_c128_1d), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i64.multiply(_f64_1d), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i64.multiply(_i32_1d), sparse.coo_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f32.multiply(_f32_1d), sparse.coo_array[np.float32, tuple[int, int]])
assert_type(_csr_arr_f64.multiply(_i64_1d), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64.multiply(_c64_1d), sparse.coo_array[np.complex64, tuple[int, int]])
assert_type(_csr_arr_c128.multiply(_f64_1d), sparse.coo_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_f32.multiply(_i64_1d), sparse.coo_array[Any, tuple[int, int]])
assert_type(_csr_arr_c64.multiply(_f64_1d), sparse.coo_array[Any, tuple[int, int]])
assert_type(_csr_arr_i64.multiply(_f80_1d), sparse.coo_array[npc.floating80, tuple[int, int]])
assert_subtype[sparse.coo_array[np.float64, tuple[int, int]]](_csr_arr_any.multiply(_i64_1d))
assert_type(_csr_arr_i8 * _csr_arr_i64, sparse.csr_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f32 * _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64 * _csr_arr_c128, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i64 * _csr_arr_i8, sparse.csr_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f64 * _csr_arr_f32, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c128 * _csr_arr_f64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_c128 * _csr_arr_c64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_f32 * _csr_arr_i64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i64 * _csr_arr_f32, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64 * _csr_arr_f64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_f64 * _csr_arr_c64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i8 * _csr_arr_f32, sparse.csr_array[np.float32, tuple[int, int]])
assert_type(_dia_arr_f64 * _dia_arr_f64, sparse.dia_array[np.float64])
assert_type(_dia_arr_f64 * _dia_arr_f32, sparse.dia_array[Any])
assert_type(_dia_mat_f64 * _dia_mat_f32, sparse.dia_matrix[Any])
assert_type(_dia_arr_f32 * _f64_2d, sparse.dia_array[np.float64])
assert_type(_dia_arr_f32 * _f32_1d, sparse.dia_array[np.float32])
assert_type(_dia_arr_f64 * _f32_1d, sparse.dia_array[np.float64])
assert_type(_dia_mat_f64 * _f64_2d, onp.ArrayND[np.float64])
assert_type(_dia_arr_f64 * _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_dia_arr_f32 * _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csc_arr_f64 * _csr_arr_f32, sparse.csc_array[np.float64])
assert_type(_bsr_arr_f64 * _csr_arr_f32, sparse.bsr_array[np.float64])
assert_type(_bsr_mat_f64 * _csr_mat_f32, sparse.bsr_matrix[np.float64])
assert_type(_csc_mat_f64 * _csr_mat_f32, sparse.csc_matrix[np.float64])
assert_type(_csr_arr_1d_f64 * _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_1d_f64 * _csr_arr_f32, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_1d_f64 * _csr_arr_1d_f64, sparse.csr_array[np.float64, tuple[int]])
assert_type(_csr_arr_1d_i16 * _csr_arr_1d_i8, sparse.csr_array[np.int16, tuple[int]])
assert_type(_csr_arr_1d_i8 * _csr_arr_1d_i16, sparse.csr_array[np.int16, tuple[int]])
assert_type(_csr_arr_1d_i32 * _csr_arr_1d_i16, sparse.csr_array[np.int32, tuple[int]])
assert_type(_csr_arr_1d_i16 * _csr_arr_1d_i32, sparse.csr_array[np.int32, tuple[int]])
assert_type(_csr_arr_1d_i64 * _csr_arr_1d_i32, sparse.csr_array[np.int64, tuple[int]])
assert_type(_csr_arr_1d_i32 * _csr_arr_1d_i64, sparse.csr_array[np.int64, tuple[int]])
assert_type(_csr_arr_1d_f32 * _csr_arr_1d_i16, sparse.csr_array[np.float32, tuple[int]])
assert_type(_csr_arr_1d_i16 * _csr_arr_1d_f32, sparse.csr_array[np.float32, tuple[int]])
assert_type(_csr_arr_1d_f64 * _csr_arr_1d_f32, sparse.csr_array[np.float64, tuple[int]])
assert_type(_csr_arr_1d_f32 * _csr_arr_1d_f64, sparse.csr_array[np.float64, tuple[int]])
assert_type(_csr_arr_1d_c64 * _csr_arr_1d_f32, sparse.csr_array[np.complex64, tuple[int]])
assert_type(_csr_arr_1d_f32 * _csr_arr_1d_c64, sparse.csr_array[np.complex64, tuple[int]])
assert_type(_csr_arr_1d_c128 * _csr_arr_1d_c64, sparse.csr_array[np.complex128, tuple[int]])
assert_type(_csr_arr_1d_c64 * _csr_arr_1d_c128, sparse.csr_array[np.complex128, tuple[int]])
assert_type(_csr_arr_1d_i64 * _csr_arr_1d_f32, sparse.csr_array[np.float64, tuple[int]])
assert_type(_csr_arr_1d_f32 * _csr_arr_1d_i64, sparse.csr_array[np.float64, tuple[int]])
assert_type(_csr_arr_1d_f64 * _csr_arr_1d_c64, sparse.csr_array[np.complex128, tuple[int]])
assert_type(_csr_arr_1d_c64 * _csr_arr_1d_f64, sparse.csr_array[np.complex128, tuple[int]])
assert_type(_coo_arr_1d_f32 * _coo_arr_1d_f64, sparse.csr_array[np.float64, tuple[int]])
assert_type(_coo_arr_1d_f64 * _coo_arr_1d_f64, sparse.csr_array[np.float64, tuple[int]])
assert_type(_dok_arr_1d_f64 * _coo_arr_1d_f32, sparse.csr_array[np.float64, tuple[int]])
assert_type(_coo_arr_1d_f32 * _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f32 * _coo_arr_1d_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i8 * _coo_arr_1d_f32, sparse.csr_array[np.float32, tuple[int, int]])
assert_type(_csr_arr_1d_i8 * _csr_arr_u8, sparse.csr_array[Any, tuple[int, int]])
assert_type(_coo_arr_3d_u8 * _coo_arr_3d_u8, sparse.coo_array[Any, tuple[int, int, int]])
assert_type(_coo_arr_3d_f32 * _coo_arr_3d_f64, sparse.coo_array[np.float64, tuple[int, int, int]])
assert_type(_csr_arr_1d2d_f32 * _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_coo_arr_3d_f64 * _coo_arr_3d_f64, sparse.coo_array[np.float64, tuple[int, int, int]])
assert_type(_csr_arr_nd_f64 * _csr_arr_nd_f64, sparse.csr_array[np.float64, tuple[Any, ...]])
assert_type(_csr_arr_nd_f32 * _csr_arr_nd_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_sub * _csr_sub, _CSRSub)
assert_type(_csr_mat_i8.multiply(_csr_mat_i64), sparse.csr_matrix[np.int64])
assert_type(_csr_mat_f32.multiply(_csr_mat_f64), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_c64.multiply(_csr_mat_c128), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_i64.multiply(_csr_mat_i8), sparse.csr_matrix[np.int64])
assert_type(_csr_mat_f64.multiply(_csr_mat_f32), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_c128.multiply(_csr_mat_f64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_c128.multiply(_csr_mat_c64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_f32.multiply(_csr_mat_i64), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_i64.multiply(_csr_mat_f32), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_c64.multiply(_csr_mat_f64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_f64.multiply(_csr_mat_c64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_i8.multiply(_csr_mat_f32), sparse.csr_matrix[np.float32])
assert_type(_dia_arr_f64.multiply(_dia_arr_f64), sparse.dia_array[np.float64])
assert_type(_dia_arr_f64.multiply(_dia_arr_f32), sparse.dia_array[Any])
assert_type(_dia_mat_f64.multiply(_dia_mat_f32), sparse.dia_matrix[Any])
assert_type(_dia_arr_f64.multiply(_f64_2d), sparse.dia_array[np.float64])
assert_type(_dia_arr_f32.multiply(_f64_2d), sparse.dia_array[Any])
assert_type(_dia_mat_f64.multiply(_f64_2d), sparse.dia_matrix[np.float64])
assert_type(_dia_arr_f64.multiply(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_dia_arr_f32.multiply(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csc_arr_f64.multiply(_csr_arr_f32), sparse.csc_array[np.float64])
assert_type(_bsr_arr_f64.multiply(_csr_arr_f32), sparse.bsr_array[np.float64])
assert_type(_bsr_mat_f64.multiply(_csr_mat_f32), sparse.bsr_matrix[np.float64])
assert_type(_csc_mat_f64.multiply(_csr_mat_f32), sparse.csc_matrix[np.float64])
assert_type(_csr_arr_1d_f64.multiply(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_1d_f64.multiply(_csr_arr_f32), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_1d_f64.multiply(_csr_arr_1d_f64), sparse.csr_array[np.float64, tuple[int]])
assert_type(_csr_arr_1d_f32.multiply(_csr_arr_1d_f64), sparse.csr_array[np.float64, tuple[int]])
assert_type(_coo_arr_1d_f32.multiply(_coo_arr_1d_f64), sparse.csr_array[np.float64, tuple[int]])
assert_type(_coo_arr_1d_f64.multiply(_coo_arr_1d_f64), sparse.csr_array[np.float64, tuple[int]])
assert_type(_dok_arr_1d_f64.multiply(_coo_arr_1d_f32), sparse.csr_array[np.float64, tuple[int]])
assert_type(_coo_arr_1d_f32.multiply(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f32.multiply(_coo_arr_1d_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i8.multiply(_coo_arr_1d_f32), sparse.csr_array[np.float32, tuple[int, int]])
assert_type(_csr_arr_1d_i8.multiply(_csr_arr_u8), sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_arr_1d2d_f32.multiply(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_coo_arr_3d_f64.multiply(_coo_arr_3d_f64), sparse.coo_array[np.float64, tuple[int, int, int]])
assert_type(_csr_arr_nd_f64.multiply(_csr_arr_nd_f64), sparse.csr_array[np.float64, tuple[Any, ...]])
assert_type(_csr_arr_nd_f32.multiply(_csr_arr_nd_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_sub.multiply(_csr_sub), _CSRSub)

# TODO(jorenham): test other arithmetic operations for all formats

# __truediv__

assert_type(_csr_arr_f64 / _py_f_1d, sparse.coo_array[Any])
assert_type(_csr_mat_f64 / _py_f_2d, sparse.coo_matrix[Any])
assert_type(_dia_arr_f64 / _f64_2d, sparse.dia_array[Any])
assert_type(_dia_mat_f64 / _f64_2d, sparse.dia_matrix[Any])
assert_type(_csr_arr_f80 / _csr_arr_f80, onp.Array2D[Any])
assert_type(_csr_arr_f64 / _csr_arr_f80, onp.Array2D[np.float64])
assert_type(_csr_mat_f80 / _csr_mat_f80, onp.Matrix[Any])

# __add__ (same as __radd__)

assert_type(_coo_arr + _coo_arr, sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_lil_arr + _lil_arr, sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_coo_mat + _lil_mat, sparse.csr_matrix[_ScalarType])
assert_type(_lil_mat + _lil_mat, sparse.csr_matrix[_ScalarType])
assert_type(_csr_arr_f64 + _csr_arr_f32, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f64 + _csr_arr_i64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f32 + _csr_arr_i64, sparse.csr_array[Any, tuple[int, int]])
assert_type(_dia_arr_f64 + _dia_arr_f64, sparse.dia_array[np.float64])
assert_type(_dia_arr_f32 + _dia_arr_f64, sparse.dia_array[Any])
assert_type(_dia_arr_f32 + _csc_arr_f64, sparse.csc_array[Any])
assert_type(_dia_arr_f64 + _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_dia_arr_f64 + _sparr_f64, Any)
assert_type(_dok_arr + _csr_arr, sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(_dok_arr + _csr_arr_f64, sparse.dok_array[Any, tuple[int, int]])
assert_type(_dok_inplace + 0, sparse.dok_array[np.float64, tuple[int, int]])
assert_type(_dok_inplace + 1, sparse.dok_array[Any, tuple[int, int]])
assert_type(_coo_arr_1d2d_f32 + _coo_arr_1d2d_f32, sparse.csr_array[np.float32, tuple[int] | tuple[int, int]])
assert_type(_csr_arr_i64 + _csr_arr_i8, sparse.csr_array[np.int64, tuple[int, int]])
assert_type(_coo_arr_1d_u8 + _csr_arr_1d_i8, sparse.csr_array[Any, tuple[int]])
assert_type(_coo_arr_3d_f64 + _coo_arr_3d_f32, sparse.coo_array[Any, tuple[int, int, int]])
assert_type(_csr_mat_i64 + _i64_2d, onp.Matrix[np.int64])
assert_type(_csr_mat_f64 + _dense_2d, onp.Matrix[np.float64])
assert_type(_csr_mat_f64 + _i64_2d, onp.Matrix[np.float64])
assert_type(_csr_arr_i64 + _i64_2d, onp.Array2D[np.int64])
assert_type(_csr_arr_f64 + _dense_2d, onp.Array2D[np.float64])
assert_type(_csr_arr_f64 + _i64_2d, onp.Array2D[np.float64])
assert_type(_csr_arr_i64 + _dense_2d, onp.Array2D[Any])

# __sub__ (same as __rsub__)

assert_type(_coo_arr - _coo_arr, sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_dok_arr - _dok_arr, sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_lil_arr - _lil_arr, sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_coo_mat - _coo_mat, sparse.csr_matrix[_ScalarType])
assert_type(_dok_mat - _dok_mat, sparse.csr_matrix[_ScalarType])
assert_type(_lil_mat - _lil_mat, sparse.csr_matrix[_ScalarType])
assert_type(_csr_arr_f64 - _csr_arr_f32, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f64 - _csr_arr_i64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f32 - _csr_arr_i64, sparse.csr_array[Any, tuple[int, int]])
assert_type(_dia_arr_f64 - _dia_arr_f64, sparse.dia_array[np.float64])
assert_type(_dia_arr_f32 - _dia_arr_f64, sparse.dia_array[Any])
assert_type(_dia_arr_f32 - _csr_arr_f64, sparse.csr_array[Any, tuple[int, int]])
assert_type(_dia_arr_f64 - _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_dia_arr_f64 - _sparr_f64, Any)
assert_type(_sparr_f64 - _csr_arr_f64, sparse.sparray[np.float64, tuple[int, int]])
assert_type(_coo_arr_1d2d_f32 - _coo_arr_1d2d_f32, sparse.csr_array[np.float32, tuple[int] | tuple[int, int]])
assert_type(_csr_arr_i64 - _csr_arr_i8, sparse.csr_array[np.int64, tuple[int, int]])
assert_type(_coo_arr_1d_u8 - _csr_arr_1d_i8, sparse.csr_array[Any, tuple[int]])
assert_type(_coo_arr_3d_f64 - _coo_arr_3d_f32, sparse.coo_array[Any, tuple[int, int, int]])
assert_type(_csr_mat_i64 - _i64_2d, onp.Matrix[np.int64])
assert_type(_csr_mat_f64 - _dense_2d, onp.Matrix[np.float64])
assert_type(_csr_mat_f64 - _i64_2d, onp.Matrix[np.float64])
assert_type(_csr_arr_i64 - _i64_2d, onp.Array2D[np.int64])
assert_type(_csr_arr_f64 - _dense_2d, onp.Array2D[np.float64])
assert_type(_csr_arr_f64 - _i64_2d, onp.Array2D[np.float64])
assert_type(_csr_arr_i64 - _dense_2d, onp.Array2D[Any])

# __iadd__, __isub__, __imul__, __itruediv__

_csr_inplace += _csr_arr_f64
_csr_inplace -= _csr_arr_f64
_csr_inplace *= _csr_arr_f64
assert_type(_csr_inplace, sparse.csr_array[np.float64, tuple[int, int]])
_csr_inplace *= 2
_csr_inplace_f32 *= np.float64(2)
_coo_inplace *= _py_f_2d
_dok_inplace *= 2
_dok_inplace /= 2

# __matmul__ (same as dot, and spmatrix __mul__, __rmul__)

assert_type(_csr_arr_bool @ _b_1d, np.ndarray[tuple[Any, ...], np.dtype[np.bool]])
assert_type(_csr_arr_i64 @ _i8_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_arr @ _f32_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float32]])
assert_type(_csr_arr_c64 @ _c64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex64]])
assert_type(_csr_mat_bool @ _i8_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int_ | Any]])
assert_type(_csr_mat_i64 @ _f32_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64 | Any]])
assert_type(_csr_mat_f64 @ _c64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex128 | Any]])
assert_type(_csr_arr_i64 @ _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_arr_f64 @ _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_arr_c128 @ _c128_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])
assert_type(_csr_arr_i64 @ _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_arr_f32 @ _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_arr_bool @ _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int_ | Any]])
assert_type(_csr_arr_i64 @ _f32_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64 | Any]])
assert_type(_csr_arr_f64 @ _c128_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex128 | Any]])
assert_type(_csr_arr_i64 @ _i32_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_arr_f64 @ _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_arr_c128 @ _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])
assert_type(_csr_arr_f32 @ _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_arr_c64 @ _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_mat_i64 @ _f64_1d, np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(_csc_arr_f64 @ _f64_2d, np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(_csr_arr_i64 @ _f80_1d, np.ndarray[tuple[Any, ...], np.dtype[npc.floating80]])
assert_type(_csr_arr_f80 @ _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[npc.floating80]])
assert_type(_csr_arr_c160 @ _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[npc.complexfloating160]])
assert_type(_csr_arr_u8 @ _i8_1d, np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_arr_i8 @ _csr_arr_i64, sparse.csr_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f32 @ _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64 @ _csr_arr_c128, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i64 @ _csr_arr_i8, sparse.csr_array[np.int64, tuple[int, int]])
assert_type(_csr_arr_f64 @ _csr_arr_f32, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c128 @ _csr_arr_f64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_c128 @ _csr_arr_c64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_f32 @ _csr_arr_i64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i64 @ _csr_arr_f32, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64 @ _csr_arr_f64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_f64 @ _csr_arr_c64, sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i8 @ _csr_arr_f32, sparse.csr_array[np.float32, tuple[int, int]])
assert_type(_coo_arr @ _coo_arr, sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_dia_mat @ _dia_mat, sparse.dia_matrix[_ScalarType])
assert_type(_dia_arr_f64 @ _dia_arr_f64, sparse.dia_array[np.float64])
assert_type(_dia_arr_f64 @ _dia_arr_f32, sparse.dia_array[Any])
assert_type(_dia_mat_f64 @ _dia_mat_f32, sparse.dia_matrix[Any])
assert_type(_dia_arr_f64 @ _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_dia_arr_f32 @ _csr_arr_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csc_arr_f64 @ _csr_arr_f32, sparse.csc_array[np.float64])
assert_type(_bsr_arr_f64 @ _csr_arr_f32, sparse.bsr_array[np.float64])
assert_type(_bsr_mat_f64 @ _csr_mat_f32, sparse.bsr_matrix[np.float64])
assert_type(_csc_mat_f64 @ _csr_mat_f32, sparse.csc_matrix[np.float64])
assert_type(_csr_arr_nd_f64 @ _csr_arr_nd_f64, sparse.csr_array[np.float64, tuple[Any, ...]])
assert_type(_csr_arr_nd_f32 @ _csr_arr_nd_f64, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_sub @ _csr_sub, _CSRSub)
assert_type(_coo_arr_3d_f64 @ _coo_arr_3d_f64, sparse.coo_array[np.float64])
assert_type(_coo_arr_3d_f32 @ _coo_arr_3d_f64, sparse.coo_array[Any])
assert_type(_coo_arr_nd_f64 @ _coo_arr_nd_f64, sparse.csr_array[np.float64] | Any)
assert_type(_coo_arr_nd_f32 @ _coo_arr_nd_f64, sparse.csr_array[Any] | Any)
assert_type(_csr_arr_i64.dot(_i8_1d), np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_arr_i64.dot(_f64_1d), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_arr_bool.dot(_i64_1d), np.ndarray[tuple[Any, ...], np.dtype[np.int_ | Any]])
assert_type(_csr_arr_i64.dot(_f32_1d), np.ndarray[tuple[Any, ...], np.dtype[np.float64 | Any]])
assert_type(_csr_arr_f64.dot(_c128_1d), np.ndarray[tuple[Any, ...], np.dtype[np.complex128 | Any]])
assert_type(_csr_arr_i64.dot(_i32_1d), np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_arr_f32.dot(_f32_1d), np.ndarray[tuple[Any, ...], np.dtype[np.float32]])
assert_type(_csr_arr_f64.dot(_i64_1d), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_arr_c64.dot(_c64_1d), np.ndarray[tuple[Any, ...], np.dtype[np.complex64]])
assert_type(_csr_arr_c128.dot(_f64_1d), np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])
assert_type(_csr_arr_f32.dot(_i64_1d), np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_arr_c64.dot(_f64_1d), np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_arr_i64.dot(_f80_1d), np.ndarray[tuple[Any, ...], np.dtype[npc.floating80]])
assert_type(_csr_arr_f80.dot(_i64_1d), np.ndarray[tuple[Any, ...], np.dtype[npc.floating80]])
assert_type(_csr_arr_c160.dot(_i64_1d), np.ndarray[tuple[Any, ...], np.dtype[npc.complexfloating160]])
assert_type(_csr_arr_u8.dot(_i8_1d), np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_mat_i64.dot(_f64_1d), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(_csr_mat_i8.dot(_csr_mat_i64), sparse.csr_matrix[np.int64])
assert_type(_csr_mat_f32.dot(_csr_mat_f64), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_c64.dot(_csr_mat_c128), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_i64.dot(_csr_mat_i8), sparse.csr_matrix[np.int64])
assert_type(_csr_mat_f64.dot(_csr_mat_f32), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_c128.dot(_csr_mat_f64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_c128.dot(_csr_mat_c64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_f32.dot(_csr_mat_i64), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_i64.dot(_csr_mat_f32), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_c64.dot(_csr_mat_f64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_f64.dot(_csr_mat_c64), sparse.csr_matrix[np.complex128])
assert_type(_csr_mat_i8.dot(_csr_mat_f32), sparse.csr_matrix[np.float32])
assert_type(_csr_mat_f80.dot(_csr_mat_f64), sparse.csr_matrix[npc.floating80])
assert_type(_csr_mat_f64.dot(_csr_mat_f80), sparse.csr_matrix[npc.floating80])
assert_type(_csr_mat_c160.dot(_csr_mat_c128), sparse.csr_matrix[npc.complexfloating160])
assert_type(_csr_mat_c128.dot(_csr_mat_c160), sparse.csr_matrix[npc.complexfloating160])
assert_type(_dia_mat.dot(_dia_mat), sparse.dia_matrix[_ScalarType])
assert_type(_dia_arr_f64.dot(_dia_arr_f64), sparse.dia_array[np.float64])
assert_type(_dia_arr_f64.dot(_dia_arr_f32), sparse.dia_array[Any])
assert_type(_dia_mat_f64.dot(_dia_mat_f32), sparse.dia_matrix[Any])
assert_type(_dia_arr_f64.dot(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_dia_arr_f32.dot(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csc_arr_f64.dot(_csr_arr_f32), sparse.csc_array[np.float64])
assert_type(_bsr_arr_f64.dot(_csr_arr_f32), sparse.bsr_array[np.float64])
assert_type(_bsr_mat_f64.dot(_csr_mat_f32), sparse.bsr_matrix[np.float64])
assert_type(_csc_mat_f64.dot(_csr_mat_f32), sparse.csc_matrix[np.float64])
assert_type(_csr_arr_nd_f64.dot(_csr_arr_nd_f64), sparse.csr_array[np.float64, tuple[Any, ...]])
assert_type(_csr_arr_nd_f32.dot(_csr_arr_nd_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_sub.dot(_csr_sub), _CSRSub)
assert_type(_coo_arr_3d_f64.dot(_coo_arr_3d_f64), sparse.coo_array[np.float64])
assert_type(_coo_arr_nd_f64.dot(_coo_arr_nd_f64), sparse.csr_array[np.float64] | Any)

# spmatrix.__mul__ (same as spmatrix.__rmul__)

assert_type(_spmat_f32 * _f32_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float32]])
assert_type(_csr_mat_i64 * _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_mat_f64 * _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_mat_c128 * _c128_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])
assert_type(_csr_mat_i64 * _i8_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_mat_i64 * _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_mat_i64 * _i32_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_csr_mat_f64 * _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_csr_mat_c64 * _c64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex64]])
assert_type(_csr_mat_c128 * _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])
assert_type(_csr_mat_i64 * _f32_1d, np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_mat_f32 * _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_mat_c64 * _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_csr_mat_i64 * _f80_1d, np.ndarray[tuple[Any, ...], np.dtype[npc.floating80]])
assert_type(_csr_mat_f80 * _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[npc.floating80]])
assert_type(_csr_mat_c160 * _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[npc.complexfloating160]])
assert_type(_csr_mat_u8 * _i8_1d, np.ndarray[tuple[Any, ...], np.dtype[Any]])
assert_type(_spmat_i64 * _i64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.int64]])
assert_type(_spmat_f64 * _f64_1d, np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_spmat_c128 * _c128_1d, np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])

# __eq__ (same as __ne__)

assert_type(_csc_arr == 1, sparse.csc_array[np.bool])
assert_type(_coo_arr_f64 == 1, _spbase[np.bool, tuple[Any, ...]])
assert_type(_csr_arr == _csr_arr, sparse.csr_array[np.bool, tuple[int, int]])
assert_type(_coo_vec == 1, sparse.csr_array[np.bool, tuple[int]])
assert_type(_csc_mat == _csr_mat, sparse.csc_matrix[np.bool])
assert_type(_csr_mat == 1, sparse.csr_matrix[np.bool])
assert_type(_csr_arr == _dense_2d, np.ndarray[tuple[Any, ...], np.dtype[np.bool]])
assert_type(_csr_mat == _dense_2d, np.matrix[tuple[int, int], np.dtype[np.bool]])

# __lt__ (same as __gt__, __le__, __ge__)

assert_type(_csc_arr < 1, sparse.csc_array[np.bool])
assert_type(_coo_arr_f64 < 1, _spbase[np.bool, tuple[Any, ...]])
assert_type(_csr_arr < _csr_arr, sparse.csr_array[np.bool, tuple[int, int]])
assert_type(_coo_vec < 1, sparse.csr_array[np.bool, tuple[int]])
assert_type(_csc_mat < _csr_mat, sparse.csc_matrix[np.bool])
assert_type(_csr_mat < 1, sparse.csr_matrix[np.bool])
assert_type(_csr_arr < _dense_2d, np.ndarray[tuple[Any, ...], np.dtype[np.bool]])
assert_type(_csr_mat < _dense_2d, np.matrix[tuple[int, int], np.dtype[np.bool]])

###

_csr_arr_u8: sparse.csr_array[np.uint8, tuple[int, int]]
_csr_arr_c64: sparse.csr_array[np.complex64, tuple[int, int]]
_csr_mat_any: sparse.csr_matrix[Any]
_csr_arr_any: sparse.csr_array[Any, tuple[int, int]]

assert_type(_csr_mat_bool.trace(), np.int_)
assert_type(_csr_mat_i16.trace(), np.int_)
assert_type(_csr_mat_i64.trace(), np.int_)
assert_type(_csr_arr_u8.trace(), np.uint64)
assert_type(_csr_mat_f64.trace(), np.float64)
assert_type(_csr_arr_c64.trace(), np.complex64)
assert_type(_csr_arr_any.trace(), Any)
assert_type(_csr_mat_f64.trace(_i64), np.float64)

assert_type(_csr_mat_f64.sum(), np.float64)
assert_type(_csr_mat_i8.sum(0), onp.Matrix[np.int_])
assert_type(_csr_mat_f64.sum(0), onp.Matrix[np.float64])
assert_type(_csr_arr_1d_i8.sum(0), np.int_)
assert_type(_csr_arr_1d_f64.sum(0), np.float64)
assert_type(_coo_arr_3d_f64.sum(0), onp.ArrayND[np.float64])
assert_type(_csr_arr_f64.sum((0, 1)), onp.ArrayND[np.float64] | Any)
assert_type(_csr_arr_f64.sum(0, out=_f64_1d), onp.Array1D[np.float64])
assert_type(_csr_arr_f32.sum(dtype=np.float64), np.float64)
assert_type(_csr_mat_f32.sum(0, dtype=_dtype_str), onp.Matrix[Any])
assert_type(_csr_arr_f32.sum(dtype=_dtype_str), Any)

assert_type(_csr_mat_f64.mean(), np.float64)
assert_type(_csr_mat_i8.mean(0), onp.Matrix[np.float64])
assert_type(_csr_mat_f32.mean(0), onp.Matrix[np.float32])
assert_type(_csr_arr_1d_i8.mean(0), np.float64)
assert_type(_csr_arr_1d_f64.mean(0), np.float64)
assert_type(_coo_arr_3d_f64.mean(0), onp.ArrayND[np.float64])
assert_type(_csr_arr_f64.mean((0, 1)), onp.ArrayND[np.float64] | Any)
assert_type(_csr_arr_f64.mean(0, out=_f64_1d), onp.Array1D[np.float64])
assert_type(_csr_arr_f32.mean(dtype=np.float64), np.float64)
assert_type(_csr_mat_f32.mean(0, dtype=_dtype_str), onp.Matrix[Any])
assert_type(_csr_arr_f32.mean(dtype=_dtype_str), Any)

###
# real (same as imag and __abs__)

assert_type(_csr_arr_f64.real, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c128.real, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_c64.real, sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_arr_c128.imag, sparse.csr_array[np.float64, tuple[int, int]])
assert_type(abs(_csr_arr_c128), sparse.csr_array[np.float64, tuple[int, int]])

###
# __iter__

assert_type(next(iter(_coo_arr_f64)), Any)
assert_type(next(iter(_csr_arr)), sparse.csr_array[_ScalarType, tuple[int]])
assert_type(next(iter(_csr_arr_1d_f64)), np.float64)
assert_type(next(iter(_coo_arr_1d_f64)), np.float64)
assert_type(next(iter(_csr_mat)), sparse.csr_matrix[_ScalarType])
assert_type(next(iter(_csc_arr)), sparse.csr_array[_ScalarType, tuple[int]])
assert_type(next(iter(_dok_arr)), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(next(iter(_lil_arr)), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(next(iter(_csc_mat)), sparse.csr_matrix[_ScalarType])
assert_type(list(_csr_arr), list[sparse.csr_array[_ScalarType, tuple[int]]])
assert_type(list(_coo_arr), list[sparse.coo_array[_ScalarType, tuple[int]]])
assert_type(list(_coo_vec), list[_ScalarType])

###
# __pow__

assert_type(_coo_mat**2, sparse.csr_matrix[_ScalarType])
assert_type(_dok_mat**2, sparse.csr_matrix[_ScalarType])
assert_type(_csr_arr_1d_f64**2, sparse.csr_array[np.float64, tuple[int]])

###
# power

class _CSRSubclass(sparse.csr_array[np.float64]): ...

_csr_arr_sub: _CSRSubclass

assert_type(_csr_arr.power(2), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_mat.power(2), sparse.csr_matrix[_ScalarType])
assert_type(_csr_arr_sub.power(2), _CSRSubclass)
assert_type(_csr_arr.power(2, np.float64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_mat.power(2, np.float64), sparse.csr_matrix[np.float64])
assert_type(_csr_arr.power(2, _dtype_str), sparse.csr_array[Any, tuple[int, int]])
assert_type(_coo_arr.power(2, np.float64), sparse.coo_array[Any, tuple[int, int]])

###
# getcol

assert_type(_coo_mat.getcol(0), sparse.csr_matrix[_ScalarType])
assert_type(_csc_mat.getcol(0), sparse.csc_matrix[_ScalarType])

###
# getH

_dok_mat_c128: sparse.dok_matrix[np.complex128]
_lil_mat_c128: sparse.lil_matrix[np.complex128]

assert_type(_csc_mat.getH(), sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat.getH(), sparse.csc_matrix[_ScalarType])
assert_type(_lil_mat.getH(), sparse.lil_matrix[_ScalarType])
assert_type(_dok_mat_c128.getH(), sparse.csc_matrix[np.complex128])
assert_type(_lil_mat_c128.getH(), sparse.csc_matrix[np.complex128])

class _GetH[ST: npc.number]:
    _csr_mat: sparse.csr_matrix[ST]
    assert_type(_csr_mat.getH(), sparse.csc_matrix[ST])

###
# nonzero

assert_type(_coo_arr_3d_f64.nonzero(), tuple[onp.Array1D[np.int64 | Any], ...])
assert_type(_csr_arr.nonzero(), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(_csr_vec.nonzero(), tuple[onp.Array1D[np.int32]])

###
# diagonal, setdiag

assert_type(_csr_arr.diagonal(_i64), onp.Array1D[_ScalarType])
assert_type(_csr_arr.setdiag(1, _i64), None)

###
# reshape

_shape_1d: tuple[int]
_shape_3d: tuple[int, int, int]
_shape_nd: tuple[int, ...]
_shape_list: list[int]

assert_type(_csr_arr.reshape(_shape_1d), sparse.coo_array[_ScalarType, tuple[int]])
assert_type(_csr_arr.reshape(_shape_2d), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr.reshape(3, 2), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr.reshape(_shape_3d), sparse.coo_array[_ScalarType, tuple[int, int, int, *tuple[Any, ...]]])
assert_type(_csr_arr.reshape(_shape_nd), sparse.coo_array[_ScalarType])
assert_type(_csr_arr.reshape(_shape_list), sparse.coo_array[_ScalarType])
assert_type(_csr_mat.reshape(3, 2), sparse.coo_matrix[_ScalarType])
assert_type(_csr_mat.reshape(_i64_1d), sparse.coo_matrix[_ScalarType])
assert_type(_lil_arr.reshape(3, 2), sparse.lil_array[_ScalarType])
assert_type(_lil_arr.reshape(_shape_list), sparse.lil_array[_ScalarType])
assert_type(_lil_arr.reshape(_i64_1d), sparse.lil_array[_ScalarType])
assert_type(_lil_mat.reshape(3, 2), sparse.lil_matrix[_ScalarType])

###
# astype

_dtype_any: np.dtype[Any]

assert_type(_csr_arr_f64.astype(_dtype_str), sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_arr_i64.astype(float), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f64.astype(complex), sparse.csr_array[np.complex128, tuple[int, int]])
assert_type(_csr_arr_i64.astype(_dtype_any), sparse.csr_array[Any, tuple[int, int]])
assert_type(_csr_sub.astype(np.float64), _CSRSub)
assert_type(_bsr_arr.astype(np.float64), sparse.bsr_array[np.float64])
assert_type(_coo_arr.astype(np.float64), sparse.coo_array[np.float64, tuple[int, int]])
assert_type(_csc_arr.astype(np.float64), sparse.csc_array[np.float64])
assert_type(_csr_arr.astype(np.float64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_dia_arr.astype(np.float64), sparse.dia_array[np.float64])
assert_type(_dok_arr.astype(np.float64), sparse.dok_array[np.float64, tuple[int, int]])
assert_type(_lil_arr.astype(np.float64), sparse.lil_array[np.float64])

###
# asformat

assert_type(_csr_arr_f64.asformat(None), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f64.asformat("array"), onp.Array2D[np.float64])
assert_type(_csr_mat_f64.asformat("dense"), onp.Matrix[np.float64])
assert_type(_csr_arr.asformat("bsr"), sparse.bsr_array[_ScalarType])
assert_type(_csr_arr.asformat("coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr.asformat("csc"), sparse.csc_array[_ScalarType])
assert_type(_csr_arr.asformat("csr"), sparse.csr_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr.asformat("dia"), sparse.dia_array[_ScalarType])
assert_type(_csr_arr.asformat("dok"), sparse.dok_array[_ScalarType, tuple[int, int]])
assert_type(_csr_arr.asformat("lil"), sparse.lil_array[_ScalarType])

###
# asfptype
assert_type(_csr_mat_bool.asfptype(), sparse.csr_matrix[np.float32])
assert_type(_csr_mat_i16.asfptype(), sparse.csr_matrix[np.float32])
assert_type(_csr_mat_i64.asfptype(), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_c64.asfptype(), sparse.csr_matrix[np.complex64])
assert_type(_csr_mat_any.asfptype(), sparse.csr_matrix[Any])

###
# __assoc_promote__

_any: Any

assert_type(_csr_arr_f64.__assoc_promote__(_any), Any)

###
# inferred protocol covariance

_can_as_f64: _CanAsFloat64[np.float64, bool]
assert_subtype[_CanAsFloat64[np.generic, int]](_can_as_f64)

_can_data_as_f64: _CanDataAsFloat64[np.float64, bool]
assert_subtype[_CanDataAsFloat64[np.generic, int]](_can_data_as_f64)

_can_as_c128: _CanAsComplex128[np.float64, bool]
assert_subtype[_CanAsComplex128[np.generic, int]](_can_as_c128)

_can_promote: _CanPromote[np.generic, bool, tuple[bool]]
assert_subtype[_CanPromote[np.float64, int, tuple[int]]](_can_promote)

# sparray, spmatrix
assert_type(_sparr_f64.tocsr(), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_spmat_f64.tocsr(), sparse.csr_matrix[np.float64])
assert_type(_spmat_i64 * 2.5, sparse.spmatrix[Any])
assert_type(_spmat_f64 @ _spmat_f64, sparse.spmatrix[Any])
assert_type(_spmat_f64**2, sparse.spmatrix[np.float64])
assert_type(_sparr_f64 @ _sparr_f64, sparse.sparray[Any])
assert_type(_sparr_f64.astype(_dtype_str), sparse.sparray[Any, tuple[int, int]])
assert_type(_sparr_f64.sum(axis=0), onp.Array1D[np.float64])
assert_type(_sparr_f64.mean(axis=0), onp.Array1D[np.float64])
assert_type(_sparr_1d_f64.maximum(_sparr_1d_f64), sparse.sparray[Any])
assert_type(_sparr_f64.maximum(_sparr_f64), sparse.sparray[Any])
assert_type(_sparr_1d_f64.minimum(_sparr_1d_f64), sparse.sparray[Any])
assert_type(_sparr_f64.minimum(_sparr_f64), sparse.sparray[Any])
assert_type(_spmat_f64.maximum(_spmat_f64), sparse.spmatrix[Any])
assert_type(_spmat_f64.minimum(_spmat_f64), sparse.spmatrix[Any])
assert_type(_csr_arr_f64.maximum(_csr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f64.maximum(0), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_f64.maximum(1.5), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_i64.maximum(1.5), sparse.csr_array[Any, tuple[int, int]])
assert_type(_csc_arr_f64.maximum(_csc_arr_f64), sparse.csc_array[np.float64])
assert_type(_csc_arr_f64.maximum(_csr_arr_c128), sparse.csc_array[np.complex128])
assert_type(_csc_mat_f64.maximum(_csr_mat_c128), sparse.csc_matrix[np.complex128])
assert_type(_bsr_arr_f64.maximum(_bsr_arr_f64), sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_bsr_arr_f64.maximum(0), sparse.csr_array[Any, tuple[Any, ...]] | Any)
assert_type(_coo_arr_1d_f64.maximum(_coo_arr_1d_f64), sparse.csr_array[np.float64, tuple[int]])
assert_type(_dia_mat_f32.maximum(_dia_mat_f64), sparse.csr_matrix[np.float64])
assert_type(_dia_mat_f64.maximum(0), sparse.csr_matrix[Any] | Any)
assert_type(_coo_arr_3d_f64.maximum(_coo_arr_3d_f64), sparse.coo_array[Any, tuple[int, int, int]])
assert_type(_csr_arr_f64.maximum(_f64_2d), onp.Array2D[np.float64])
assert_type(_csr_mat_f64.maximum(_f64_2d), onp.Matrix[np.float64])
assert_type(_csr_arr_any.maximum(_f64_2d), onp.Array2D[Any])
assert_type(_csr_arr_f32.maximum(_f64_2d), onp.Array2D[Any])
assert_type(_csr_arr_f32.maximum(_any_1d), onp.Array2D[Any])
assert_type(_csr_mat_i64.maximum(_f32_nd), onp.Matrix[Any])
assert_type(_csr_arr_f64.maximum(_py_f_2d), onp.Array2D[Any])
assert_type(_coo_arr_1d2d_f32.maximum(0), sparse.csr_array[Any, tuple[Any, ...]] | Any)
assert_type(_csr_arr_f64.maximum(_f64_np_0d2d), onp.Array2D[np.float64] | sparse.csr_array[np.float64, tuple[int, int]])
assert_type(_csr_arr_any.maximum(_f64_0d2d), onp.Array2D[Any] | sparse.csr_array[Any, tuple[int, int]])
