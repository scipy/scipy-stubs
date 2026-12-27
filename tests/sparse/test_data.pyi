from typing import Any, assert_type

import numpy as np
import optype.numpy.compat as npc

from ._types import (
    _ScalarType,
    _bsr_arr,
    _bsr_mat,
    _coo_arr,
    _coo_mat,
    _csc_arr,
    _csc_mat,
    _csr_arr,
    _csr_mat,
    _dia_arr,
    _dia_mat,
)
from scipy import sparse

###

_bsr_arr_ui16: sparse.bsr_array[np.uint16 | np.int16]
_bsr_arr_ui32_64: sparse.bsr_array[np.uint32 | np.int32 | np.uint64 | np.int64]
_bsr_mat_ui16: sparse.bsr_matrix[np.uint16 | np.int16]
_bsr_mat_ui32_64: sparse.bsr_matrix[np.uint32 | np.int32 | np.uint64 | np.int64]

_coo_arr_ui16: sparse.coo_array[np.uint16 | np.int16, tuple[int, int]]
_coo_arr_ui32_64: sparse.coo_array[np.uint32 | np.int32 | np.uint64 | np.int64, tuple[int, int]]
_coo_mat_ui16: sparse.coo_matrix[np.uint16 | np.int16]
_coo_mat_ui32_64: sparse.coo_matrix[np.uint32 | np.int32 | np.uint64 | np.int64]

_csc_arr_ui16: sparse.csc_array[np.uint16 | np.int16]
_csc_arr_ui32_64: sparse.csc_array[np.uint32 | np.int32 | np.uint64 | np.int64]
_csc_mat_ui16: sparse.csc_matrix[np.uint16 | np.int16]
_csc_mat_ui32_64: sparse.csc_matrix[np.uint32 | np.int32 | np.uint64 | np.int64]

_csr_arr_integer: sparse.csr_array[npc.integer]
_csr_arr_ui16: sparse.csr_array[np.uint16 | np.int16]
_csr_arr_ui32_64: sparse.csr_array[np.uint32 | np.int32 | np.uint64 | np.int64]
_csr_mat_ui16: sparse.csr_matrix[np.uint16 | np.int16]
_csr_mat_ui32_64: sparse.csr_matrix[np.uint32 | np.int32 | np.uint64 | np.int64]
_csr_mat_any: sparse.csr_matrix

_dia_arr_ui16: sparse.dia_array[np.uint16 | np.int16]
_dia_arr_ui32_64: sparse.dia_array[np.uint32 | np.int32 | np.uint64 | np.int64]
_dia_mat_ui16: sparse.dia_matrix[np.uint16 | np.int16]
_dia_mat_ui32_64: sparse.dia_matrix[np.uint32 | np.int32 | np.uint64 | np.int64]

###

# NOTE: the sign method shares the same signature with ceil, floor, and trunc

# NOTE: the sqrt method shares the same signature with rint, expm1, log1p, sin, arcsin,
#   sinh, arcsinh, tan, arctan, tanh, arctanh, deg2rad, and rad2deg

###
# BSR

assert_type(_bsr_arr.sign(), sparse.bsr_array[_ScalarType])
assert_type(_bsr_arr.sqrt(), sparse.bsr_array[_ScalarType])
assert_type(_bsr_arr_ui16.sqrt(), sparse.bsr_array[np.float32])
assert_type(_bsr_arr_ui32_64.sqrt(), sparse.bsr_array[np.float64])

assert_type(_bsr_mat.sign(), sparse.bsr_matrix[_ScalarType])
assert_type(_bsr_mat.sqrt(), sparse.bsr_matrix[_ScalarType])
assert_type(_bsr_mat_ui16.sqrt(), sparse.bsr_matrix[np.float32])
assert_type(_bsr_mat_ui32_64.sqrt(), sparse.bsr_matrix[np.float64])

###
# COO

assert_type(_coo_arr.sign(), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr.sqrt(), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(_coo_arr_ui16.sqrt(), sparse.coo_array[np.float32, tuple[int, int]])
assert_type(_coo_arr_ui32_64.sqrt(), sparse.coo_array[np.float64, tuple[int, int]])

assert_type(_coo_mat.sign(), sparse.coo_matrix[_ScalarType])
assert_type(_coo_mat.sqrt(), sparse.coo_matrix[_ScalarType])
assert_type(_coo_mat_ui16.sqrt(), sparse.coo_matrix[np.float32])
assert_type(_coo_mat_ui32_64.sqrt(), sparse.coo_matrix[np.float64])

###
# CSC

assert_type(_csc_arr.sign(), sparse.csc_array[_ScalarType])
assert_type(_csc_arr.sqrt(), sparse.csc_array[_ScalarType])
assert_type(_csc_arr_ui16.sqrt(), sparse.csc_array[np.float32])
assert_type(_csc_arr_ui32_64.sqrt(), sparse.csc_array[np.float64])

assert_type(_csc_mat.sign(), sparse.csc_matrix[_ScalarType])
assert_type(_csc_mat.sqrt(), sparse.csc_matrix[_ScalarType])
assert_type(_csc_mat_ui16.sqrt(), sparse.csc_matrix[np.float32])
assert_type(_csc_mat_ui32_64.sqrt(), sparse.csc_matrix[np.float64])

###
# CSR

assert_type(_csr_arr.sign(), sparse.csr_array[_ScalarType])
assert_type(_csr_arr.sqrt(), sparse.csr_array[_ScalarType])
assert_type(_csr_arr_ui16.sqrt(), sparse.csr_array[np.float32])
assert_type(_csr_arr_ui32_64.sqrt(), sparse.csr_array[np.float64])
assert_type(_csr_arr_integer.sqrt(), sparse.csr_array[Any])
assert_type(_csr_arr_ui16.rint(), sparse.csr_array[np.float32])
assert_type(_csr_arr_ui32_64.rint(), sparse.csr_array[np.float64])

assert_type(_csr_mat.sign(), sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat.sqrt(), sparse.csr_matrix[_ScalarType])
assert_type(_csr_mat_ui16.sqrt(), sparse.csr_matrix[np.float32])
assert_type(_csr_mat_ui32_64.sqrt(), sparse.csr_matrix[np.float64])
assert_type(_csr_mat_any.sqrt(), sparse.csr_matrix[Any])

###
# DIA

assert_type(_dia_arr.sign(), sparse.dia_array[_ScalarType])
assert_type(_dia_arr.sqrt(), sparse.dia_array[_ScalarType])
assert_type(_dia_arr_ui16.sqrt(), sparse.dia_array[np.float32])
assert_type(_dia_arr_ui32_64.sqrt(), sparse.dia_array[np.float64])

assert_type(_dia_mat.sign(), sparse.dia_matrix[_ScalarType])
assert_type(_dia_mat.sqrt(), sparse.dia_matrix[_ScalarType])
assert_type(_dia_mat_ui16.sqrt(), sparse.dia_matrix[np.float32])
assert_type(_dia_mat_ui32_64.sqrt(), sparse.dia_matrix[np.float64])
