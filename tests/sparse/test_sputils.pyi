from typing import assert_type

import numpy as np
import optype.numpy as onp

from ._types import _bsr_arr, _bsr_mat, _coo_arr, _coo_mat, _csc_arr, _csc_mat, _csr_arr, _csr_mat, _dia_arr, _dia_mat
from scipy import sparse

_i16_1d: onp.Array1D[np.int16]
_i32_1d: onp.Array1D[np.int32]
_u32_1d: onp.Array1D[np.uint32]
_i64_1d: onp.Array1D[np.int64]
_n: int

# get_index_dtype

assert_type(sparse.get_index_dtype(), type[np.int32])
assert_type(sparse.get_index_dtype((_i16_1d, _i16_1d)), type[np.int32])
assert_type(sparse.get_index_dtype(_i32_1d), type[np.int32])
assert_type(sparse.get_index_dtype((_u32_1d, _u32_1d)), type[np.int64])
assert_type(sparse.get_index_dtype(_i64_1d), type[np.int64])
assert_type(sparse.get_index_dtype((_i32_1d, _i64_1d)), type[np.int32 | np.int64])
assert_type(sparse.get_index_dtype(maxval=_n), type[np.int32 | np.int64])
assert_type(sparse.get_index_dtype(_i64_1d, check_contents=True), type[np.int32 | np.int64])

# safely_cast_index_arrays

assert_type(sparse.safely_cast_index_arrays(_bsr_arr), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_bsr_mat), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_csc_arr), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_csc_mat), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_csr_arr), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_csr_mat), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_coo_arr), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_coo_mat), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(sparse.safely_cast_index_arrays(_dia_arr), onp.Array1D[np.int32])
assert_type(sparse.safely_cast_index_arrays(_dia_mat), onp.Array1D[np.int32])
