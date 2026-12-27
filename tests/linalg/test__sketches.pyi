from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from scipy.linalg import clarkson_woodruff_transform
from scipy.sparse import coo_array, csc_array, csr_array, csr_matrix, sparray, spmatrix

_arr_any: npt.NDArray[Any]
_arr_i8: npt.NDArray[np.int8]
_arr_f32: npt.NDArray[np.float32]

_sparse_any: spmatrix[Any] | sparray[Any]
_sparse_i8: spmatrix[np.int8] | sparray[np.int8]
_sparse_f32: spmatrix[np.float32] | sparray[np.float32]
_csr_arr_f32: csr_array[np.float32, tuple[int, int]]
_csr_mat_i8: csr_matrix[np.int8]
_coo_arr_f32: coo_array[np.float32, tuple[int, int]]

###

assert_type(clarkson_woodruff_transform(_arr_any, 2), onp.ArrayND[Any])
assert_type(clarkson_woodruff_transform(_arr_i8, 2), onp.ArrayND[np.int8])
assert_type(clarkson_woodruff_transform(_arr_f32, 2), onp.ArrayND[np.float32])

assert_type(clarkson_woodruff_transform(_csr_arr_f32, 2), csr_array[np.float32, tuple[int, int]])
assert_type(clarkson_woodruff_transform(_csr_mat_i8, 2), csr_matrix[np.int8])

assert_type(clarkson_woodruff_transform(_coo_arr_f32, 2), csc_array[np.float32] | Any)
assert_type(clarkson_woodruff_transform(_sparse_any, 2), csc_array[Any] | Any)
assert_type(clarkson_woodruff_transform(_sparse_i8, 2), csc_array[np.int8] | Any)
assert_type(clarkson_woodruff_transform(_sparse_f32, 2), csc_array[np.float32] | Any)
