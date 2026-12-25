from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from scipy.linalg import clarkson_woodruff_transform
from scipy.sparse import coo_array, csc_array, csr_array, csr_matrix, sparray, spmatrix

arr_any: npt.NDArray[Any]
arr_i8: npt.NDArray[np.int8]
arr_f32: npt.NDArray[np.float32]

sparse_any: spmatrix[Any] | sparray[Any]
sparse_i8: spmatrix[np.int8] | sparray[np.int8]
sparse_f32: spmatrix[np.float32] | sparray[np.float32]
csr_arr_f32: csr_array[np.float32, tuple[int, int]]
csr_mat_i8: csr_matrix[np.int8]
coo_arr_f32: coo_array[np.float32, tuple[int, int]]

###

assert_type(clarkson_woodruff_transform(arr_any, 2), onp.ArrayND[Any])
assert_type(clarkson_woodruff_transform(arr_i8, 2), onp.ArrayND[np.int8])
assert_type(clarkson_woodruff_transform(arr_f32, 2), onp.ArrayND[np.float32])

assert_type(clarkson_woodruff_transform(csr_arr_f32, 2), csr_array[np.float32, tuple[int, int]])
assert_type(clarkson_woodruff_transform(csr_mat_i8, 2), csr_matrix[np.int8])

assert_type(clarkson_woodruff_transform(coo_arr_f32, 2), csc_array[np.float32] | Any)
assert_type(clarkson_woodruff_transform(sparse_any, 2), csc_array[Any] | Any)
assert_type(clarkson_woodruff_transform(sparse_i8, 2), csc_array[np.int8] | Any)
assert_type(clarkson_woodruff_transform(sparse_f32, 2), csc_array[np.float32] | Any)
