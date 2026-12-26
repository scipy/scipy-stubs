from collections.abc import Sequence
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import coo_array
from scipy.stats.contingency import crosstab

###

_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]

_py_b_1d: list[bool]
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]
_list_bytes: list[bytes]
_py_s_1d: list[str]

###

assert_type(crosstab(_f32_2d, _f32_2d).elements, Sequence[onp.Array1D[np.float32] | Any])
assert_type(crosstab(_f64_2d, _f64_2d, levels=(None, _py_f_1d)).elements, Sequence[onp.Array1D[np.float64] | Any])
assert_type(crosstab(_py_b_1d, _py_b_1d, levels=(None, _py_b_1d)).elements, Sequence[onp.Array1D[np.bool] | Any])
assert_type(crosstab(_py_i_1d, _py_i_1d, levels=(None, _py_i_1d)).elements, Sequence[onp.Array1D[np.int_] | Any])
assert_type(crosstab(_py_f_1d, _py_f_1d, levels=(None, _py_f_1d)).elements, Sequence[onp.Array1D[np.float64] | Any])
assert_type(crosstab(_py_c_1d, _py_c_1d, levels=(None, _py_c_1d)).elements, Sequence[onp.Array1D[np.complex128] | Any])
assert_type(crosstab(_list_bytes, _list_bytes, levels=(None, _list_bytes)).elements, Sequence[onp.Array1D[np.bytes_] | Any])
assert_type(crosstab(_py_s_1d, _py_s_1d, levels=(None, _py_s_1d)).elements, Sequence[onp.Array1D[np.str_] | Any])
assert_type(crosstab(_py_s_1d, _py_i_1d).elements, Sequence[onp.Array1D[Any] | Any])

assert_type(crosstab(_f64_2d, _f64_2d).count, onp.ArrayND[np.intp])
assert_type(crosstab(_f64_2d, _f64_2d, levels=_f64_2d, sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_b_1d, _py_b_1d, levels=(None, _py_b_1d), sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_i_1d, _py_i_1d, levels=(None, _py_i_1d), sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_f_1d, _py_f_1d, levels=(None, _py_f_1d), sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_c_1d, _py_c_1d, levels=(None, _py_c_1d), sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_list_bytes, _list_bytes, levels=(None, _list_bytes), sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_s_1d, _py_s_1d, levels=(None, _py_s_1d), sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_s_1d, _py_i_1d, sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_i_1d, sparse=True).count, coo_array[np.intp])
assert_type(crosstab(_py_i_1d, _py_s_1d, _py_i_1d, sparse=True).count, coo_array[np.intp])

assert_type(crosstab(_py_i_1d, _py_i_1d)[1], onp.ArrayND[np.intp])
assert_type(crosstab(_py_i_1d, _py_i_1d, sparse=True)[1], coo_array[np.intp])
