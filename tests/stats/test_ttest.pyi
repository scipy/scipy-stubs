# type-tests for `ttest_*` from `stats/_stats_py.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import PermutationMethod, ttest_1samp, ttest_ind, ttest_rel
from scipy.stats._stats_py import TtestResult

###

_bool_0d: np.bool

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
_py_i_3d: list[list[list[int]]]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

_i8_1d: onp.Array1D[np.int8]
_i8_2d: onp.Array2D[np.int8]
_i8_3d: onp.Array3D[np.int8]
_i8_nd: onp.ArrayND[np.int8]

_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_3d: onp.Array3D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_0d: np.float64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

###

# ttest_1samp

assert_type(ttest_1samp(_py_i_1d, 0).statistic, np.float64)
assert_type(ttest_1samp(_py_f_1d, 0.0).statistic, np.float64)
assert_type(ttest_1samp(_i8_1d, 0).statistic, np.float64)
assert_type(ttest_1samp(_f16_1d, np.float16(0)).statistic, np.float64 | Any)
assert_type(ttest_1samp(_f32_1d, 0.0).statistic, np.float32)
assert_type(ttest_1samp(_f64_1d, np.float64(0)).statistic, np.float64)

assert_type(ttest_1samp(_py_i_2d, 0).statistic, onp.Array1D[np.float64])
assert_type(ttest_1samp(_py_f_2d, 0.0).statistic, onp.Array1D[np.float64])
assert_type(ttest_1samp(_i8_2d, 0).statistic, onp.Array1D[np.float64])
assert_type(ttest_1samp(_f16_2d, 0.0).statistic, onp.Array1D[np.float64 | Any])
assert_type(ttest_1samp(_f32_2d, _f32_1d).statistic, onp.Array1D[np.float32])
assert_type(ttest_1samp(_f64_2d, _f64_1d).statistic, onp.Array1D[np.float64])

assert_type(ttest_1samp(_py_i_3d, 0).statistic, onp.Array2D[np.float64])
assert_type(ttest_1samp(_py_f_3d, 0.0).statistic, onp.Array2D[np.float64])
assert_type(ttest_1samp(_i8_3d, 0).statistic, onp.Array2D[np.float64])
assert_type(ttest_1samp(_f16_3d, 0.0).statistic, onp.Array2D[np.float64 | Any])
assert_type(ttest_1samp(_f32_3d, 0.0).statistic, onp.Array2D[np.float32])
assert_type(ttest_1samp(_f64_3d, 0.0).statistic, onp.Array2D[np.float64])
assert_type(ttest_1samp(_f64_3d, 0.0, axis=(1, 2)).statistic, onp.ArrayND[np.float64 | Any] | np.float64 | Any)

# https://github.com/facebook/pyrefly/issues/4910
assert_type(ttest_1samp(_i8_nd, 0).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_1samp(_f16_nd, 0.0).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_1samp(_f32_nd, 0.0).statistic, np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_1samp(_f64_nd, 0.0).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]

assert_type(ttest_1samp(_f32_1d, _f64_0d).statistic, np.float64 | Any)
assert_type(ttest_1samp(_i8_1d, _f32_1d).statistic, np.float64 | Any)
assert_type(ttest_1samp(_i8_1d, _f64_1d).statistic, np.float64)
assert_type(ttest_1samp(_f64_1d, _f32_1d).statistic, np.float64 | Any)
assert_type(ttest_1samp(_f32_1d, _f16_1d).statistic, np.float64 | Any)
assert_type(ttest_1samp(_f32_1d, 0).statistic, np.float32)

assert_type(ttest_1samp(_f64_nd, 0.0, axis=None).statistic, np.float64)
assert_type(ttest_1samp(_f64_nd, 0.0, axis=(1, 2), keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(ttest_1samp(_f32_nd, 0.0, axis=None).statistic, np.float32)
assert_type(ttest_1samp(_f32_nd, 0.0, keepdims=True).statistic, onp.ArrayND[np.float32])

assert_type(ttest_1samp(_py_i_1d, 0).df, np.int_)
assert_type(ttest_1samp(_py_i_2d, 0).df, onp.Array1D[np.int_])
assert_type(ttest_1samp(_py_i_3d, 0).df, onp.Array2D[np.int_])
# https://github.com/facebook/pyrefly/issues/4910
assert_type(ttest_1samp(_i8_nd, 0).df, np.int_ | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_1samp(_f32_nd, _f64_0d).df, np.int_ | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_1samp(xp.arange(8.0), 0), TtestResult[Array, Array])
assert_type(ttest_1samp(_f32_nd, _f64_nd, axis=None).statistic, np.float64 | Any)
assert_type(ttest_1samp(_f32_1d, _f64_0d, keepdims=True).statistic, onp.ArrayND[np.float64 | Any])

# ttest_ind

assert_type(ttest_ind(_py_i_1d, _py_i_1d).statistic, np.float64)
assert_type(ttest_ind(_py_f_1d, _py_f_1d).statistic, np.float64)
assert_type(ttest_ind(_i8_1d, _i8_1d).statistic, np.float64)
assert_type(ttest_ind(_f16_1d, _f16_1d).statistic, np.float64 | Any)
assert_type(ttest_ind(_f32_1d, _f32_1d).statistic, np.float32)
assert_type(ttest_ind(_f64_1d, _f64_1d).statistic, np.float64)
assert_type(ttest_ind(_py_f_1d, 0.0).statistic, np.float64 | Any)

assert_type(ttest_ind(_py_i_2d, _py_i_2d).statistic, onp.Array1D[np.float64])
assert_type(ttest_ind(_py_f_2d, _py_f_2d).statistic, onp.Array1D[np.float64])
assert_type(ttest_ind(_i8_2d, _i8_2d).statistic, onp.Array1D[np.float64])
assert_type(ttest_ind(_f16_2d, _f16_2d).statistic, onp.Array1D[np.float64 | Any])
assert_type(ttest_ind(_f32_2d, _f32_2d).statistic, onp.Array1D[np.float32])
assert_type(ttest_ind(_f64_2d, _f64_2d).statistic, onp.Array1D[np.float64])

assert_type(ttest_ind(_py_i_3d, _py_i_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_ind(_py_f_3d, _py_f_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_ind(_i8_3d, _i8_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_ind(_f16_3d, _f16_3d).statistic, onp.Array2D[np.float64 | Any])
assert_type(ttest_ind(_f32_3d, _f32_3d).statistic, onp.Array2D[np.float32])
assert_type(ttest_ind(_f64_3d, _f64_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_ind(_f64_3d, _f64_3d, axis=(1, 2)).statistic, onp.ArrayND[np.float64 | Any] | np.float64 | Any)

assert_type(ttest_ind(_f64_1d, _f64_1d, method=PermutationMethod(99)).pvalue, np.float64)
assert_type(ttest_ind(_f64_1d, _f64_1d, equal_var=_bool_0d).statistic, np.float64)

assert_type(ttest_ind(_f16_1d, _f16_1d).pvalue, np.float64 | Any)
_tstat, _pvalue = ttest_ind(_f64_1d, _f64_1d)
assert_type(_tstat, np.float64)
assert_type(_pvalue, np.float64)

# https://github.com/facebook/pyrefly/issues/4910
assert_type(ttest_ind(_i8_nd, _i8_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_ind(_f16_nd, _f16_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_ind(_f32_nd, _f32_nd).statistic, np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_ind(_f64_nd, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_ind(xp.arange(8.0), xp.arange(8.0)), TtestResult[Array, Array])
assert_type(ttest_ind(_f64_nd, _f64_nd, axis=None).statistic, np.float64)
assert_type(ttest_ind(_f64_nd, _f64_nd, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(ttest_ind(_f32_nd, _f32_nd, axis=None).statistic, np.float32)
assert_type(ttest_ind(_f32_nd, _f32_nd, keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(ttest_ind(_f32_nd, _f64_nd, axis=None).statistic, np.float64 | Any)
assert_type(ttest_ind(_f32_nd, _f64_nd, keepdims=True).statistic, onp.ArrayND[np.float64 | Any])

# ttest_rel

assert_type(ttest_rel(_py_i_1d, _py_i_1d).statistic, np.float64)
assert_type(ttest_rel(_py_f_1d, _py_f_1d).statistic, np.float64)
assert_type(ttest_rel(_i8_1d, _i8_1d).statistic, np.float64)
assert_type(ttest_rel(_f16_1d, _f16_1d).statistic, np.float64 | Any)
assert_type(ttest_rel(_f32_1d, _f32_1d).statistic, np.float32)
assert_type(ttest_rel(_f64_1d, _f64_1d).statistic, np.float64)

assert_type(ttest_rel(_py_i_2d, _py_i_2d).statistic, onp.Array1D[np.float64])
assert_type(ttest_rel(_py_f_2d, _py_f_2d).statistic, onp.Array1D[np.float64])
assert_type(ttest_rel(_i8_2d, _i8_2d).statistic, onp.Array1D[np.float64])
assert_type(ttest_rel(_f16_2d, _f16_2d).statistic, onp.Array1D[np.float64 | Any])
assert_type(ttest_rel(_f32_2d, _f32_2d).statistic, onp.Array1D[np.float32])
assert_type(ttest_rel(_f64_2d, _f64_2d).statistic, onp.Array1D[np.float64])

assert_type(ttest_rel(_py_i_3d, _py_i_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_rel(_py_f_3d, _py_f_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_rel(_i8_3d, _i8_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_rel(_f16_3d, _f16_3d).statistic, onp.Array2D[np.float64 | Any])
assert_type(ttest_rel(_f32_3d, _f32_3d).statistic, onp.Array2D[np.float32])
assert_type(ttest_rel(_f64_3d, _f64_3d).statistic, onp.Array2D[np.float64])
assert_type(ttest_rel(_f64_3d, _f64_3d, axis=(1, 2)).statistic, onp.ArrayND[np.float64 | Any] | np.float64 | Any)

assert_type(ttest_rel(_py_i_1d, _py_i_1d).df, np.int_)
assert_type(ttest_rel(_py_i_2d, _py_i_2d).df, onp.Array1D[np.int_])
assert_type(ttest_rel(_py_i_3d, _py_i_3d).df, onp.Array2D[np.int_])
# https://github.com/facebook/pyrefly/issues/4910
assert_type(ttest_rel(_i8_nd, _i8_nd).df, np.int_ | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_rel(_f16_nd, _f16_nd).df, np.int_ | Any)  # pyrefly:ignore[assert-type]
assert_type(ttest_rel(xp.arange(8.0), xp.ones(8)), TtestResult[Array, Array])
assert_type(ttest_rel(_f64_nd, _f64_nd, axis=None).statistic, np.float64)
assert_type(ttest_rel(_f64_nd, _f64_nd, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(ttest_rel(_f32_nd, _f32_nd, axis=None).statistic, np.float32)
assert_type(ttest_rel(_f32_nd, _f32_nd, keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(ttest_rel(_f32_nd, _f64_nd, axis=None).statistic, np.float64 | Any)
assert_type(ttest_rel(_f32_nd, _f64_nd, keepdims=True).statistic, onp.ArrayND[np.float64 | Any])
assert_type(ttest_rel(_f32_nd, _f32_nd).statistic, np.float32 | Any)  # pyrefly:ignore[assert-type]
