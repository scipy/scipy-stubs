# type-tests for `pearsonr` from `stats/_stats_py.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import MonteCarloMethod, pearsonr
from scipy.stats._stats_py import PearsonRResult

###

_py_i_1d: list[int]
_py_i_2d: list[list[int]]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]

_i32_1d: onp.Array1D[np.int32]

_i8_1d: onp.Array1D[np.int8]
_i8_2d: onp.Array2D[np.int8]

_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_f32_1d: onp.Array1D[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_axis: int | None

###

assert_type(pearsonr(_py_i_1d, _py_i_1d).statistic, np.float64)
assert_type(pearsonr(_py_i_1d, _py_f_1d).statistic, np.float64)
assert_type(pearsonr(_py_i_1d, _i8_1d).statistic, np.float64)
assert_type(pearsonr(_py_i_1d, _f16_1d).statistic, np.float64)
assert_type(pearsonr(_py_i_1d, _f64_1d).statistic, np.float64)
assert_type(pearsonr(_py_f_1d, _py_i_1d).statistic, np.float64)
assert_type(pearsonr(_py_f_1d, _py_f_1d).statistic, np.float64)
assert_type(pearsonr(_py_f_1d, _i8_1d).statistic, np.float64)
assert_type(pearsonr(_py_f_1d, _f16_1d).statistic, np.float64)
assert_type(pearsonr(_py_f_1d, _f64_1d).statistic, np.float64)
assert_type(pearsonr(_i8_1d, _py_i_1d).statistic, np.float64)
assert_type(pearsonr(_i8_1d, _py_f_1d).statistic, np.float64)
assert_type(pearsonr(_i8_1d, _i8_1d).statistic, np.float64 | Any)
assert_type(pearsonr(_i8_1d, _f16_1d).statistic, np.float64 | Any)
assert_type(pearsonr(_i8_1d, _f64_1d).statistic, np.float64)
assert_type(pearsonr(_f16_1d, _py_i_1d).statistic, np.float64)
assert_type(pearsonr(_f16_1d, _py_f_1d).statistic, np.float64)
assert_type(pearsonr(_f16_1d, _i8_1d).statistic, np.float64 | Any)
assert_type(pearsonr(_f16_1d, _f16_1d).statistic, np.float64 | Any)
assert_type(pearsonr(_f16_1d, _f64_1d).statistic, np.float64)
assert_type(pearsonr(_f64_1d, _py_i_1d).statistic, np.float64)
assert_type(pearsonr(_f64_1d, _py_f_1d).statistic, np.float64)
assert_type(pearsonr(_f64_1d, _i8_1d).statistic, np.float64)
assert_type(pearsonr(_f64_1d, _f16_1d).statistic, np.float64)
assert_type(pearsonr(_i32_1d, _f32_1d).statistic, np.float64)
assert_type(pearsonr(_f32_1d, _i32_1d).statistic, np.float64)
assert_type(pearsonr(_f64_1d, _f64_1d).statistic, np.float64)

assert_type(pearsonr(_py_i_2d, _py_i_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_i_2d, _py_f_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_i_2d, _i8_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_i_2d, _f16_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_i_2d, _f64_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_f_2d, _py_i_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_f_2d, _py_f_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_f_2d, _i8_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_f_2d, _f16_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_py_f_2d, _f64_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_i8_2d, _py_i_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_i8_2d, _py_f_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_i8_2d, _i8_2d, axis=None).statistic, np.float64 | Any)
assert_type(pearsonr(_i8_2d, _f16_2d, axis=None).statistic, np.float64 | Any)
assert_type(pearsonr(_i8_2d, _f64_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f16_2d, _py_i_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f16_2d, _py_f_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f16_2d, _i8_2d, axis=None).statistic, np.float64 | Any)
assert_type(pearsonr(_f16_2d, _f16_2d, axis=None).statistic, np.float64 | Any)
assert_type(pearsonr(_f16_2d, _f64_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f64_2d, _py_i_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f64_2d, _py_f_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f64_2d, _i8_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f64_2d, _f16_2d, axis=None).statistic, np.float64)
assert_type(pearsonr(_f64_2d, _f64_2d, axis=None).statistic, np.float64)

assert_type(pearsonr(_py_i_2d, _py_i_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_i_2d, _py_f_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_i_2d, _i8_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_i_2d, _f16_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_i_2d, _f64_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_f_2d, _py_i_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_f_2d, _py_f_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_f_2d, _i8_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_f_2d, _f16_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_py_f_2d, _f64_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_i8_2d, _py_i_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_i8_2d, _py_f_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_i8_2d, _i8_2d).statistic, onp.ArrayND[np.float64 | Any])
assert_type(pearsonr(_i8_2d, _f16_2d).statistic, onp.ArrayND[np.float64 | Any])
assert_type(pearsonr(_i8_2d, _f64_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f16_2d, _py_i_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f16_2d, _py_f_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f16_2d, _i8_2d).statistic, onp.ArrayND[np.float64 | Any])
assert_type(pearsonr(_f16_2d, _f16_2d).statistic, onp.ArrayND[np.float64 | Any])
assert_type(pearsonr(_f16_2d, _f64_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f64_2d, _py_i_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f64_2d, _py_f_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f64_2d, _i8_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f64_2d, _f16_2d).statistic, onp.ArrayND[np.float64])
assert_type(pearsonr(_f64_2d, _f64_2d).statistic, onp.ArrayND[np.float64])

assert_type(pearsonr(_f64_nd, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(pearsonr(_py_f_1d, _f64_nd).statistic, np.float64 | Any)
assert_type(pearsonr(_f16_nd, _f16_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(pearsonr(_f16_1d, _f16_nd).statistic, np.float64 | Any)
assert_type(pearsonr(_f64_2d, _f64_2d, axis=_axis).statistic, np.float64 | Any)

assert_type(pearsonr(_f16_1d, _f16_1d).pvalue, np.float64 | Any)
assert_type(pearsonr(_f16_2d, _f16_2d, axis=None).pvalue, np.float64 | Any)
assert_type(pearsonr(_f16_2d, _f16_2d).pvalue, onp.ArrayND[np.float64 | Any])
assert_type(pearsonr(_f64_1d, _f64_1d).pvalue, np.float64)
assert_type(pearsonr(_f64_1d, _f64_1d)[1], np.float64)

assert_type(pearsonr(_f64_1d, _f64_1d, method=MonteCarloMethod(99)).pvalue, np.float64)
assert_type(pearsonr(xp.arange(8.0), xp.arange(8.0)), PearsonRResult[Array, Array])
