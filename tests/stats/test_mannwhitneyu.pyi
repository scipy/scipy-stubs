# type-tests for `mannwhitneyu` from `stats/_mannwhitneyu.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.stats import mannwhitneyu
from scipy.stats._mannwhitneyu import MannwhitneyuResult

###

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
_py_i_3d: list[list[list[int]]]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

_i16_1d: onp.Array1D[np.int16]
_i16_2d: onp.Array2D[np.int16]
_i16_3d: onp.Array3D[np.int16]
_i16_nd: onp.ArrayND[np.int16]
_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_3d: onp.Array3D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

###

# NOTE: the pyrefly ignores are needed because of https://github.com/facebook/pyrefly/issues/4910

# statistic

# 0d
assert_type(mannwhitneyu(1, 2.5).statistic, np.float64 | Any)

# 1d
assert_type(mannwhitneyu(_py_i_1d, _py_i_1d).statistic, np.float64)
assert_type(mannwhitneyu(_py_f_1d, _py_f_1d).statistic, np.float64)
assert_type(mannwhitneyu(_i16_1d, _i16_1d).statistic, np.float64)
assert_type(mannwhitneyu(_f32_1d, _f32_1d).statistic, np.float32)
assert_type(mannwhitneyu(_f64_1d, _f64_1d).statistic, np.float64)
assert_type(mannwhitneyu(_py_i_1d, _py_i_1d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_py_f_1d, _py_f_1d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_i16_1d, _i16_1d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_f32_1d, _f32_1d, axis=None).statistic, np.float32)
assert_type(mannwhitneyu(_f64_1d, _f64_1d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_py_i_1d, _py_i_1d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_py_f_1d, _py_f_1d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_i16_1d, _i16_1d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_1d, _f32_1d, keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_1d, _f64_1d, keepdims=True).statistic, onp.ArrayND[np.float64])

# 2d
assert_type(mannwhitneyu(_py_i_2d, _py_i_2d).statistic, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_py_f_2d, _py_f_2d).statistic, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_i16_2d, _i16_2d).statistic, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_f32_2d, _f32_2d).statistic, onp.Array1D[np.float32])
assert_type(mannwhitneyu(_f64_2d, _f64_2d).statistic, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_py_i_2d, _py_i_2d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_py_f_2d, _py_f_2d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_i16_2d, _i16_2d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_f32_2d, _f32_2d, axis=None).statistic, np.float32)
assert_type(mannwhitneyu(_f64_2d, _f64_2d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_py_i_2d, _py_i_2d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_py_f_2d, _py_f_2d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_i16_2d, _i16_2d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_2d, _f32_2d, keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_2d, _f64_2d, keepdims=True).statistic, onp.ArrayND[np.float64])

# 3d
assert_type(mannwhitneyu(_py_i_3d, _py_i_3d).statistic, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_py_f_3d, _py_f_3d).statistic, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_i16_3d, _i16_3d).statistic, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_f32_3d, _f32_3d).statistic, onp.Array2D[np.float32])
assert_type(mannwhitneyu(_f64_3d, _f64_3d).statistic, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_py_i_3d, _py_i_3d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_py_f_3d, _py_f_3d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_i16_3d, _i16_3d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_f32_3d, _f32_3d, axis=None).statistic, np.float32)
assert_type(mannwhitneyu(_f64_3d, _f64_3d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_py_i_3d, _py_i_3d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_py_f_3d, _py_f_3d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_i16_3d, _i16_3d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_3d, _f32_3d, axis=(1, 2), keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_3d, _f64_3d, axis=(1, 2), keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_3d, _f32_3d, axis=(1, 2)).statistic, onp.ArrayND[np.float32] | Any)
assert_type(mannwhitneyu(_f64_3d, _f64_3d, axis=(1, 2)).statistic, onp.ArrayND[np.float64] | Any)

# nd
assert_type(mannwhitneyu(_i16_nd, _i16_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
# pyright 1.1.412 regression workaround on numpy<2.1
assert_subtype[np.float32 | Any](mannwhitneyu(_f32_nd, _f32_nd).statistic)
assert_type(mannwhitneyu(_f64_nd, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(mannwhitneyu(_i16_nd, _i16_nd, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_f32_nd, _f32_nd, axis=None).statistic, np.float32)
assert_type(mannwhitneyu(_f64_nd, _f64_nd, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_i16_nd, _i16_nd, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_nd, _f32_nd, keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_nd, _f64_nd, keepdims=True).statistic, onp.ArrayND[np.float64])

# pvalue

# 1d
assert_type(mannwhitneyu(_py_i_1d, _py_i_1d).pvalue, np.float64)
assert_type(mannwhitneyu(_py_f_1d, _py_f_1d).pvalue, np.float64)
assert_type(mannwhitneyu(_i16_1d, _i16_1d).pvalue, np.float64)
assert_type(mannwhitneyu(_f32_1d, _f32_1d).pvalue, np.float32)
assert_type(mannwhitneyu(_f64_1d, _f64_1d).pvalue, np.float64)
assert_type(mannwhitneyu(_py_i_1d, _py_i_1d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_py_f_1d, _py_f_1d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_i16_1d, _i16_1d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_f32_1d, _f32_1d, axis=None).pvalue, np.float32)
assert_type(mannwhitneyu(_f64_1d, _f64_1d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_py_i_1d, _py_i_1d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_py_f_1d, _py_f_1d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_i16_1d, _i16_1d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_1d, _f32_1d, keepdims=True).pvalue, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_1d, _f64_1d, keepdims=True).pvalue, onp.ArrayND[np.float64])

# 2d
assert_type(mannwhitneyu(_py_i_2d, _py_i_2d).pvalue, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_py_f_2d, _py_f_2d).pvalue, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_i16_2d, _i16_2d).pvalue, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_f32_2d, _f32_2d).pvalue, onp.Array1D[np.float32])
assert_type(mannwhitneyu(_f64_2d, _f64_2d).pvalue, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_py_i_2d, _py_i_2d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_py_f_2d, _py_f_2d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_i16_2d, _i16_2d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_f32_2d, _f32_2d, axis=None).pvalue, np.float32)
assert_type(mannwhitneyu(_f64_2d, _f64_2d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_py_i_2d, _py_i_2d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_py_f_2d, _py_f_2d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_i16_2d, _i16_2d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_2d, _f32_2d, keepdims=True).pvalue, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_2d, _f64_2d, keepdims=True).pvalue, onp.ArrayND[np.float64])

# 3d
assert_type(mannwhitneyu(_py_i_3d, _py_i_3d).pvalue, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_py_f_3d, _py_f_3d).pvalue, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_i16_3d, _i16_3d).pvalue, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_f32_3d, _f32_3d).pvalue, onp.Array2D[np.float32])
assert_type(mannwhitneyu(_f64_3d, _f64_3d).pvalue, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_py_i_3d, _py_i_3d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_py_f_3d, _py_f_3d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_i16_3d, _i16_3d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_f32_3d, _f32_3d, axis=None).pvalue, np.float32)
assert_type(mannwhitneyu(_f64_3d, _f64_3d, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_py_i_3d, _py_i_3d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_py_f_3d, _py_f_3d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_i16_3d, _i16_3d, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_3d, _f32_3d, keepdims=True).pvalue, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_3d, _f64_3d, keepdims=True).pvalue, onp.ArrayND[np.float64])

# nd
assert_type(mannwhitneyu(_i16_nd, _i16_nd).pvalue, np.float64 | Any)  # pyrefly:ignore[assert-type]
# pyright 1.1.412 regression workaround on numpy<2.1
assert_subtype[np.float32 | Any](mannwhitneyu(_f32_nd, _f32_nd).pvalue)
assert_type(mannwhitneyu(_f64_nd, _f64_nd).pvalue, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(mannwhitneyu(_i16_nd, _i16_nd, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_f32_nd, _f32_nd, axis=None).pvalue, np.float32)
assert_type(mannwhitneyu(_f64_nd, _f64_nd, axis=None).pvalue, np.float64)
assert_type(mannwhitneyu(_i16_nd, _i16_nd, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f32_nd, _f32_nd, keepdims=True).pvalue, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f64_nd, _f64_nd, keepdims=True).pvalue, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(xp.arange(8.0), xp.arange(8.0)), MannwhitneyuResult[Array, Array])
assert_type(mannwhitneyu(_f32_1d, _f64_1d).statistic, np.float64)
assert_type(mannwhitneyu(_f16_1d, _f32_1d).statistic, np.float32)
assert_type(mannwhitneyu(_f32_2d, _f64_2d).statistic, onp.Array1D[np.float64])
assert_type(mannwhitneyu(_f16_2d, _f32_2d).statistic, onp.Array1D[np.float32])
assert_type(mannwhitneyu(_f32_3d, _f64_3d).statistic, onp.Array2D[np.float64])
assert_type(mannwhitneyu(_f16_3d, _f32_3d).statistic, onp.Array2D[np.float32])
assert_type(mannwhitneyu(_f32_1d, _f64_2d).statistic, onp.ArrayND[np.float64] | Any)
assert_type(mannwhitneyu(_f32_2d, _f64_2d, axis=None).statistic, np.float64)
assert_type(mannwhitneyu(_f32_1d, _f64_1d, keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(mannwhitneyu(_f16_1d, _f32_2d).statistic, onp.ArrayND[np.float32] | Any)
assert_type(mannwhitneyu(_f16_1d, _f32_1d, axis=None).statistic, np.float32)
assert_type(mannwhitneyu(_f16_2d, _f32_2d, keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(mannwhitneyu(_f16_2d, _f16_2d, axis=None).statistic, np.float64 | Any)
assert_type(mannwhitneyu(_f16_1d, _f16_1d, keepdims=True).statistic, onp.ArrayND[np.float64 | Any])
assert_type(mannwhitneyu(_f32_nd, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
# pyright 1.1.412 regression workaround on numpy<2.1
assert_subtype[np.float32 | Any](mannwhitneyu(_f16_nd, _f32_nd).statistic)
