# type-tests for `stats/_bws_test.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.stats import bws_test
from scipy.stats._resampling import PermutationTestResult

###

_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_i64_3d: onp.Array3D[np.int64]
_i64_nd: onp.ArrayND[np.int64]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_py_f_1d: list[float]

###
# bws_test

assert_type(bws_test(_py_f_1d, _py_f_1d), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(_f64_1d, _f64_1d), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(_i64_1d, _i64_1d), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(_f64_1d, _f64_1d, alternative="less"), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(_f32_1d, _f32_1d), PermutationTestResult[np.float32, onp.Array1D[np.float32]])
# workaround for pyrefly (1.2.0), which infers `Unknown` here
assert_subtype[PermutationTestResult[np.float64 | Any, onp.ArrayND[np.float64]]](bws_test(_f64_nd, _f64_nd))

assert_type(bws_test(_f64_2d, _f64_2d, axis=1), PermutationTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]])
assert_type(bws_test(_f32_2d, _f32_2d, axis=1), PermutationTestResult[onp.Array1D[np.float32], onp.Array2D[np.float32]])

assert_type(bws_test(_f64_1d, _f64_1d, axis=None), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(_f64_2d, _f64_2d, axis=None), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(_f32_2d, _f32_2d, axis=None), PermutationTestResult[np.float32, onp.Array1D[np.float32]])
assert_type(bws_test(_f64_nd, _f64_nd, axis=None), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(xp.arange(8.0), xp.arange(8.0)), PermutationTestResult[Array, Array])
assert_type(bws_test(_i64_2d, _i64_2d, axis=None), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(bws_test(_i64_2d, _i64_2d), PermutationTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]])
assert_type(bws_test(_i64_3d, _i64_3d), PermutationTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]])
assert_type(bws_test(_f64_3d, _f64_3d), PermutationTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]])
assert_type(bws_test(_i64_2d, _i64_1d, axis=-1), PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]])
assert_type(bws_test(_f64_1d, _f64_2d, axis=-1), PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]])
assert_type(bws_test(_f32_2d, _f64_2d, axis=None), PermutationTestResult[np.float64 | Any, onp.Array1D[np.float64 | Any]])
assert_type(bws_test(_f32_2d, _f64_2d), PermutationTestResult[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.float64 | Any]])
# https://github.com/facebook/pyrefly/issues/4910
assert_type(bws_test(_i64_nd, _i64_nd), PermutationTestResult[np.float64 | Any, onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
