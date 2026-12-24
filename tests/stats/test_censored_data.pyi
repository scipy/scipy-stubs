from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.stats import CensoredData

###

type _LeftCensored[ScalarT: np.float64 | np.complex128] = CensoredData[ScalarT, ScalarT, np.float64, np.float64]
type _RightCensored[ScalarT: np.float64 | np.complex128] = CensoredData[ScalarT, np.float64, ScalarT, np.float64]
type _IntervalCensored[ScalarT: np.float64 | np.complex128] = CensoredData[ScalarT, np.float64, np.float64, ScalarT]

###

_py_bool_1d: list[bool]
_i64_1d: onp.Array1D[np.int64]
_py_float_1d: list[float]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_py_complex_1d: list[complex]
_c64_1d: onp.Array1D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]

_py_float_2d: list[list[float]]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_py_complex_2d: list[list[complex]]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]

###

# CensoredData
assert_type(
    CensoredData(_py_float_1d, right=_py_float_1d, interval=_py_float_2d),
    CensoredData[np.float64, np.float64, np.float64, np.float64],
)

# left_censored
assert_type(CensoredData.left_censored(_py_float_1d, _py_bool_1d), _LeftCensored[np.float64])
assert_type(CensoredData.left_censored(_f32_1d, _py_bool_1d), _LeftCensored[np.float64])
assert_type(CensoredData.left_censored(_f64_1d, _py_bool_1d), _LeftCensored[np.float64])
assert_type(CensoredData.left_censored(_py_complex_1d, _py_bool_1d), _LeftCensored[np.complex128])
assert_type(CensoredData.left_censored(_c64_1d, _py_bool_1d), _LeftCensored[np.complex128])
assert_type(CensoredData.left_censored(_c128_1d, _py_bool_1d), _LeftCensored[np.complex128])
assert_type(CensoredData.left_censored(_f64_1d, _i64_1d), _LeftCensored[np.float64])

# right_censored
assert_type(CensoredData.right_censored(_py_float_1d, _py_bool_1d), _RightCensored[np.float64])
assert_type(CensoredData.right_censored(_f32_1d, _py_bool_1d), _RightCensored[np.float64])
assert_type(CensoredData.right_censored(_f64_1d, _py_bool_1d), _RightCensored[np.float64])
assert_type(CensoredData.right_censored(_py_complex_1d, _py_bool_1d), _RightCensored[np.complex128])
assert_type(CensoredData.right_censored(_c64_1d, _py_bool_1d), _RightCensored[np.complex128])
assert_type(CensoredData.right_censored(_c128_1d, _py_bool_1d), _RightCensored[np.complex128])
assert_type(CensoredData.right_censored(_f64_1d, _i64_1d), _RightCensored[np.float64])

# interval_censored
assert_type(CensoredData.interval_censored(_py_float_1d, _py_float_1d), _IntervalCensored[np.float64])
assert_type(CensoredData.interval_censored(_f32_2d, _f32_2d), _IntervalCensored[np.float64])
assert_type(CensoredData.interval_censored(_f64_2d, _f64_2d), _IntervalCensored[np.float64])
assert_type(CensoredData.interval_censored(_py_complex_1d, _py_float_1d), _IntervalCensored[np.complex128])
assert_type(CensoredData.interval_censored(_py_float_1d, _py_complex_1d), _IntervalCensored[np.complex128])
assert_type(CensoredData.interval_censored(_c64_1d, _c64_1d), _IntervalCensored[np.complex128])
assert_type(CensoredData.interval_censored(_c128_1d, _c128_1d), _IntervalCensored[np.complex128])
