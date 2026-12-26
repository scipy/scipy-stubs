# type-tests for `mode` from `stats/_stats_py.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import mode
from scipy.stats._stats_py import ModeResult

_py_f_0d: float
_py_f_1d: list[float]
_py_f_2d: list[list[float]]

_py_c_0d: complex
_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]

_i8_0d: np.int8
_i8_1d: onp.Array1D[np.int8]
_i8_2d: onp.Array2D[np.int8]
_i8_nd: onp.ArrayND[np.int8]

_f16_0d: np.float16
_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64]

###

assert_type(mode(1)[0], np.intp)
assert_type(mode(_py_f_0d)[0], np.float64)
assert_type(mode(_i8_0d)[0], np.int8)
assert_type(mode(_f16_0d)[0], np.float16)

assert_type(mode([1])[0], np.intp)
assert_type(mode(_py_f_1d)[0], np.float64)
assert_type(mode(_i8_1d)[0], np.int8)
assert_type(mode(_f16_1d)[0], np.float16)
assert_type(mode(_c64_1d)[0], np.complex64)

assert_type(mode([[1]])[0], onp.ArrayND[np.intp])
assert_type(mode(_py_f_2d)[0], onp.ArrayND[np.float64])
assert_type(mode(_i8_2d)[0], onp.ArrayND[np.int8])
assert_type(mode(_f16_2d)[0], onp.ArrayND[np.float16])
assert_type(mode(_c64_2d)[0], onp.ArrayND[np.complex64])

assert_type(mode(_i8_nd)[0], np.int8 | Any)  # pyrefly:ignore[assert-type]
assert_type(mode(_i8_nd).count, np.intp | Any)  # pyrefly:ignore[assert-type]
assert_type(mode(_f16_nd, axis=1)[0], np.float16 | Any)  # pyrefly:ignore[assert-type]
assert_type(mode(_c64_nd)[0], np.complex64 | Any)  # pyrefly:ignore[assert-type]

assert_type(mode(1, axis=None)[0], np.intp)
assert_type(mode(_py_f_0d, axis=None)[0], np.float64)
assert_type(mode(_i8_0d, axis=None)[0], np.int8)
assert_type(mode(_f16_0d, axis=None)[0], np.float16)

assert_type(mode([1], axis=None)[0], np.intp)
assert_type(mode(_py_f_1d, axis=None)[0], np.float64)
assert_type(mode(_i8_1d, axis=None)[0], np.int8)
assert_type(mode(_f16_1d, axis=None)[0], np.float16)

assert_type(mode([[1]], axis=None)[0], np.intp)
assert_type(mode(_py_f_2d, axis=None)[0], np.float64)
assert_type(mode(_i8_2d, axis=None)[0], np.int8)
assert_type(mode(_f16_2d, axis=None)[0], np.float16)
assert_type(mode(_c64_2d, axis=None)[0], np.complex64)

assert_type(mode(1, keepdims=True)[0], onp.ArrayND[np.intp])
assert_type(mode(_py_f_0d, keepdims=True)[0], onp.ArrayND[np.float64])
assert_type(mode(_i8_0d, keepdims=True)[0], onp.ArrayND[np.int8])
assert_type(mode(_f16_0d, keepdims=True)[0], onp.ArrayND[np.float16])

assert_type(mode([1], keepdims=True)[0], onp.ArrayND[np.intp])
assert_type(mode(_py_f_1d, keepdims=True)[0], onp.ArrayND[np.float64])
assert_type(mode(_i8_1d, keepdims=True)[0], onp.ArrayND[np.int8])
assert_type(mode(_f16_1d, keepdims=True)[0], onp.ArrayND[np.float16])

assert_type(mode([[1]], keepdims=True)[0], onp.ArrayND[np.intp])
assert_type(mode(_py_f_2d, axis=(0, 1), keepdims=True)[0], onp.ArrayND[np.float64])
assert_type(mode(_i8_2d, keepdims=True)[0], onp.ArrayND[np.int8])
assert_type(mode(_f16_2d, keepdims=True)[0], onp.ArrayND[np.float16])
assert_type(mode(_c64_2d, keepdims=True)[0], onp.ArrayND[np.complex64])

assert_type(mode(_py_c_0d), ModeResult)
assert_type(mode(_py_c_1d), ModeResult)
assert_type(mode(_py_c_2d), ModeResult)
assert_type(mode(_py_c_2d, axis=None), ModeResult)
assert_type(mode(_py_c_2d, keepdims=True), ModeResult)
assert_type(mode(xp.ones(3)), ModeResult[Array, Array])
