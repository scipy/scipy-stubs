from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.special import log_softmax, logsumexp, softmax

_py_f_0d: float
_py_c_0d: complex
_py_f_1d: list[float]
_py_if_1d: list[int | float]
_py_c_1d: list[complex]

_bool_1d: onp.Array1D[np.bool]
_f16_0d: np.float16
_f16_1d: np.ndarray[tuple[int], np.dtype[np.float16]]
_f32_0d: np.float32
_f32_1d: onp.Array1D[np.float32]
_f32_can: onp.CanArrayND[np.float32]
_f64_1d: onp.Array1D[np.float64]
_c64_0d: np.complex64
_c64_1d: np.ndarray[tuple[int], np.dtype[np.complex64]]
_c128_0d: np.complex128
_c128_1d: onp.Array1D[np.complex128]
_c160_0d: np.complex256
_c160_1d: onp.Array1D[np.complex256]

###
# logsumexp

assert_type(logsumexp(_py_f_0d), np.float64)
assert_type(logsumexp(_py_f_1d), np.float64)
assert_type(logsumexp(_py_if_1d), np.float64)
assert_type(logsumexp(_py_c_0d), np.complex128)
assert_type(logsumexp(_py_c_1d), np.complex128)
assert_type(logsumexp(_f16_0d), np.float16)
assert_type(logsumexp(_f16_1d), np.float16)
assert_type(logsumexp(_c64_0d), np.complex64)
assert_type(logsumexp(_c64_1d), np.complex64)

assert_type(logsumexp(_py_f_0d, keepdims=True), onp.ArrayND[np.float64])
assert_type(logsumexp(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(logsumexp(_py_c_0d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(logsumexp(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(logsumexp(_f16_0d, keepdims=True), onp.ArrayND[np.float16])
assert_type(logsumexp(_f16_1d, keepdims=True), onp.ArrayND[np.float16])
assert_type(logsumexp(_c64_0d, keepdims=True), onp.ArrayND[np.complex64])
assert_type(logsumexp(_c64_1d, keepdims=True), onp.ArrayND[np.complex64])

assert_type(logsumexp(_py_f_0d, axis=0), onp.ArrayND[np.float64] | Any)
assert_type(logsumexp(_py_f_1d, axis=0), onp.ArrayND[np.float64] | Any)
assert_type(logsumexp(_py_c_0d, axis=0), onp.ArrayND[np.complex128] | Any)
assert_type(logsumexp(_py_c_1d, axis=0), onp.ArrayND[np.complex128] | Any)
assert_type(logsumexp(_f16_0d, axis=0), onp.ArrayND[np.float16] | Any)
assert_type(logsumexp(_f16_1d, axis=0), onp.ArrayND[np.float16] | Any)
assert_type(logsumexp(_c64_0d, axis=0), onp.ArrayND[np.complex64] | Any)
assert_type(logsumexp(_c64_1d, axis=0), onp.ArrayND[np.complex64] | Any)

assert_type(logsumexp(_py_f_0d, return_sign=True), tuple[np.float64, np.float64])
assert_type(logsumexp(_py_f_1d, return_sign=True), tuple[np.float64, np.float64])
assert_type(logsumexp(_py_if_1d, return_sign=True), tuple[np.float64, np.float64])
assert_type(logsumexp(_py_c_0d, return_sign=True), tuple[np.float64, np.complex128])
assert_type(logsumexp(_py_c_1d, return_sign=True), tuple[np.float64, np.complex128])
assert_type(logsumexp(_f16_0d, return_sign=True), tuple[np.float16, np.float16])
assert_type(logsumexp(_f16_1d, return_sign=True), tuple[np.float16, np.float16])
assert_type(logsumexp(_c64_0d, return_sign=True), tuple[np.float32, np.complex64])
assert_type(logsumexp(_c64_1d, return_sign=True), tuple[np.float32, np.complex64])

assert_type(logsumexp(_py_f_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(logsumexp(_py_f_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(logsumexp(_py_c_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(logsumexp(_py_c_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(logsumexp(_f16_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float16], onp.ArrayND[np.float16]])
assert_type(logsumexp(_f16_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float16], onp.ArrayND[np.float16]])
assert_type(logsumexp(_c64_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(logsumexp(_c64_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])

assert_type(logsumexp(_py_f_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64] | Any])
assert_type(logsumexp(_py_f_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64] | Any])
assert_type(logsumexp(_py_c_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.complex128] | Any])
assert_type(logsumexp(_py_c_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.complex128] | Any])
assert_type(logsumexp(_f16_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float16] | Any, onp.ArrayND[np.float16] | Any])
assert_type(logsumexp(_f16_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float16] | Any, onp.ArrayND[np.float16] | Any])
assert_type(logsumexp(_c64_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float32] | Any, onp.ArrayND[np.complex64] | Any])
assert_type(logsumexp(_c64_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float32] | Any, onp.ArrayND[np.complex64] | Any])

assert_type(logsumexp(_f16_1d, b=_py_f_1d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(logsumexp(_f16_0d, b=_f32_0d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(logsumexp(_f16_1d, b=_f16_1d), np.float16)
assert_type(logsumexp(_f16_1d, b=_f32_1d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(logsumexp(_f64_1d, b=_f32_1d), np.float64)
assert_type(logsumexp(_c64_1d, b=_c64_1d), np.complex64)
assert_type(logsumexp(_c64_0d, b=_c128_0d), onp.ArrayND[np.complex128 | Any] | Any)
assert_type(logsumexp(_c64_1d, b=_c128_1d), onp.ArrayND[np.complex128 | Any] | Any)
assert_type(logsumexp(_f16_1d, b=_f16_1d, return_sign=True), tuple[np.float16, np.float16])
assert_type(logsumexp(_f16_1d, b=_bool_1d, return_sign=True), tuple[np.float16, np.float16])
assert_type(
    logsumexp(_f16_1d, b=_py_f_1d, return_sign=True),
    tuple[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.float64 | Any] | Any],
)
assert_type(
    logsumexp(_f16_1d, b=[1.0, -1.0], return_sign=True),
    tuple[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.float64 | Any] | Any],
)

assert_type(logsumexp(xp.ones(3)), Array)
assert_type(logsumexp(xp.ones(3), axis=0, b=xp.ones(3), keepdims=True), Array)
assert_type(logsumexp(xp.ones(3), b=2.0, return_sign=True), tuple[Array, Array])
assert_type(logsumexp(_c160_0d, return_sign=True), tuple[np.longdouble, np.clongdouble])
assert_type(logsumexp(_c160_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.longdouble], onp.ArrayND[np.clongdouble]])
assert_type(
    logsumexp(_c160_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.longdouble] | Any, onp.ArrayND[np.clongdouble] | Any]
)
assert_type(
    logsumexp(_c160_0d, b=_c160_1d, return_sign=True),
    tuple[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.complex128 | Any] | Any],
)

# softmax

assert_type(softmax(_py_f_0d), np.float64)
assert_type(softmax(_py_c_0d), np.complex128)
assert_type(softmax(_f16_0d), np.float16)
assert_type(softmax(_c64_0d), np.complex64)

assert_type(softmax(_py_f_1d), onp.ArrayND[np.float64])
assert_type(softmax(_py_c_1d), onp.ArrayND[np.complex128])
assert_type(softmax(_f16_1d), np.ndarray[tuple[int], np.dtype[np.float16]])
assert_type(softmax(_c64_1d), np.ndarray[tuple[int], np.dtype[np.complex64]])

assert_type(softmax(xp.ones(3)), Array)
assert_type(softmax(_f32_can), onp.ArrayND[np.float32])

# log_softmax

assert_type(log_softmax(_py_f_0d), np.float64)
assert_type(log_softmax(_py_c_0d), np.complex128)
assert_type(log_softmax(_f16_0d), np.float16)
assert_type(log_softmax(_c64_0d), np.complex64)

assert_type(log_softmax(_py_f_1d), onp.ArrayND[np.float64])
assert_type(log_softmax(_py_c_1d), onp.ArrayND[np.complex128])
assert_type(log_softmax(_f16_1d), np.ndarray[tuple[int], np.dtype[np.float16]])
assert_type(log_softmax(_c64_1d), np.ndarray[tuple[int], np.dtype[np.complex64]])

assert_type(log_softmax(xp.ones(3)), Array)
assert_type(log_softmax(_f32_can), onp.ArrayND[np.float32])
