from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.special import log_softmax, logsumexp, softmax

py_f_0d: float
py_c_0d: complex
py_f_1d: list[float]
py_if_1d: list[int | float]
py_c_1d: list[complex]

b1_1d: onp.Array1D[np.bool]
f16_0d: np.float16
f16_1d: np.ndarray[tuple[int], np.dtype[np.float16]]
_f32_0d: np.float32
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
c64_0d: np.complex64
c64_1d: np.ndarray[tuple[int], np.dtype[np.complex64]]
_c128_0d: np.complex128
_c128_1d: onp.Array1D[np.complex128]

###
# logsumexp

assert_type(logsumexp(py_f_0d), np.float64)
assert_type(logsumexp(py_f_1d), np.float64)
assert_type(logsumexp(py_if_1d), np.float64)
assert_type(logsumexp(py_c_0d), np.complex128)
assert_type(logsumexp(py_c_1d), np.complex128)
assert_type(logsumexp(f16_0d), np.float16)
assert_type(logsumexp(f16_1d), np.float16)
assert_type(logsumexp(c64_0d), np.complex64)
assert_type(logsumexp(c64_1d), np.complex64)

assert_type(logsumexp(py_f_0d, keepdims=True), onp.ArrayND[np.float64])
assert_type(logsumexp(py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(logsumexp(py_c_0d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(logsumexp(py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(logsumexp(f16_0d, keepdims=True), onp.ArrayND[np.float16])
assert_type(logsumexp(f16_1d, keepdims=True), onp.ArrayND[np.float16])
assert_type(logsumexp(c64_0d, keepdims=True), onp.ArrayND[np.complex64])
assert_type(logsumexp(c64_1d, keepdims=True), onp.ArrayND[np.complex64])

assert_type(logsumexp(py_f_0d, axis=0), onp.ArrayND[np.float64] | Any)
assert_type(logsumexp(py_f_1d, axis=0), onp.ArrayND[np.float64] | Any)
assert_type(logsumexp(py_c_0d, axis=0), onp.ArrayND[np.complex128] | Any)
assert_type(logsumexp(py_c_1d, axis=0), onp.ArrayND[np.complex128] | Any)
assert_type(logsumexp(f16_0d, axis=0), onp.ArrayND[np.float16] | Any)
assert_type(logsumexp(f16_1d, axis=0), onp.ArrayND[np.float16] | Any)
assert_type(logsumexp(c64_0d, axis=0), onp.ArrayND[np.complex64] | Any)
assert_type(logsumexp(c64_1d, axis=0), onp.ArrayND[np.complex64] | Any)

assert_type(logsumexp(py_f_0d, return_sign=True), tuple[np.float64, np.float64])
assert_type(logsumexp(py_f_1d, return_sign=True), tuple[np.float64, np.float64])
assert_type(logsumexp(py_if_1d, return_sign=True), tuple[np.float64, np.float64])
assert_type(logsumexp(py_c_0d, return_sign=True), tuple[np.float64, np.complex128])
assert_type(logsumexp(py_c_1d, return_sign=True), tuple[np.float64, np.complex128])
assert_type(logsumexp(f16_0d, return_sign=True), tuple[np.float16, np.float16])
assert_type(logsumexp(f16_1d, return_sign=True), tuple[np.float16, np.float16])
assert_type(logsumexp(c64_0d, return_sign=True), tuple[np.float32, np.complex64])
assert_type(logsumexp(c64_1d, return_sign=True), tuple[np.float32, np.complex64])

assert_type(logsumexp(py_f_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(logsumexp(py_f_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(logsumexp(py_c_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(logsumexp(py_c_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(logsumexp(f16_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float16], onp.ArrayND[np.float16]])
assert_type(logsumexp(f16_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float16], onp.ArrayND[np.float16]])
assert_type(logsumexp(c64_0d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(logsumexp(c64_1d, keepdims=True, return_sign=True), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])

assert_type(logsumexp(py_f_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64] | Any])
assert_type(logsumexp(py_f_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64] | Any])
assert_type(logsumexp(py_c_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.complex128] | Any])
assert_type(logsumexp(py_c_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.complex128] | Any])
assert_type(logsumexp(f16_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float16] | Any, onp.ArrayND[np.float16] | Any])
assert_type(logsumexp(f16_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float16] | Any, onp.ArrayND[np.float16] | Any])
assert_type(logsumexp(c64_0d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float32] | Any, onp.ArrayND[np.complex64] | Any])
assert_type(logsumexp(c64_1d, axis=0, return_sign=True), tuple[onp.ArrayND[np.float32] | Any, onp.ArrayND[np.complex64] | Any])

assert_type(logsumexp(f16_1d, b=py_f_1d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(logsumexp(f16_0d, b=_f32_0d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(logsumexp(f16_1d, b=f16_1d), np.float16)
assert_type(logsumexp(f16_1d, b=_f32_1d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(logsumexp(_f64_1d, b=_f32_1d), np.float64)
assert_type(logsumexp(c64_1d, b=c64_1d), np.complex64)
assert_type(logsumexp(c64_0d, b=_c128_0d), onp.ArrayND[np.complex128 | Any] | Any)
assert_type(logsumexp(c64_1d, b=_c128_1d), onp.ArrayND[np.complex128 | Any] | Any)
assert_type(logsumexp(f16_1d, b=f16_1d, return_sign=True), tuple[np.float16, np.float16])
assert_type(logsumexp(f16_1d, b=b1_1d, return_sign=True), tuple[np.float16, np.float16])
assert_type(
    logsumexp(f16_1d, b=py_f_1d, return_sign=True),
    tuple[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.float64 | Any] | Any],
)
assert_type(
    logsumexp(f16_1d, b=[1.0, -1.0], return_sign=True),
    tuple[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.float64 | Any] | Any],
)

assert_type(logsumexp(xp.ones(3)), Array)
assert_type(logsumexp(xp.ones(3), axis=0, b=xp.ones(3), keepdims=True), Array)
assert_type(logsumexp(xp.ones(3), b=2.0, return_sign=True), tuple[Array, Array])

# softmax

assert_type(softmax(py_f_0d), np.float64)
assert_type(softmax(py_c_0d), np.complex128)
assert_type(softmax(f16_0d), np.float16)
assert_type(softmax(c64_0d), np.complex64)

assert_type(softmax(py_f_1d), onp.ArrayND[np.float64])
assert_type(softmax(py_c_1d), onp.ArrayND[np.complex128])
assert_type(softmax(f16_1d), np.ndarray[tuple[int], np.dtype[np.float16]])
assert_type(softmax(c64_1d), np.ndarray[tuple[int], np.dtype[np.complex64]])

assert_type(softmax(xp.ones(3)), Array)

# log_softmax

assert_type(log_softmax(py_f_0d), np.float64)
assert_type(log_softmax(py_c_0d), np.complex128)
assert_type(log_softmax(f16_0d), np.float16)
assert_type(log_softmax(c64_0d), np.complex64)

assert_type(log_softmax(py_f_1d), onp.ArrayND[np.float64])
assert_type(log_softmax(py_c_1d), onp.ArrayND[np.complex128])
assert_type(log_softmax(f16_1d), np.ndarray[tuple[int], np.dtype[np.float16]])
assert_type(log_softmax(c64_1d), np.ndarray[tuple[int], np.dtype[np.complex64]])

assert_type(log_softmax(xp.ones(3)), Array)
