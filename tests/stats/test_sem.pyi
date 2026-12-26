# type-tests for `sem` from `stats/_stats_py.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import sem

py_i_1d: list[int]
py_i_2d: list[list[int]]

py_f_1d: list[float]
py_f_2d: list[list[float]]

bool_1d: onp.Array1D[np.bool]
bool_2d: onp.Array2D[np.bool]

i16_1d: onp.Array1D[np.int16]
i16_2d: onp.Array2D[np.int16]

f32_1d: onp.Array1D[np.float32]
f32_2d: onp.Array2D[np.float32]
f32_nd: onp.ArrayND[np.float32]

f64_1d: onp.Array1D[np.float64]
f64_2d: onp.Array2D[np.float64]
f64_nd: onp.ArrayND[np.float64]

c64_1d: onp.Array1D[np.complex64]
c64_2d: onp.Array2D[np.complex64]

c128_1d: onp.Array1D[np.complex128]
c128_2d: onp.Array2D[np.complex128]

###

assert_type(sem(py_i_1d), np.float64)
assert_type(sem(py_f_1d), np.float64)
assert_type(sem(bool_1d), np.float64)
assert_type(sem(i16_1d), np.float64)
assert_type(sem(f32_1d), np.float32)
assert_type(sem(f64_1d), np.float64)
assert_type(sem(c64_1d), np.float32)
assert_type(sem(c128_1d), np.float64)

assert_type(sem(py_i_2d), onp.ArrayND[np.float64])
assert_type(sem(py_f_2d), onp.ArrayND[np.float64])
assert_type(sem(bool_2d), onp.ArrayND[np.float64])
assert_type(sem(i16_2d), onp.ArrayND[np.float64])
assert_type(sem(f32_2d), onp.ArrayND[np.float32])
assert_type(sem(f64_2d), onp.ArrayND[np.float64])
assert_type(sem(c64_2d), onp.ArrayND[np.float32])
assert_type(sem(c128_2d), onp.ArrayND[np.float64])
assert_type(sem(f64_2d, axis=(0, 1)), onp.ArrayND[np.float64 | Any] | Any)

assert_type(sem(f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(sem(f64_nd, axis=1), onp.ArrayND[np.float64])  # pyrefly:ignore[assert-type]
assert_type(sem(f64_nd, axis=None), np.float64)
assert_type(sem(f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]

assert_type(sem(py_i_1d, axis=None), np.float64)
assert_type(sem(py_f_1d, axis=None), np.float64)
assert_type(sem(bool_1d, axis=None), np.float64)
assert_type(sem(i16_1d, axis=None), np.float64)
assert_type(sem(f32_1d, axis=None), np.float32)
assert_type(sem(f64_1d, axis=None), np.float64)
assert_type(sem(c64_1d, axis=None), np.float32)
assert_type(sem(c128_1d, axis=None), np.float64)

assert_type(sem(py_i_2d, axis=None), np.float64)
assert_type(sem(py_f_2d, axis=None), np.float64)
assert_type(sem(bool_2d, axis=None), np.float64)
assert_type(sem(i16_2d, axis=None), np.float64)
assert_type(sem(f32_2d, axis=None), np.float32)
assert_type(sem(f64_2d, axis=None), np.float64)
assert_type(sem(c64_2d, axis=None), np.float32)
assert_type(sem(c128_2d, axis=None), np.float64)

assert_type(sem(py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(bool_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(i16_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(f32_1d, keepdims=True), onp.ArrayND[np.float32])
assert_type(sem(f64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(c64_1d, keepdims=True), onp.ArrayND[np.float32])
assert_type(sem(c128_1d, keepdims=True), onp.ArrayND[np.float64])

assert_type(sem(py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(bool_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(i16_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(f32_2d, keepdims=True), onp.ArrayND[np.float32])
assert_type(sem(f64_2d, axis=(0, 1), keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(c64_2d, keepdims=True), onp.ArrayND[np.float32])
assert_type(sem(c128_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(sem(xp.ones(3)), Array)
