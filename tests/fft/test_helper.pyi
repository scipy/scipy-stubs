from typing import assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.fft import fftfreq, fftshift, ifftshift, next_fast_len, prev_fast_len, rfftfreq

###

_py_i_1d: list[int] = ...
_py_b_1d: list[bool] = ...
_py_f_1d: list[float] = ...
_py_c_1d: list[complex] = ...

_i64: np.int64
_f32: np.float32

_i64_1d: onp.Array1D[np.int64]
_i64_nd: onp.ArrayND[np.int64]
_bool_nd: onp.ArrayND[np.bool]
_f16_nd: onp.ArrayND[np.float16]
_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_c64_nd: onp.ArrayND[np.complex64]
_c128_nd: onp.ArrayND[np.complex128]
_arr_f32_2d: np.ndarray[tuple[int, int], np.dtype[np.float32]]
_arr_c64_3d: np.ndarray[tuple[int, int, int], np.dtype[np.complex64]]

###

# next_fast_len (same as prev_fast_len)
assert_type(next_fast_len(42), int)
assert_type(next_fast_len(42, True), int)
assert_type(next_fast_len(target=42, real=True), int)
# prev_fast_len (same as next_fast_len)
assert_type(prev_fast_len(42), int)
assert_type(prev_fast_len(42, True), int)
assert_type(prev_fast_len(target=42, real=True), int)

# fftfreq (same as rfftfreq)
assert_type(fftfreq(8), onp.Array1D[np.float64])
assert_type(fftfreq(8, 2.0), onp.Array1D[np.float64])
assert_type(fftfreq(8, d=2.0), onp.Array1D[np.float64])
assert_type(fftfreq(8, 1j), onp.Array1D[np.complex128])
assert_type(fftfreq(_i64, _f32, xp=xp), Array)
# rfftfreq (same as fftfreq)
assert_type(rfftfreq(8), onp.Array1D[np.float64])
assert_type(rfftfreq(8, 2.0), onp.Array1D[np.float64])
assert_type(rfftfreq(8, d=2.0), onp.Array1D[np.float64])
assert_type(rfftfreq(8, 1j), onp.Array1D[np.complex128])
assert_type(rfftfreq(_i64, _f32, xp=xp), Array)

# fftshift (same as ifftshift)
assert_type(fftshift(_py_b_1d), onp.ArrayND[np.bool])
assert_type(fftshift(_py_i_1d), onp.ArrayND[np.int64])
assert_type(fftshift(_py_f_1d), onp.ArrayND[np.float64])
assert_type(fftshift(_py_c_1d), onp.ArrayND[np.complex128])
assert_type(fftshift(_bool_nd), onp.ArrayND[np.bool])
assert_type(fftshift(_i64_nd), onp.ArrayND[np.int64])
assert_type(fftshift(_f16_nd), onp.ArrayND[np.float16])
assert_type(fftshift(_f32_nd), onp.ArrayND[np.float32])
assert_type(fftshift(_f64_nd), onp.ArrayND[np.float64])
assert_type(fftshift(_c64_nd), onp.ArrayND[np.complex64])
assert_type(fftshift(_c128_nd), onp.ArrayND[np.complex128])
assert_type(fftshift(_arr_f32_2d), np.ndarray[tuple[int, int], np.dtype[np.float32]])
assert_type(fftshift(_arr_c64_3d), np.ndarray[tuple[int, int, int], np.dtype[np.complex64]])
assert_type(fftshift(xp.ones(3)), Array)
assert_type(fftshift(_f64_nd, axes=_i64_1d), onp.ArrayND[np.float64])
# ifftshift (same as fftshift)
assert_type(ifftshift(_py_b_1d), onp.ArrayND[np.bool])
assert_type(ifftshift(_py_i_1d), onp.ArrayND[np.int64])
assert_type(ifftshift(_py_f_1d), onp.ArrayND[np.float64])
assert_type(ifftshift(_py_c_1d), onp.ArrayND[np.complex128])
assert_type(ifftshift(_bool_nd), onp.ArrayND[np.bool])
assert_type(ifftshift(_i64_nd), onp.ArrayND[np.int64])
assert_type(ifftshift(_f16_nd), onp.ArrayND[np.float16])
assert_type(ifftshift(_f32_nd), onp.ArrayND[np.float32])
assert_type(ifftshift(_f64_nd), onp.ArrayND[np.float64])
assert_type(ifftshift(_c64_nd), onp.ArrayND[np.complex64])
assert_type(ifftshift(_c128_nd), onp.ArrayND[np.complex128])
assert_type(ifftshift(_arr_f32_2d), np.ndarray[tuple[int, int], np.dtype[np.float32]])
assert_type(ifftshift(_arr_c64_3d), np.ndarray[tuple[int, int, int], np.dtype[np.complex64]])
assert_type(ifftshift(xp.ones(3)), Array)
