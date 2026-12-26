from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.interpolate import (
    BarycentricInterpolator,
    KroghInterpolator,
    approximate_taylor_polynomial,  # pyrefly:ignore[deprecated]
    barycentric_interpolate,
    krogh_interpolate,
)

_py_int_1d: list[float]
_py_int_2d: list[list[float]]
_py_float_1d: list[float]
_py_mixed_1d: tuple[int, float, int]
_py_float_2d: list[list[float]]
_py_complex_1d: list[complex]
_py_complex_2d: list[list[complex]]

_i64: np.int64
_i32_1d: onp.Array1D[np.int32]
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]

###
# KroghInterpolator

assert_type(KroghInterpolator(_py_int_1d, _py_float_2d), KroghInterpolator[np.float64, np.float64])
assert_type(KroghInterpolator(_py_int_1d, _py_complex_2d), KroghInterpolator[np.complex128, np.float64])
assert_type(KroghInterpolator(_py_int_1d, _f32_2d), KroghInterpolator[np.float64, np.float64])
assert_type(KroghInterpolator(_py_int_1d, _c64_2d), KroghInterpolator[np.complex128, np.float64])
assert_type(KroghInterpolator(_py_float_1d, _py_float_2d), KroghInterpolator[np.float64, np.float64])
assert_type(KroghInterpolator(_py_float_1d, _py_complex_2d), KroghInterpolator[np.complex128, np.float64])
assert_type(KroghInterpolator(_py_float_1d, _f32_2d), KroghInterpolator[np.float64, np.float64])
assert_type(KroghInterpolator(_py_float_1d, _c64_2d), KroghInterpolator[np.complex128, np.float64])
assert_type(KroghInterpolator(_i32_1d, _py_float_2d), KroghInterpolator[np.float64, np.int32])
assert_type(KroghInterpolator(_i32_1d, _py_complex_2d), KroghInterpolator[np.complex128, np.int32])
assert_type(KroghInterpolator(_i32_1d, _f32_2d), KroghInterpolator[np.float64, np.int32])
assert_type(KroghInterpolator(_i32_1d, _c64_2d), KroghInterpolator[np.complex128, np.int32])
assert_type(KroghInterpolator(_py_mixed_1d, _py_float_2d), KroghInterpolator[np.float64, np.float64])
assert_type(KroghInterpolator(_py_mixed_1d, _py_complex_2d), KroghInterpolator[np.complex128, np.float64])

assert_type(KroghInterpolator(_f64_1d, _f64_2d, _i64), KroghInterpolator[np.float64, np.float64])

_krogh_f_f32: KroghInterpolator[np.float64, np.float32]
_krogh_c_f32: KroghInterpolator[np.complex128, np.float32]

assert_type(_krogh_f_f32(0), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_krogh_c_f32(0), np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])

assert_type(_krogh_f_f32.derivative(0), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_krogh_c_f32.derivative(0), np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])

assert_type(_krogh_f_f32.derivatives(0), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_krogh_c_f32.derivatives(0), np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])

###
# BarycentricInterpolator

assert_type(BarycentricInterpolator(_py_int_1d, _py_float_2d), BarycentricInterpolator[np.float64])
assert_type(BarycentricInterpolator(_py_int_1d, _py_complex_2d), BarycentricInterpolator[np.complex128])
assert_type(BarycentricInterpolator(_py_int_1d, _f32_2d), BarycentricInterpolator[np.float64])
assert_type(BarycentricInterpolator(_py_int_1d, _c64_2d), BarycentricInterpolator[np.complex128])
assert_type(BarycentricInterpolator(_py_float_1d, _py_float_2d), BarycentricInterpolator[np.float64])
assert_type(BarycentricInterpolator(_py_float_1d, _py_complex_2d), BarycentricInterpolator[np.complex128])
assert_type(BarycentricInterpolator(_py_float_1d, _f32_2d), BarycentricInterpolator[np.float64])
assert_type(BarycentricInterpolator(_py_float_1d, _c64_2d), BarycentricInterpolator[np.complex128])
assert_type(BarycentricInterpolator(_i32_1d, _py_float_2d), BarycentricInterpolator[np.float64])
assert_type(BarycentricInterpolator(_i32_1d, _py_complex_2d), BarycentricInterpolator[np.complex128])
assert_type(BarycentricInterpolator(_i32_1d, _f32_2d), BarycentricInterpolator[np.float64])
assert_type(BarycentricInterpolator(_i32_1d, _c64_2d), BarycentricInterpolator[np.complex128])
assert_type(BarycentricInterpolator(_f64_1d), BarycentricInterpolator[Any])
assert_type(BarycentricInterpolator(_f64_1d, _f64_1d, wi=_i32_1d), BarycentricInterpolator[np.float64])
assert_type(BarycentricInterpolator(_f64_1d, _f64_2d, _i64), BarycentricInterpolator[np.float64])
assert_type(
    BarycentricInterpolator(_py_float_1d, _py_float_2d, random_state=0),  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    BarycentricInterpolator[Any],
)

_bary_f_f32: BarycentricInterpolator[np.float64]
_bary_c_f32: BarycentricInterpolator[np.complex128]
_bary: BarycentricInterpolator

assert_type(_bary_f_f32(0), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_bary_c_f32(0), np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])

assert_type(_bary_f_f32.derivative(0), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_bary_c_f32.derivative(0), np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])

assert_type(_bary_f_f32.derivatives(0), np.ndarray[tuple[Any, ...], np.dtype[np.float64]])
assert_type(_bary_c_f32.derivatives(0), np.ndarray[tuple[Any, ...], np.dtype[np.complex128]])

assert_type(_bary_f_f32.wi, onp.Array1D[np.float64 | Any])

assert_type(BarycentricInterpolator(_py_float_1d).set_yi(_py_float_1d), None)
assert_type(BarycentricInterpolator(_py_float_1d).set_yi(_py_complex_1d), None)
assert_type(_bary.set_yi(_py_float_1d), None)
assert_type(_bary.set_yi(_c128_2d), None)
assert_type(_bary.add_xi(_py_float_1d, _py_float_1d), None)
assert_type(_bary_f_f32.set_yi(None), None)
assert_type(_bary_c_f32.set_yi(None), None)
assert_type(_bary_f_f32.add_xi(_py_float_1d, _py_float_1d), None)
assert_type(_bary_c_f32.add_xi(_py_float_1d, _py_complex_1d), None)

###
# krogh_interpolate

assert_type(krogh_interpolate(_py_float_1d, _py_float_2d, 0.0), onp.ArrayND[np.float64])
assert_type(krogh_interpolate(_py_float_1d, _f32_2d, _f64_1d, der=1, axis=1), onp.ArrayND[np.float64])
assert_type(krogh_interpolate(_py_float_1d, _f64_2d, _f64_1d, der=_i64, axis=_i64), onp.ArrayND[np.float64])
assert_type(krogh_interpolate(_py_float_1d, _py_complex_2d, 0.0), onp.ArrayND[np.complex128])
assert_type(krogh_interpolate(_py_float_1d, _c64_2d, 0.0, der=[0, 1]), onp.ArrayND[np.complex128])
assert_type(krogh_interpolate(_py_float_1d, _py_float_1d, _py_float_2d), onp.ArrayND[np.float64])

###
# barycentric_interpolate

assert_type(barycentric_interpolate(_py_float_1d, _py_float_2d, 0.0), onp.ArrayND[np.float64])
assert_type(barycentric_interpolate(_py_float_1d, _f32_2d, _f64_2d, 1, der=1), onp.ArrayND[np.float64])
assert_type(barycentric_interpolate(_py_float_1d, _f64_2d, _f64_1d, _i64, der=_i64), onp.ArrayND[np.float64])
assert_type(barycentric_interpolate(_py_float_1d, _py_complex_2d, 0.0), onp.ArrayND[np.complex128])
assert_type(barycentric_interpolate(_py_float_1d, _c128_2d, 0.0, rng=0), onp.ArrayND[np.complex128])

###
# approximate_taylor_polynomial

assert_type(approximate_taylor_polynomial(np.sin, 0.0, 3, 1.0), np.poly1d)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
