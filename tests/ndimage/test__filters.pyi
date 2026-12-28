# type-tests for `ndimage/_filters.pyi`

import ctypes as ct
from typing import Any, assert_type
from typing_extensions import CapsuleType

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy import LowLevelCallable
from scipy.ndimage import (
    convolve,
    convolve1d,
    correlate,
    correlate1d,
    gaussian_filter,
    gaussian_filter1d,
    gaussian_gradient_magnitude,
    gaussian_laplace,
    generic_filter,
    generic_filter1d,
    generic_gradient_magnitude,
    generic_laplace,
    laplace,
    maximum_filter,
    maximum_filter1d,
    median_filter,
    minimum_filter,
    minimum_filter1d,
    percentile_filter,
    prewitt,
    rank_filter,
    sobel,
    uniform_filter,
    uniform_filter1d,
    vectorized_filter,
)

###
# Test variables

# typed numpy arrays - CanArray[_ShapeT, _DTypeT] -> shape+dtype are preserved
_u8_2d: onp.Array2D[np.uint8]
_i32_2d: onp.Array2D[np.int32]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_c128_nd: onp.ArrayND[np.complex128]
_axes: tuple[int]
_axes_list: list[int]
_i64: np.int64
_i64_1d: onp.Array1D[np.int64]

# weights for convolve/correlate
_weights_1d: onp.Array1D[np.float64]
_weights_nd: onp.ArrayND[np.float64]
_c128_1d: onp.Array1D[np.complex128]
_origin: tuple[int, int]
_dtype: str

# low-level callback with `user_data`
_llc: LowLevelCallable[CapsuleType, ct.c_void_p]

# plain-Python sequences -> the JustInt / JustFloat64 / JustComplex128 overloads
_py_i_2d: list[list[int]]
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

###
# correlate1d

# CanArray[ShapeT, DTypeT] overload: shape AND dtype are preserved
assert_type(correlate1d(_f64_2d, _weights_1d), onp.Array2D[np.float64])
assert_type(correlate1d(_f32_2d, _weights_1d), onp.Array2D[np.float32])
assert_type(correlate1d(_i32_2d, _weights_1d), onp.Array2D[np.int32])

# plain-Python list inputs
assert_type(correlate1d(_py_i_2d, _weights_1d), onp.ArrayND[np.intp])
assert_type(correlate1d(_py_f_2d, _weights_1d), onp.ArrayND[np.float64])
assert_type(correlate1d(_py_c_2d, _weights_1d), onp.ArrayND[np.complex128])

# ArrayND: shape loosens to tuple[int, ...]
assert_type(correlate1d(_f64_nd, _weights_1d), onp.ArrayND[np.float64])
assert_type(correlate1d(_c128_nd, _weights_1d), onp.ArrayND[np.complex128])
assert_type(correlate1d(_i32_2d, _weights_1d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(correlate1d(_f64_nd, _c128_1d), onp.ArrayND[Any])
assert_type(correlate1d(_f64_2d, _weights_1d, axis=_i64, origin=_i64), onp.Array2D[np.float64])
assert_type(correlate1d(xp.eye(3), xp.ones(3)), Array)

###
# correlate

assert_type(correlate(_f64_2d, _weights_nd, origin=_origin), onp.Array2D[np.float64])
assert_type(correlate(_f32_2d, _weights_nd, axes=_axes), onp.Array2D[np.float32])
assert_type(correlate(_py_i_2d, _weights_nd, origin=_origin), onp.ArrayND[np.intp])
assert_type(correlate(_py_f_2d, _weights_nd, origin=_origin), onp.ArrayND[np.float64])
assert_type(correlate(_py_c_2d, _weights_nd, origin=_origin), onp.ArrayND[np.complex128])
assert_type(correlate(_f64_nd, _weights_nd), onp.ArrayND[np.float64])
assert_type(correlate(_c128_nd, _weights_nd), onp.ArrayND[np.complex128])
assert_type(correlate(_f64_nd, _weights_nd, output=np.float32, origin=_origin), onp.ArrayND[np.float32])
assert_type(correlate(_f64_nd, _c128_nd, output=_dtype, origin=_origin), onp.ArrayND[Any])
assert_type(correlate(_i32_2d, _weights_nd, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(correlate(_f64_2d, _weights_nd, origin=_i64_1d), onp.Array2D[np.float64])
assert_type(correlate(xp.eye(3), xp.eye(3)), Array)

###
# convolve1d

assert_type(convolve1d(_f64_2d, _weights_1d), onp.Array2D[np.float64])
assert_type(convolve1d(_f32_2d, _weights_1d), onp.Array2D[np.float32])
assert_type(convolve1d(_py_i_2d, _weights_1d), onp.ArrayND[np.intp])
assert_type(convolve1d(_py_f_2d, _weights_1d), onp.ArrayND[np.float64])
assert_type(convolve1d(_py_c_2d, _weights_1d), onp.ArrayND[np.complex128])
assert_type(convolve1d(_f64_nd, _weights_1d), onp.ArrayND[np.float64])
assert_type(convolve1d(_c128_nd, _weights_1d), onp.ArrayND[np.complex128])
assert_type(convolve1d(_i32_2d, _weights_1d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(convolve1d(_f64_nd, _c128_1d), onp.ArrayND[Any])
assert_type(convolve1d(xp.eye(3), xp.ones(3)), Array)

###
# convolve

assert_type(convolve(_f64_2d, _weights_nd), onp.Array2D[np.float64])
assert_type(convolve(_f32_2d, _weights_nd, axes=_axes), onp.Array2D[np.float32])
assert_type(convolve(_py_i_2d, _weights_nd), onp.ArrayND[np.intp])
assert_type(convolve(_py_f_2d, _weights_nd), onp.ArrayND[np.float64])
assert_type(convolve(_py_c_2d, _weights_nd), onp.ArrayND[np.complex128])
assert_type(convolve(_f64_nd, _weights_nd), onp.ArrayND[np.float64])
assert_type(convolve(_c128_nd, _weights_nd), onp.ArrayND[np.complex128])
assert_type(convolve(_f64_2d, _weights_nd, origin=(0, 1)), onp.Array2D[np.float64])
assert_type(convolve(_py_i_2d, _weights_nd, origin=(0, 1)), onp.ArrayND[np.intp])
assert_type(convolve(_py_f_2d, _weights_nd, origin=(0, 1)), onp.ArrayND[np.float64])
assert_type(convolve(_py_c_2d, _weights_nd, origin=(0, 1)), onp.ArrayND[np.complex128])
assert_type(convolve(_f64_nd, _weights_nd, output=np.float32, origin=(0, 1)), onp.ArrayND[np.float32])
assert_type(convolve(_f64_nd, _c128_nd, output="f4", origin=(0, 1)), onp.ArrayND[Any])
assert_type(convolve(_i32_2d, _weights_nd, output=_f64_2d), onp.ArrayND[np.float64])
convolve(_f64_2d, _weights_nd, mode=["reflect", "wrap"])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(convolve(xp.eye(3), xp.eye(3)), Array)

###
# prewitt

assert_type(prewitt(_f64_2d), onp.Array2D[np.float64])
assert_type(prewitt(_f32_2d), onp.Array2D[np.float32])
assert_type(prewitt(_py_i_2d), onp.ArrayND[np.intp])
assert_type(prewitt(_py_f_2d), onp.ArrayND[np.float64])
assert_type(prewitt(_py_c_2d), onp.ArrayND[np.complex128])
assert_type(prewitt(_f64_nd), onp.ArrayND[np.float64])
assert_type(prewitt(_c128_nd), onp.ArrayND[np.complex128])
assert_type(prewitt(_i32_2d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(prewitt(xp.eye(3)), Array)

###
# sobel

assert_type(sobel(_f64_2d), onp.Array2D[np.float64])
assert_type(sobel(_f32_2d), onp.Array2D[np.float32])
assert_type(sobel(_py_i_2d), onp.ArrayND[np.intp])
assert_type(sobel(_py_f_2d), onp.ArrayND[np.float64])
assert_type(sobel(_py_c_2d), onp.ArrayND[np.complex128])
assert_type(sobel(_f64_nd), onp.ArrayND[np.float64])
assert_type(sobel(_c128_nd), onp.ArrayND[np.complex128])
assert_type(sobel(_i32_2d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(sobel(_f64_2d, axis=_i64), onp.Array2D[np.float64])
assert_type(sobel(xp.eye(3)), Array)

###
# laplace

assert_type(laplace(_f64_2d), onp.Array2D[np.float64])
assert_type(laplace(_f32_2d, axes=_axes), onp.Array2D[np.float32])
assert_type(laplace(_py_i_2d), onp.ArrayND[np.intp])
assert_type(laplace(_py_f_2d), onp.ArrayND[np.float64])
assert_type(laplace(_py_c_2d), onp.ArrayND[np.complex128])
assert_type(laplace(_f64_nd), onp.ArrayND[np.float64])
assert_type(laplace(_c128_nd), onp.ArrayND[np.complex128])
assert_type(laplace(_i32_2d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(laplace(_f64_nd, axes=1), onp.ArrayND[np.float64])
assert_type(laplace(xp.eye(3)), Array)

###
# gaussian_laplace

assert_type(gaussian_laplace(_f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_laplace(_f64_2d, sigma=1, radius=None), onp.Array2D[np.float64])
assert_type(gaussian_laplace(_f32_2d, sigma=1, axes=_axes), onp.Array2D[np.float32])
assert_type(gaussian_laplace(_py_i_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_laplace(_py_f_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_laplace(_py_c_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_laplace(_f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_laplace(_c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_laplace(_i32_2d, sigma=1, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_laplace(xp.eye(3), 1.0), Array)

###
# gaussian_gradient_magnitude

assert_type(gaussian_gradient_magnitude(_f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_gradient_magnitude(_f64_2d, sigma=1, radius=None), onp.Array2D[np.float64])
assert_type(gaussian_gradient_magnitude(_f32_2d, sigma=1, axes=_axes), onp.Array2D[np.float32])
assert_type(gaussian_gradient_magnitude(_py_i_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_gradient_magnitude(_py_f_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_gradient_magnitude(_py_c_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_gradient_magnitude(_f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_gradient_magnitude(_c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_gradient_magnitude(_i32_2d, sigma=1, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_gradient_magnitude(xp.eye(3), 1.0), Array)

###
# gaussian_filter1d

assert_type(gaussian_filter1d(_f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_filter1d(_f32_2d, sigma=1), onp.Array2D[np.float32])
assert_type(gaussian_filter1d(_py_i_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_filter1d(_py_f_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter1d(_py_c_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter1d(_f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter1d(_c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter1d(_i32_2d, sigma=1, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_filter1d(_f64_2d, 1, _i64, _i64, truncate=_i64, radius=_i64), onp.Array2D[np.float64])
assert_type(gaussian_filter1d(xp.eye(3), 1.0), Array)

###
# gaussian_filter

assert_type(gaussian_filter(_f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_filter(_f32_2d, sigma=1), onp.Array2D[np.float32])
assert_type(gaussian_filter(_py_i_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_filter(_py_f_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter(_py_c_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter(_f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter(_c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter(_i32_2d, sigma=1, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_filter(_f64_2d, sigma=1, radius=_i64_1d), onp.Array2D[np.float64])
assert_type(gaussian_filter(xp.eye(3), 1.0), Array)

###
# uniform_filter1d

assert_type(uniform_filter1d(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(uniform_filter1d(_f32_2d, size=3), onp.Array2D[np.float32])
assert_type(uniform_filter1d(_py_i_2d, size=3), onp.ArrayND[np.intp])
assert_type(uniform_filter1d(_py_f_2d, size=3), onp.ArrayND[np.float64])
assert_type(uniform_filter1d(_py_c_2d, size=3), onp.ArrayND[np.complex128])
assert_type(uniform_filter1d(_f64_nd, size=3), onp.ArrayND[np.float64])
assert_type(uniform_filter1d(_c128_nd, size=3), onp.ArrayND[np.complex128])
assert_type(uniform_filter1d(_i32_2d, size=3, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(uniform_filter1d(_f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(uniform_filter1d(xp.eye(3), 2), Array)

###
# uniform_filter

assert_type(uniform_filter(_f64_2d), onp.Array2D[np.float64])
assert_type(uniform_filter(_f32_2d), onp.Array2D[np.float32])
assert_type(uniform_filter(_py_i_2d), onp.ArrayND[np.intp])
assert_type(uniform_filter(_py_f_2d), onp.ArrayND[np.float64])
assert_type(uniform_filter(_py_c_2d), onp.ArrayND[np.complex128])
assert_type(uniform_filter(_f64_nd), onp.ArrayND[np.float64])
assert_type(uniform_filter(_c128_nd), onp.ArrayND[np.complex128])
assert_type(uniform_filter(_i32_2d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(uniform_filter(_f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(uniform_filter(_f64_2d, axes=_axes_list), onp.Array2D[np.float64])
assert_type(uniform_filter(xp.eye(3), 2), Array)

###
# maximum_filter1d

assert_type(maximum_filter1d(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(maximum_filter1d(_f32_2d, size=3), onp.Array2D[np.float32])
assert_type(maximum_filter1d(_py_i_2d, size=3), onp.ArrayND[np.intp])
assert_type(maximum_filter1d(_py_f_2d, size=3), onp.ArrayND[np.float64])
assert_type(maximum_filter1d(_f64_nd, size=3), onp.ArrayND[np.float64])
assert_type(maximum_filter1d(_i32_2d, size=3, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(maximum_filter1d(_f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(maximum_filter1d(xp.eye(3), 2), Array)

###
# maximum_filter

assert_type(maximum_filter(_f64_2d), onp.Array2D[np.float64])
assert_type(maximum_filter(_f32_2d), onp.Array2D[np.float32])
assert_type(maximum_filter(_py_i_2d), onp.ArrayND[np.intp])
assert_type(maximum_filter(_py_f_2d), onp.ArrayND[np.float64])
assert_type(maximum_filter(_f64_nd), onp.ArrayND[np.float64])
assert_type(maximum_filter(_f64_2d, footprint=_f64_2d), onp.Array2D[np.float64])
assert_type(maximum_filter(_i32_2d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(maximum_filter(xp.eye(3), 2), Array)

###
# minimum_filter1d

assert_type(minimum_filter1d(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(minimum_filter1d(_f32_2d, size=3), onp.Array2D[np.float32])
assert_type(minimum_filter1d(_py_i_2d, size=3), onp.ArrayND[np.intp])
assert_type(minimum_filter1d(_py_f_2d, size=3), onp.ArrayND[np.float64])
assert_type(minimum_filter1d(_f64_nd, size=3), onp.ArrayND[np.float64])
assert_type(minimum_filter1d(_i32_2d, size=3, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(minimum_filter1d(_f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(minimum_filter1d(xp.eye(3), 2), Array)

###
# minimum_filter

assert_type(minimum_filter(_f64_2d), onp.Array2D[np.float64])
assert_type(minimum_filter(_f32_2d), onp.Array2D[np.float32])
assert_type(minimum_filter(_py_i_2d), onp.ArrayND[np.intp])
assert_type(minimum_filter(_py_f_2d), onp.ArrayND[np.float64])
assert_type(minimum_filter(_f64_nd), onp.ArrayND[np.float64])
assert_type(minimum_filter(_f64_2d, footprint=_f64_2d), onp.Array2D[np.float64])
assert_type(minimum_filter(_i32_2d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(minimum_filter(xp.eye(3), 2), Array)

###
# median_filter

assert_type(median_filter(_f64_2d), onp.Array2D[np.float64])
assert_type(median_filter(_f32_2d), onp.Array2D[np.float32])
assert_type(median_filter(_py_i_2d), onp.ArrayND[np.intp])
assert_type(median_filter(_py_f_2d), onp.ArrayND[np.float64])
assert_type(median_filter(_f64_nd), onp.ArrayND[np.float64])
assert_type(median_filter(_f64_2d, footprint=_f64_2d), onp.Array2D[np.float64])
assert_type(median_filter(_i32_2d, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(median_filter(_f64_2d, size=_i64_1d), onp.Array2D[np.float64])
median_filter(_c128_nd, size=3)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(median_filter(xp.eye(3), 2), Array)

###
# rank_filter

assert_type(rank_filter(_f64_2d, rank=1, size=3), onp.Array2D[np.float64])
assert_type(rank_filter(_f32_2d, rank=1, size=3), onp.Array2D[np.float32])
assert_type(rank_filter(_py_i_2d, rank=1, size=3), onp.ArrayND[np.intp])
assert_type(rank_filter(_py_f_2d, rank=1, size=3), onp.ArrayND[np.float64])
assert_type(rank_filter(_f64_nd, rank=1, size=3), onp.ArrayND[np.float64])
assert_type(rank_filter(_f64_2d, rank=1, footprint=_f64_2d), onp.Array2D[np.float64])
assert_type(rank_filter(_i32_2d, rank=1, size=3, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(rank_filter(_f64_2d, rank=_i64, size=3), onp.Array2D[np.float64])
assert_type(rank_filter(xp.eye(3), 1, 2), Array)

###
# percentile_filter

assert_type(percentile_filter(_f64_2d, percentile=50, size=3), onp.Array2D[np.float64])
assert_type(percentile_filter(_f32_2d, percentile=50, size=3), onp.Array2D[np.float32])
assert_type(percentile_filter(_py_i_2d, percentile=50, size=3), onp.ArrayND[np.intp])
assert_type(percentile_filter(_py_f_2d, percentile=50, size=3), onp.ArrayND[np.float64])
assert_type(percentile_filter(_f64_nd, percentile=50, size=3), onp.ArrayND[np.float64])
assert_type(percentile_filter(_f64_2d, percentile=50, footprint=_f64_2d), onp.Array2D[np.float64])
assert_type(percentile_filter(_i32_2d, percentile=50, size=3, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(percentile_filter(xp.eye(3), 1, 2), Array)

###
# output=type[ScalarT]: matches ToDType[_ScalarT] -> returned as ArrayND[_ScalarT]

assert_type(gaussian_filter(_f64_nd, sigma=1, output=np.float32), onp.ArrayND[np.float32])
assert_type(uniform_filter(_f64_nd, output=np.float32), onp.ArrayND[np.float32])

###
# Callback-based filters: helper callables

def _deriv(a: np.ndarray[Any, np.dtype[np.float64]], axis: int, output: Any, mode: Any, cval: Any) -> onp.ArrayND[Any]: ...
def _deriv_opt(a: onp.ArrayND[np.float64], axis: int, output: Any, mode: str, cval: float) -> onp.ArrayND[np.float64] | None: ...
def _deriv_args(a: onp.ArrayND[np.float64], axis: int, output: Any, mode: str, cval: float, *args: float) -> None: ...
def _filter1d(iline: onp.Array1D[np.float64], oline: onp.Array1D[np.float64]) -> None: ...
def _filternd(buffer: onp.Array1D[np.float64]) -> float: ...
def _vf_func_nd(arr: onp.ArrayND[np.float64], *, axis: tuple[int, ...]) -> onp.ArrayND[np.float64]: ...
def _vf_func_c128(arr: onp.ArrayND[np.complex128], *, axis: tuple[int, ...]) -> onp.ArrayND[np.complex128]: ...

###
# generic_laplace

assert_type(generic_laplace(_f64_2d, _deriv, axes=_axes), onp.Array2D[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_laplace(_py_f_2d, _deriv), onp.ArrayND[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_laplace(_py_c_2d, _deriv), onp.ArrayND[Any])
assert_subtype[onp.ArrayND[np.float64]](generic_laplace(_i32_2d, _deriv, output=_f64_2d))
assert_subtype[onp.ArrayND[np.float64]](generic_laplace(_f64_nd, _deriv_opt))
assert_subtype[onp.ArrayND[np.float64]](generic_laplace(_f64_nd, _deriv_args, extra_arguments=_py_f_1d))
assert_subtype[onp.Array2D[np.float64]](generic_laplace(_f64_2d, lambda a, axis, output, mode, cval: a))
assert_subtype[Array](generic_laplace(xp.eye(3), _deriv))

###
# generic_gradient_magnitude

assert_type(generic_gradient_magnitude(_f64_2d, _deriv, axes=_axes), onp.Array2D[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_gradient_magnitude(_py_f_2d, _deriv), onp.ArrayND[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_gradient_magnitude(_py_c_2d, _deriv), onp.ArrayND[Any])
assert_subtype[onp.ArrayND[np.float64]](generic_gradient_magnitude(_i32_2d, _deriv, output=_f64_2d))
assert_subtype[onp.ArrayND[np.float64]](generic_gradient_magnitude(_f64_nd, _deriv_opt))
assert_subtype[onp.ArrayND[np.float64]](generic_gradient_magnitude(_f64_nd, _deriv_args, extra_arguments=_py_f_1d))
assert_subtype[onp.Array2D[np.float64]](generic_gradient_magnitude(_f64_2d, lambda a, axis, output, mode, cval: a))
assert_subtype[Array](generic_gradient_magnitude(xp.eye(3), _deriv))

###
# generic_filter1d

assert_type(generic_filter1d(_f64_2d, _filter1d, 3), onp.Array2D[np.float64])
assert_type(generic_filter1d(_py_f_2d, _filter1d, 3), onp.ArrayND[np.float64])
assert_type(generic_filter1d(_f64_nd, _filter1d, 3), onp.ArrayND[np.float64])
assert_type(generic_filter1d(_f64_2d, _llc, 3), onp.Array2D[np.float64])
assert_type(generic_filter1d(_i32_2d, _filter1d, 3, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(generic_filter1d(_f64_2d, lambda iline, oline: None, 3), onp.Array2D[np.float64])
assert_type(generic_filter1d(_f64_2d, _filter1d, _i64), onp.Array2D[np.float64])
assert_type(generic_filter1d(_py_i_2d, _filter1d, 3), onp.ArrayND[np.intp])
assert_type(generic_filter1d(xp.eye(3), _filter1d, 2), Array)

###
# generic_filter

assert_type(generic_filter(_f64_2d, _filternd, size=3), onp.Array2D[np.float64])
assert_type(generic_filter(_py_f_2d, _filternd, size=3), onp.ArrayND[np.float64])
assert_type(generic_filter(_f64_nd, _filternd, size=3), onp.ArrayND[np.float64])
assert_type(generic_filter(_f64_2d, _filternd, footprint=_f64_2d), onp.Array2D[np.float64])
assert_type(generic_filter(_f64_2d, _llc, size=3), onp.Array2D[np.float64])
assert_type(generic_filter(_i32_2d, _filternd, size=3, output=_f64_2d), onp.ArrayND[np.float64])
assert_type(generic_filter(_f64_2d, lambda x: x.max(), size=3), onp.Array2D[np.float64])
assert_type(generic_filter(_py_i_2d, _filternd, size=3), onp.ArrayND[np.intp])
assert_type(generic_filter(xp.eye(3), _filternd, 2), Array)

###
# vectorized_filter

assert_type(vectorized_filter(_f64_2d, _vf_func_nd, size=3, mode="valid", batch_memory=np.inf), onp.ArrayND[np.float64])
assert_type(vectorized_filter(_py_f_2d, _vf_func_nd, size=3), onp.ArrayND[Any])
assert_type(vectorized_filter(_f64_2d, _vf_func_nd, size=3, output=_f32_2d), onp.ArrayND[np.float32])
assert_type(vectorized_filter(_f64_nd, _vf_func_nd, size=3, axes=1), onp.ArrayND[np.float64])
assert_type(vectorized_filter(_c128_1d, _vf_func_c128, size=3, mode="constant", cval=1j), onp.ArrayND[np.complex128])
assert_type(vectorized_filter(_f64_2d, _vf_func_nd, size=[3, 3]), onp.ArrayND[np.float64])
assert_type(vectorized_filter(_f64_2d, _vf_func_nd, size=3, axes=_i64_1d), onp.ArrayND[np.float64])
assert_type(vectorized_filter(_f64_2d, _vf_func_nd, footprint=[[True, False], [False, True]]), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float32]](vectorized_filter(_f32_2d, np.mean, size=3))
assert_type(vectorized_filter(_u8_2d, np.sum, size=3), onp.ArrayND[Any])
assert_type(vectorized_filter(xp.eye(3), xp.mean, size=2), Array)
