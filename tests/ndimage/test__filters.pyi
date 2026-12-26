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
u8_2d: onp.Array2D[np.uint8]
i32_2d: onp.Array2D[np.int32]
f32_2d: onp.Array2D[np.float32]
f64_2d: onp.Array2D[np.float64]
f64_nd: onp.ArrayND[np.float64]
c64_nd: onp.ArrayND[np.complex64]
c128_nd: onp.ArrayND[np.complex128]
_axes: tuple[int]
_axes_list: list[int]
_i64: np.int64
_i64_1d: onp.Array1D[np.int64]

# weights for convolve/correlate
weights_1d: onp.Array1D[np.float64]
weights_nd: onp.ArrayND[np.float64]
_c128_1d: onp.Array1D[np.complex128]
_origin: tuple[int, int]
_dtype: str

# low-level callback with `user_data`
_llc: LowLevelCallable[CapsuleType, ct.c_void_p]

# plain-Python sequences -> the JustInt / JustFloat64 / JustComplex128 overloads
int_2d: list[list[int]]
float_1d: list[float]
float_2d: list[list[float]]
complex_2d: list[list[complex]]

###
# correlate1d

# CanArray[ShapeT, DTypeT] overload: shape AND dtype are preserved
assert_type(correlate1d(f64_2d, weights_1d), onp.Array2D[np.float64])
assert_type(correlate1d(f32_2d, weights_1d), onp.Array2D[np.float32])
assert_type(correlate1d(i32_2d, weights_1d), onp.Array2D[np.int32])

# plain-Python list inputs
assert_type(correlate1d(int_2d, weights_1d), onp.ArrayND[np.intp])
assert_type(correlate1d(float_2d, weights_1d), onp.ArrayND[np.float64])
assert_type(correlate1d(complex_2d, weights_1d), onp.ArrayND[np.complex128])

# ArrayND: shape loosens to tuple[int, ...]
assert_type(correlate1d(f64_nd, weights_1d), onp.ArrayND[np.float64])
assert_type(correlate1d(c128_nd, weights_1d), onp.ArrayND[np.complex128])
assert_type(correlate1d(i32_2d, weights_1d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(correlate1d(f64_nd, _c128_1d), onp.ArrayND[Any])
assert_type(correlate1d(f64_2d, weights_1d, axis=_i64, origin=_i64), onp.Array2D[np.float64])
assert_type(correlate1d(xp.eye(3), xp.ones(3)), Array)

###
# correlate

assert_type(correlate(f64_2d, weights_nd, origin=_origin), onp.Array2D[np.float64])
assert_type(correlate(f32_2d, weights_nd, axes=_axes), onp.Array2D[np.float32])
assert_type(correlate(int_2d, weights_nd, origin=_origin), onp.ArrayND[np.intp])
assert_type(correlate(float_2d, weights_nd, origin=_origin), onp.ArrayND[np.float64])
assert_type(correlate(complex_2d, weights_nd, origin=_origin), onp.ArrayND[np.complex128])
assert_type(correlate(f64_nd, weights_nd), onp.ArrayND[np.float64])
assert_type(correlate(c128_nd, weights_nd), onp.ArrayND[np.complex128])
assert_type(correlate(f64_nd, weights_nd, output=np.float32, origin=_origin), onp.ArrayND[np.float32])
assert_type(correlate(f64_nd, c128_nd, output=_dtype, origin=_origin), onp.ArrayND[Any])
assert_type(correlate(i32_2d, weights_nd, output=f64_2d), onp.ArrayND[np.float64])
assert_type(correlate(f64_2d, weights_nd, origin=_i64_1d), onp.Array2D[np.float64])
assert_type(correlate(xp.eye(3), xp.eye(3)), Array)

###
# convolve1d

assert_type(convolve1d(f64_2d, weights_1d), onp.Array2D[np.float64])
assert_type(convolve1d(f32_2d, weights_1d), onp.Array2D[np.float32])
assert_type(convolve1d(int_2d, weights_1d), onp.ArrayND[np.intp])
assert_type(convolve1d(float_2d, weights_1d), onp.ArrayND[np.float64])
assert_type(convolve1d(complex_2d, weights_1d), onp.ArrayND[np.complex128])
assert_type(convolve1d(f64_nd, weights_1d), onp.ArrayND[np.float64])
assert_type(convolve1d(c128_nd, weights_1d), onp.ArrayND[np.complex128])
assert_type(convolve1d(i32_2d, weights_1d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(convolve1d(f64_nd, _c128_1d), onp.ArrayND[Any])
assert_type(convolve1d(xp.eye(3), xp.ones(3)), Array)

###
# convolve

assert_type(convolve(f64_2d, weights_nd), onp.Array2D[np.float64])
assert_type(convolve(f32_2d, weights_nd, axes=_axes), onp.Array2D[np.float32])
assert_type(convolve(int_2d, weights_nd), onp.ArrayND[np.intp])
assert_type(convolve(float_2d, weights_nd), onp.ArrayND[np.float64])
assert_type(convolve(complex_2d, weights_nd), onp.ArrayND[np.complex128])
assert_type(convolve(f64_nd, weights_nd), onp.ArrayND[np.float64])
assert_type(convolve(c128_nd, weights_nd), onp.ArrayND[np.complex128])
assert_type(convolve(f64_2d, weights_nd, origin=(0, 1)), onp.Array2D[np.float64])
assert_type(convolve(int_2d, weights_nd, origin=(0, 1)), onp.ArrayND[np.intp])
assert_type(convolve(float_2d, weights_nd, origin=(0, 1)), onp.ArrayND[np.float64])
assert_type(convolve(complex_2d, weights_nd, origin=(0, 1)), onp.ArrayND[np.complex128])
assert_type(convolve(f64_nd, weights_nd, output=np.float32, origin=(0, 1)), onp.ArrayND[np.float32])
assert_type(convolve(f64_nd, c128_nd, output="f4", origin=(0, 1)), onp.ArrayND[Any])
assert_type(convolve(i32_2d, weights_nd, output=f64_2d), onp.ArrayND[np.float64])
convolve(f64_2d, weights_nd, mode=["reflect", "wrap"])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(convolve(xp.eye(3), xp.eye(3)), Array)

###
# prewitt

assert_type(prewitt(f64_2d), onp.Array2D[np.float64])
assert_type(prewitt(f32_2d), onp.Array2D[np.float32])
assert_type(prewitt(int_2d), onp.ArrayND[np.intp])
assert_type(prewitt(float_2d), onp.ArrayND[np.float64])
assert_type(prewitt(complex_2d), onp.ArrayND[np.complex128])
assert_type(prewitt(f64_nd), onp.ArrayND[np.float64])
assert_type(prewitt(c128_nd), onp.ArrayND[np.complex128])
assert_type(prewitt(i32_2d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(prewitt(xp.eye(3)), Array)

###
# sobel

assert_type(sobel(f64_2d), onp.Array2D[np.float64])
assert_type(sobel(f32_2d), onp.Array2D[np.float32])
assert_type(sobel(int_2d), onp.ArrayND[np.intp])
assert_type(sobel(float_2d), onp.ArrayND[np.float64])
assert_type(sobel(complex_2d), onp.ArrayND[np.complex128])
assert_type(sobel(f64_nd), onp.ArrayND[np.float64])
assert_type(sobel(c128_nd), onp.ArrayND[np.complex128])
assert_type(sobel(i32_2d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(sobel(f64_2d, axis=_i64), onp.Array2D[np.float64])
assert_type(sobel(xp.eye(3)), Array)

###
# laplace

assert_type(laplace(f64_2d), onp.Array2D[np.float64])
assert_type(laplace(f32_2d, axes=_axes), onp.Array2D[np.float32])
assert_type(laplace(int_2d), onp.ArrayND[np.intp])
assert_type(laplace(float_2d), onp.ArrayND[np.float64])
assert_type(laplace(complex_2d), onp.ArrayND[np.complex128])
assert_type(laplace(f64_nd), onp.ArrayND[np.float64])
assert_type(laplace(c128_nd), onp.ArrayND[np.complex128])
assert_type(laplace(i32_2d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(laplace(f64_nd, axes=1), onp.ArrayND[np.float64])
assert_type(laplace(xp.eye(3)), Array)

###
# gaussian_laplace

assert_type(gaussian_laplace(f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_laplace(f64_2d, sigma=1, radius=None), onp.Array2D[np.float64])
assert_type(gaussian_laplace(f32_2d, sigma=1, axes=_axes), onp.Array2D[np.float32])
assert_type(gaussian_laplace(int_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_laplace(float_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_laplace(complex_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_laplace(f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_laplace(c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_laplace(i32_2d, sigma=1, output=f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_laplace(xp.eye(3), 1.0), Array)

###
# gaussian_gradient_magnitude

assert_type(gaussian_gradient_magnitude(f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_gradient_magnitude(f64_2d, sigma=1, radius=None), onp.Array2D[np.float64])
assert_type(gaussian_gradient_magnitude(f32_2d, sigma=1, axes=_axes), onp.Array2D[np.float32])
assert_type(gaussian_gradient_magnitude(int_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_gradient_magnitude(float_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_gradient_magnitude(complex_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_gradient_magnitude(f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_gradient_magnitude(c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_gradient_magnitude(i32_2d, sigma=1, output=f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_gradient_magnitude(xp.eye(3), 1.0), Array)

###
# gaussian_filter1d

assert_type(gaussian_filter1d(f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_filter1d(f32_2d, sigma=1), onp.Array2D[np.float32])
assert_type(gaussian_filter1d(int_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_filter1d(float_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter1d(complex_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter1d(f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter1d(c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter1d(i32_2d, sigma=1, output=f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_filter1d(f64_2d, 1, _i64, _i64, truncate=_i64, radius=_i64), onp.Array2D[np.float64])
assert_type(gaussian_filter1d(xp.eye(3), 1.0), Array)

###
# gaussian_filter

assert_type(gaussian_filter(f64_2d, sigma=1), onp.Array2D[np.float64])
assert_type(gaussian_filter(f32_2d, sigma=1), onp.Array2D[np.float32])
assert_type(gaussian_filter(int_2d, sigma=1), onp.ArrayND[np.intp])
assert_type(gaussian_filter(float_2d, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter(complex_2d, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter(f64_nd, sigma=1), onp.ArrayND[np.float64])
assert_type(gaussian_filter(c128_nd, sigma=1), onp.ArrayND[np.complex128])
assert_type(gaussian_filter(i32_2d, sigma=1, output=f64_2d), onp.ArrayND[np.float64])
assert_type(gaussian_filter(f64_2d, sigma=1, radius=_i64_1d), onp.Array2D[np.float64])
assert_type(gaussian_filter(xp.eye(3), 1.0), Array)

###
# uniform_filter1d

assert_type(uniform_filter1d(f64_2d, size=3), onp.Array2D[np.float64])
assert_type(uniform_filter1d(f32_2d, size=3), onp.Array2D[np.float32])
assert_type(uniform_filter1d(int_2d, size=3), onp.ArrayND[np.intp])
assert_type(uniform_filter1d(float_2d, size=3), onp.ArrayND[np.float64])
assert_type(uniform_filter1d(complex_2d, size=3), onp.ArrayND[np.complex128])
assert_type(uniform_filter1d(f64_nd, size=3), onp.ArrayND[np.float64])
assert_type(uniform_filter1d(c128_nd, size=3), onp.ArrayND[np.complex128])
assert_type(uniform_filter1d(i32_2d, size=3, output=f64_2d), onp.ArrayND[np.float64])
assert_type(uniform_filter1d(f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(uniform_filter1d(xp.eye(3), 2), Array)

###
# uniform_filter

assert_type(uniform_filter(f64_2d), onp.Array2D[np.float64])
assert_type(uniform_filter(f32_2d), onp.Array2D[np.float32])
assert_type(uniform_filter(int_2d), onp.ArrayND[np.intp])
assert_type(uniform_filter(float_2d), onp.ArrayND[np.float64])
assert_type(uniform_filter(complex_2d), onp.ArrayND[np.complex128])
assert_type(uniform_filter(f64_nd), onp.ArrayND[np.float64])
assert_type(uniform_filter(c128_nd), onp.ArrayND[np.complex128])
assert_type(uniform_filter(i32_2d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(uniform_filter(f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(uniform_filter(f64_2d, axes=_axes_list), onp.Array2D[np.float64])
assert_type(uniform_filter(xp.eye(3), 2), Array)

###
# maximum_filter1d

assert_type(maximum_filter1d(f64_2d, size=3), onp.Array2D[np.float64])
assert_type(maximum_filter1d(f32_2d, size=3), onp.Array2D[np.float32])
assert_type(maximum_filter1d(int_2d, size=3), onp.ArrayND[np.intp])
assert_type(maximum_filter1d(float_2d, size=3), onp.ArrayND[np.float64])
assert_type(maximum_filter1d(f64_nd, size=3), onp.ArrayND[np.float64])
assert_type(maximum_filter1d(i32_2d, size=3, output=f64_2d), onp.ArrayND[np.float64])
assert_type(maximum_filter1d(f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(maximum_filter1d(xp.eye(3), 2), Array)

###
# maximum_filter

assert_type(maximum_filter(f64_2d), onp.Array2D[np.float64])
assert_type(maximum_filter(f32_2d), onp.Array2D[np.float32])
assert_type(maximum_filter(int_2d), onp.ArrayND[np.intp])
assert_type(maximum_filter(float_2d), onp.ArrayND[np.float64])
assert_type(maximum_filter(f64_nd), onp.ArrayND[np.float64])
assert_type(maximum_filter(f64_2d, footprint=f64_2d), onp.Array2D[np.float64])
assert_type(maximum_filter(i32_2d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(maximum_filter(xp.eye(3), 2), Array)

###
# minimum_filter1d

assert_type(minimum_filter1d(f64_2d, size=3), onp.Array2D[np.float64])
assert_type(minimum_filter1d(f32_2d, size=3), onp.Array2D[np.float32])
assert_type(minimum_filter1d(int_2d, size=3), onp.ArrayND[np.intp])
assert_type(minimum_filter1d(float_2d, size=3), onp.ArrayND[np.float64])
assert_type(minimum_filter1d(f64_nd, size=3), onp.ArrayND[np.float64])
assert_type(minimum_filter1d(i32_2d, size=3, output=f64_2d), onp.ArrayND[np.float64])
assert_type(minimum_filter1d(f64_2d, size=_i64), onp.Array2D[np.float64])
assert_type(minimum_filter1d(xp.eye(3), 2), Array)

###
# minimum_filter

assert_type(minimum_filter(f64_2d), onp.Array2D[np.float64])
assert_type(minimum_filter(f32_2d), onp.Array2D[np.float32])
assert_type(minimum_filter(int_2d), onp.ArrayND[np.intp])
assert_type(minimum_filter(float_2d), onp.ArrayND[np.float64])
assert_type(minimum_filter(f64_nd), onp.ArrayND[np.float64])
assert_type(minimum_filter(f64_2d, footprint=f64_2d), onp.Array2D[np.float64])
assert_type(minimum_filter(i32_2d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(minimum_filter(xp.eye(3), 2), Array)

###
# median_filter

assert_type(median_filter(f64_2d), onp.Array2D[np.float64])
assert_type(median_filter(f32_2d), onp.Array2D[np.float32])
assert_type(median_filter(int_2d), onp.ArrayND[np.intp])
assert_type(median_filter(float_2d), onp.ArrayND[np.float64])
assert_type(median_filter(f64_nd), onp.ArrayND[np.float64])
assert_type(median_filter(f64_2d, footprint=f64_2d), onp.Array2D[np.float64])
assert_type(median_filter(i32_2d, output=f64_2d), onp.ArrayND[np.float64])
assert_type(median_filter(f64_2d, size=_i64_1d), onp.Array2D[np.float64])
median_filter(c128_nd, size=3)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(median_filter(xp.eye(3), 2), Array)

###
# rank_filter

assert_type(rank_filter(f64_2d, rank=1, size=3), onp.Array2D[np.float64])
assert_type(rank_filter(f32_2d, rank=1, size=3), onp.Array2D[np.float32])
assert_type(rank_filter(int_2d, rank=1, size=3), onp.ArrayND[np.intp])
assert_type(rank_filter(float_2d, rank=1, size=3), onp.ArrayND[np.float64])
assert_type(rank_filter(f64_nd, rank=1, size=3), onp.ArrayND[np.float64])
assert_type(rank_filter(f64_2d, rank=1, footprint=f64_2d), onp.Array2D[np.float64])
assert_type(rank_filter(i32_2d, rank=1, size=3, output=f64_2d), onp.ArrayND[np.float64])
assert_type(rank_filter(f64_2d, rank=_i64, size=3), onp.Array2D[np.float64])
assert_type(rank_filter(xp.eye(3), 1, 2), Array)

###
# percentile_filter

assert_type(percentile_filter(f64_2d, percentile=50, size=3), onp.Array2D[np.float64])
assert_type(percentile_filter(f32_2d, percentile=50, size=3), onp.Array2D[np.float32])
assert_type(percentile_filter(int_2d, percentile=50, size=3), onp.ArrayND[np.intp])
assert_type(percentile_filter(float_2d, percentile=50, size=3), onp.ArrayND[np.float64])
assert_type(percentile_filter(f64_nd, percentile=50, size=3), onp.ArrayND[np.float64])
assert_type(percentile_filter(f64_2d, percentile=50, footprint=f64_2d), onp.Array2D[np.float64])
assert_type(percentile_filter(i32_2d, percentile=50, size=3, output=f64_2d), onp.ArrayND[np.float64])
assert_type(percentile_filter(xp.eye(3), 1, 2), Array)

###
# output=type[ScalarT]: matches ToDType[_ScalarT] -> returned as ArrayND[_ScalarT]

assert_type(gaussian_filter(f64_nd, sigma=1, output=np.float32), onp.ArrayND[np.float32])
assert_type(uniform_filter(f64_nd, output=np.float32), onp.ArrayND[np.float32])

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

assert_type(generic_laplace(f64_2d, _deriv, axes=_axes), onp.Array2D[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_laplace(float_2d, _deriv), onp.ArrayND[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_laplace(complex_2d, _deriv), onp.ArrayND[Any])
assert_subtype[onp.ArrayND[np.float64]](generic_laplace(i32_2d, _deriv, output=f64_2d))
assert_subtype[onp.ArrayND[np.float64]](generic_laplace(f64_nd, _deriv_opt))
assert_subtype[onp.ArrayND[np.float64]](generic_laplace(f64_nd, _deriv_args, extra_arguments=float_1d))
assert_subtype[onp.Array2D[np.float64]](generic_laplace(f64_2d, lambda a, axis, output, mode, cval: a))
assert_subtype[Array](generic_laplace(xp.eye(3), _deriv))

###
# generic_gradient_magnitude

assert_type(generic_gradient_magnitude(f64_2d, _deriv, axes=_axes), onp.Array2D[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_gradient_magnitude(float_2d, _deriv), onp.ArrayND[np.float64])  # type: ignore[assert-type]  # pyrefly: ignore[assert-type]
assert_type(generic_gradient_magnitude(complex_2d, _deriv), onp.ArrayND[Any])
assert_subtype[onp.ArrayND[np.float64]](generic_gradient_magnitude(i32_2d, _deriv, output=f64_2d))
assert_subtype[onp.ArrayND[np.float64]](generic_gradient_magnitude(f64_nd, _deriv_opt))
assert_subtype[onp.ArrayND[np.float64]](generic_gradient_magnitude(f64_nd, _deriv_args, extra_arguments=float_1d))
assert_subtype[onp.Array2D[np.float64]](generic_gradient_magnitude(f64_2d, lambda a, axis, output, mode, cval: a))
assert_subtype[Array](generic_gradient_magnitude(xp.eye(3), _deriv))

###
# generic_filter1d

assert_type(generic_filter1d(f64_2d, _filter1d, 3), onp.Array2D[np.float64])
assert_type(generic_filter1d(float_2d, _filter1d, 3), onp.ArrayND[np.float64])
assert_type(generic_filter1d(f64_nd, _filter1d, 3), onp.ArrayND[np.float64])
assert_type(generic_filter1d(f64_2d, _llc, 3), onp.Array2D[np.float64])
assert_type(generic_filter1d(i32_2d, _filter1d, 3, output=f64_2d), onp.ArrayND[np.float64])
assert_type(generic_filter1d(f64_2d, lambda iline, oline: None, 3), onp.Array2D[np.float64])
assert_type(generic_filter1d(f64_2d, _filter1d, _i64), onp.Array2D[np.float64])
assert_type(generic_filter1d(xp.eye(3), _filter1d, 2), Array)

###
# generic_filter

assert_type(generic_filter(f64_2d, _filternd, size=3), onp.Array2D[np.float64])
assert_type(generic_filter(float_2d, _filternd, size=3), onp.ArrayND[np.float64])
assert_type(generic_filter(f64_nd, _filternd, size=3), onp.ArrayND[np.float64])
assert_type(generic_filter(f64_2d, _filternd, footprint=f64_2d), onp.Array2D[np.float64])
assert_type(generic_filter(f64_2d, _llc, size=3), onp.Array2D[np.float64])
assert_type(generic_filter(i32_2d, _filternd, size=3, output=f64_2d), onp.ArrayND[np.float64])
assert_type(generic_filter(f64_2d, lambda x: x.max(), size=3), onp.Array2D[np.float64])
assert_type(generic_filter(xp.eye(3), _filternd, 2), Array)

###
# vectorized_filter

assert_type(vectorized_filter(f64_2d, _vf_func_nd, size=3, mode="valid", batch_memory=np.inf), onp.ArrayND[np.float64])
assert_type(vectorized_filter(float_2d, _vf_func_nd, size=3), onp.ArrayND[Any])
assert_type(vectorized_filter(f64_2d, _vf_func_nd, size=3, output=f32_2d), onp.ArrayND[np.float32])
assert_type(vectorized_filter(f64_nd, _vf_func_nd, size=3, axes=1), onp.ArrayND[np.float64])
assert_type(vectorized_filter(_c128_1d, _vf_func_c128, size=3, mode="constant", cval=1j), onp.ArrayND[np.complex128])
assert_type(vectorized_filter(f64_2d, _vf_func_nd, size=[3, 3]), onp.ArrayND[np.float64])
assert_type(vectorized_filter(f64_2d, _vf_func_nd, footprint=[[True, False], [False, True]]), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float32]](vectorized_filter(f32_2d, np.mean, size=3))
assert_type(vectorized_filter(u8_2d, np.sum, size=3), onp.ArrayND[Any])
assert_type(vectorized_filter(xp.eye(3), xp.mean, size=2), Array)
