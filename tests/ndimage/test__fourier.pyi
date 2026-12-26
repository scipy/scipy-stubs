# type-tests for `ndimage/_fourier.pyi`

from typing import assert_type

import array_api_strict as xp
import numpy as np
import numpy.typing as npt
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.ndimage import fourier_ellipsoid, fourier_gaussian, fourier_shift, fourier_uniform

i8_nd: npt.NDArray[np.int8]
f16_nd: npt.NDArray[np.float16]
f32_nd: npt.NDArray[np.float32]
f64_nd: npt.NDArray[np.float64]
c64_nd: npt.NDArray[np.complex64]
c128_nd: npt.NDArray[np.complex128]

_i64: np.int64

int_2d: list[list[int]]
float_2d: list[list[float]]
complex_2d: list[list[complex]]

type _OutputArray = onp.Array2D[np.complex64]
type _OutputArrayND = onp.ArrayND[np.complex64]
output_array: _OutputArray
output_sctype: type[np.complex64]

###
# `fourier_gaussian`
# NOTE: `fourier_uniform` and `fourier_ellipsoid` have the same signature; only abbreviated tests below.

assert_type(fourier_gaussian(i8_nd, 4), onp.ArrayND[np.float64])
fourier_gaussian(f16_nd, 4)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_gaussian(f32_nd, 4), onp.ArrayND[np.float32])
assert_type(fourier_gaussian(f64_nd, 4), onp.ArrayND[np.float64])
assert_type(fourier_gaussian(c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_gaussian(c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_gaussian(int_2d, 4), onp.ArrayND[np.float64])
assert_type(fourier_gaussian(float_2d, 4), onp.ArrayND[np.float64])
assert_type(fourier_gaussian(complex_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_gaussian(f64_nd, 4, axis=_i64), onp.ArrayND[np.float64])

assert_type(fourier_gaussian(i8_nd, 4, output=output_array), _OutputArray)
fourier_gaussian(f16_nd, 4, output=output_array)  # type:ignore[arg-type, type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_gaussian(f32_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_gaussian(f64_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_gaussian(c64_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_gaussian(c128_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_gaussian(int_2d, 4, output=output_array), _OutputArray)
assert_type(fourier_gaussian(float_2d, 4, output=output_array), _OutputArray)
assert_type(fourier_gaussian(complex_2d, 4, output=output_array), _OutputArray)

assert_type(fourier_gaussian(i8_nd, 4, output=output_sctype), _OutputArrayND)
fourier_gaussian(f16_nd, 4, output=output_sctype)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_gaussian(f32_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(f64_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(c64_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(c128_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(int_2d, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(float_2d, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(complex_2d, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(xp.eye(3), 1.0), Array)

###
# `fourier_uniform`

assert_type(fourier_uniform(f64_nd, 4), onp.ArrayND[np.float64])
assert_type(fourier_uniform(f32_nd, 4), onp.ArrayND[np.float32])
assert_type(fourier_uniform(c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_uniform(c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_uniform(f64_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_uniform(f64_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_uniform(xp.eye(3), 1.0), Array)

###
# `fourier_ellipsoid`

assert_type(fourier_ellipsoid(f64_nd, 4), onp.ArrayND[np.float64])
assert_type(fourier_ellipsoid(f32_nd, 4), onp.ArrayND[np.float32])
assert_type(fourier_ellipsoid(c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_ellipsoid(c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_ellipsoid(f64_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_ellipsoid(f64_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_ellipsoid(xp.eye(3), 1.0), Array)

###
# `fourier_shift`
# NOTE: Unlike the other three functions, this always returns complex output.

assert_type(fourier_shift(i8_nd, 4), onp.ArrayND[np.complex128])
fourier_shift(f16_nd, 4)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_shift(f32_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(f64_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_shift(c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(int_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(float_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(complex_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(f64_nd, 4, axis=_i64), onp.ArrayND[np.complex128])

assert_type(fourier_shift(i8_nd, 4, output=output_array), _OutputArray)
fourier_shift(f16_nd, 4, output=output_array)  # type:ignore[arg-type, type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_shift(f32_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_shift(f64_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_shift(c64_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_shift(c128_nd, 4, output=output_array), _OutputArray)
assert_type(fourier_shift(int_2d, 4, output=output_array), _OutputArray)
assert_type(fourier_shift(float_2d, 4, output=output_array), _OutputArray)
assert_type(fourier_shift(complex_2d, 4, output=output_array), _OutputArray)

assert_type(fourier_shift(i8_nd, 4, output=output_sctype), _OutputArrayND)
fourier_shift(f16_nd, 4, output=output_sctype)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_shift(f32_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_shift(f64_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_shift(c64_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_shift(c128_nd, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_shift(int_2d, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_shift(float_2d, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_shift(complex_2d, 4, output=output_sctype), _OutputArrayND)
assert_type(fourier_shift(xp.eye(3), 1.0), Array)
