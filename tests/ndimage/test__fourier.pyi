# type-tests for `ndimage/_fourier.pyi`

from typing import assert_type

import array_api_strict as xp
import numpy as np
import numpy.typing as npt
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.ndimage import fourier_ellipsoid, fourier_gaussian, fourier_shift, fourier_uniform

_i8_nd: npt.NDArray[np.int8]
_f16_nd: npt.NDArray[np.float16]
_f32_nd: npt.NDArray[np.float32]
_f64_nd: npt.NDArray[np.float64]
_c64_nd: npt.NDArray[np.complex64]
_c128_nd: npt.NDArray[np.complex128]

_i64: np.int64

_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

type _OutputArray = onp.Array2D[np.complex64]
type _OutputArrayND = onp.ArrayND[np.complex64]
_output_array: _OutputArray
_output_sctype: type[np.complex64]

###
# `fourier_gaussian`
# NOTE: `fourier_uniform` and `fourier_ellipsoid` have the same signature; only abbreviated tests below.

assert_type(fourier_gaussian(_i8_nd, 4), onp.ArrayND[np.float64])
fourier_gaussian(_f16_nd, 4)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_gaussian(_f32_nd, 4), onp.ArrayND[np.float32])
assert_type(fourier_gaussian(_f64_nd, 4), onp.ArrayND[np.float64])
assert_type(fourier_gaussian(_c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_gaussian(_c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_gaussian(_py_i_2d, 4), onp.ArrayND[np.float64])
assert_type(fourier_gaussian(_py_f_2d, 4), onp.ArrayND[np.float64])
assert_type(fourier_gaussian(_py_c_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_gaussian(_f64_nd, 4, axis=_i64), onp.ArrayND[np.float64])

assert_type(fourier_gaussian(_i8_nd, 4, output=_output_array), _OutputArray)
fourier_gaussian(_f16_nd, 4, output=_output_array)  # type:ignore[arg-type, type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_gaussian(_f32_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_gaussian(_f64_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_gaussian(_c64_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_gaussian(_c128_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_gaussian(_py_i_2d, 4, output=_output_array), _OutputArray)
assert_type(fourier_gaussian(_py_f_2d, 4, output=_output_array), _OutputArray)
assert_type(fourier_gaussian(_py_c_2d, 4, output=_output_array), _OutputArray)

assert_type(fourier_gaussian(_i8_nd, 4, output=_output_sctype), _OutputArrayND)
fourier_gaussian(_f16_nd, 4, output=_output_sctype)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_gaussian(_f32_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(_f64_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(_c64_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(_c128_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(_py_i_2d, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(_py_f_2d, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(_py_c_2d, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(_f64_nd, 4, -1, -1, _output_array), _OutputArray)
assert_type(fourier_gaussian(_f64_nd, 4, -1, -1, _output_sctype), _OutputArrayND)
assert_type(fourier_gaussian(xp.eye(3), 1.0), Array)

###
# `fourier_uniform`

assert_type(fourier_uniform(_f64_nd, 4), onp.ArrayND[np.float64])
assert_type(fourier_uniform(_f32_nd, 4), onp.ArrayND[np.float32])
assert_type(fourier_uniform(_c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_uniform(_c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_uniform(_f64_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_uniform(_f64_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_uniform(_f64_nd, 4, -1, -1, _output_array), _OutputArray)
assert_type(fourier_uniform(_f64_nd, 4, -1, -1, _output_sctype), _OutputArrayND)
assert_type(fourier_uniform(xp.eye(3), 1.0), Array)

###
# `fourier_ellipsoid`

assert_type(fourier_ellipsoid(_f64_nd, 4), onp.ArrayND[np.float64])
assert_type(fourier_ellipsoid(_f32_nd, 4), onp.ArrayND[np.float32])
assert_type(fourier_ellipsoid(_c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_ellipsoid(_c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_ellipsoid(_f64_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_ellipsoid(_f64_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_ellipsoid(_f64_nd, 4, -1, -1, _output_array), _OutputArray)
assert_type(fourier_ellipsoid(_f64_nd, 4, -1, -1, _output_sctype), _OutputArrayND)
assert_type(fourier_ellipsoid(xp.eye(3), 1.0), Array)

###
# `fourier_shift`
# NOTE: Unlike the other three functions, this always returns complex output.

assert_type(fourier_shift(_i8_nd, 4), onp.ArrayND[np.complex128])
fourier_shift(_f16_nd, 4)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_shift(_f32_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(_f64_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(_c64_nd, 4), onp.ArrayND[np.complex64])
assert_type(fourier_shift(_c128_nd, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(_py_i_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(_py_f_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(_py_c_2d, 4), onp.ArrayND[np.complex128])
assert_type(fourier_shift(_f64_nd, 4, axis=_i64), onp.ArrayND[np.complex128])

assert_type(fourier_shift(_i8_nd, 4, output=_output_array), _OutputArray)
fourier_shift(_f16_nd, 4, output=_output_array)  # type:ignore[arg-type, type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_shift(_f32_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_shift(_f64_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_shift(_c64_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_shift(_c128_nd, 4, output=_output_array), _OutputArray)
assert_type(fourier_shift(_py_i_2d, 4, output=_output_array), _OutputArray)
assert_type(fourier_shift(_py_f_2d, 4, output=_output_array), _OutputArray)
assert_type(fourier_shift(_py_c_2d, 4, output=_output_array), _OutputArray)

assert_type(fourier_shift(_i8_nd, 4, output=_output_sctype), _OutputArrayND)
fourier_shift(_f16_nd, 4, output=_output_sctype)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(fourier_shift(_f32_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_shift(_f64_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_shift(_c64_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_shift(_c128_nd, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_shift(_py_i_2d, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_shift(_py_f_2d, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_shift(_py_c_2d, 4, output=_output_sctype), _OutputArrayND)
assert_type(fourier_shift(_f64_nd, 4, -1, -1, _output_array), _OutputArray)
assert_type(fourier_shift(_f64_nd, 4, -1, -1, _output_sctype), _OutputArrayND)
assert_type(fourier_shift(xp.eye(3), 1.0), Array)
