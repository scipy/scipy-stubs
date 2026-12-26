from typing import assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.fft import (
    fft,
    fft2,
    fftn,
    hfft,
    hfft2,
    hfftn,
    ifft,
    ifft2,
    ifftn,
    ihfft,
    ihfft2,
    ihfftn,
    irfft,
    irfft2,
    irfftn,
    rfft,
    rfft2,
    rfftn,
)

###

_int_1d: list[int]
_int_2d: list[list[int]]
_int_3d: list[list[list[int]]]

_float_1d: list[float]
_float_2d: list[list[float]]
_float_3d: list[list[list[float]]]

_complex_1d: list[complex]
_complex_2d: list[list[complex]]
_complex_3d: list[list[list[complex]]]

_i16_1d: onp.Array1D[np.int16]
_i16_2d: onp.Array2D[np.int16]
_i16_3d: onp.Array3D[np.int16]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]

_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c64_3d: onp.Array3D[np.complex64]

_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_c128_3d: onp.Array3D[np.complex128]

# NOTE: These extended precision types may not exist at runtime, but are used
# here to work around `[c]longdouble` issues on `numpy<2.2`

_f80_1d: onp.Array1D[np.float128]
_f80_2d: onp.Array2D[np.float128]
_f80_3d: onp.Array3D[np.float128]

_c160_1d: onp.Array1D[np.complex256]
_c160_2d: onp.Array2D[np.complex256]
_c160_3d: onp.Array3D[np.complex256]

_i64: np.int64

###

# this must be the first call: pyright used to infer the fallback overload here
assert_type(fft(_f32_1d), onp.Array1D[np.complex64])

###

# fft (same as ifft)
assert_subtype[onp.Array1D[np.complex128]](fft(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](fft(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](fft(_complex_1d))
assert_subtype[onp.Array1D[np.complex128]](fft(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](fft(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](fft(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](fft(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](fft(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](fft(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](fft(_c160_1d))
assert_subtype[onp.Array2D[np.complex128]](fft(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](fft(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](fft(_complex_2d))
assert_subtype[onp.Array2D[np.complex128]](fft(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](fft(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](fft(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](fft(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](fft(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](fft(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](fft(_c160_2d))
assert_subtype[onp.Array1D[np.complex128]](fft(_f64_1d, n=_i64, axis=_i64))
assert_subtype[onp.Array1D[np.complex128]](fft(_f64_1d, workers=_i64))
assert_type(fft(xp.ones(3)), Array)

# ifft (same as fft)
assert_subtype[onp.Array1D[np.complex128]](ifft(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](ifft(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](ifft(_complex_1d))
assert_subtype[onp.Array1D[np.complex128]](ifft(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](ifft(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](ifft(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](ifft(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](ifft(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](ifft(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](ifft(_c160_1d))
assert_subtype[onp.Array2D[np.complex128]](ifft(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft(_complex_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](ifft(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ifft(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](ifft(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ifft(_c160_2d))
assert_subtype[onp.Array1D[np.complex128]](ifft(_f64_1d, n=_i64, axis=_i64))
assert_type(ifft(xp.ones(3)), Array)

# rfft (same as ihfft)
assert_subtype[onp.Array1D[np.complex128]](rfft(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](rfft(_float_1d))
rfft(_complex_1d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array1D[np.complex128]](rfft(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](rfft(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](rfft(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](rfft(_f80_1d))
rfft(_c64_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfft(_c128_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfft(_c160_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](rfft(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](rfft(_float_2d))
rfft(_complex_2d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](rfft(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](rfft(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](rfft(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](rfft(_f80_2d))
rfft(_c64_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfft(_c128_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfft(_c160_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array1D[np.complex128]](rfft(_f64_1d, n=_i64, axis=_i64))
assert_type(rfft(xp.ones(3)), Array)

# irfft (same as hfft)
assert_subtype[onp.Array1D[np.float64]](irfft(_int_1d))
assert_subtype[onp.Array1D[np.float64]](irfft(_float_1d))
assert_subtype[onp.Array1D[np.float64]](irfft(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](irfft(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](irfft(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](irfft(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](irfft(_f80_1d))
assert_subtype[onp.Array1D[np.float32]](irfft(_c64_1d))
assert_subtype[onp.Array1D[np.float64]](irfft(_c128_1d))
assert_subtype[onp.Array1D[np.longdouble]](irfft(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](irfft(_int_2d))
assert_subtype[onp.Array2D[np.float64]](irfft(_float_2d))
assert_subtype[onp.Array2D[np.float64]](irfft(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](irfft(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](irfft(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](irfft(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](irfft(_f80_2d))
assert_subtype[onp.Array2D[np.float32]](irfft(_c64_2d))
assert_subtype[onp.Array2D[np.float64]](irfft(_c128_2d))
assert_subtype[onp.Array2D[np.longdouble]](irfft(_c160_2d))
assert_subtype[onp.Array1D[np.float64]](irfft(_f64_1d, n=_i64, axis=_i64))
assert_type(irfft(xp.ones(3)), Array)

# hfft (same as irfft)
assert_subtype[onp.Array1D[np.float64]](hfft(_int_1d))
assert_subtype[onp.Array1D[np.float64]](hfft(_float_1d))
assert_subtype[onp.Array1D[np.float64]](hfft(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](hfft(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](hfft(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](hfft(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](hfft(_f80_1d))
assert_subtype[onp.Array1D[np.float32]](hfft(_c64_1d))
assert_subtype[onp.Array1D[np.float64]](hfft(_c128_1d))
assert_subtype[onp.Array1D[np.longdouble]](hfft(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](hfft(_int_2d))
assert_subtype[onp.Array2D[np.float64]](hfft(_float_2d))
assert_subtype[onp.Array2D[np.float64]](hfft(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](hfft(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](hfft(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](hfft(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](hfft(_f80_2d))
assert_subtype[onp.Array2D[np.float32]](hfft(_c64_2d))
assert_subtype[onp.Array2D[np.float64]](hfft(_c128_2d))
assert_subtype[onp.Array2D[np.longdouble]](hfft(_c160_2d))
assert_subtype[onp.Array1D[np.float64]](hfft(_f64_1d, n=_i64, axis=_i64))
assert_type(hfft(xp.ones(3)), Array)

# ihfft (same as rfft)
assert_subtype[onp.Array1D[np.complex128]](ihfft(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](ihfft(_float_1d))
ihfft(_complex_1d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array1D[np.complex128]](ihfft(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](ihfft(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](ihfft(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](ihfft(_f80_1d))
ihfft(_c64_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfft(_c128_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfft(_c160_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](ihfft(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](ihfft(_float_2d))
ihfft(_complex_2d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](ihfft(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](ihfft(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](ihfft(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ihfft(_f80_2d))
ihfft(_c64_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfft(_c128_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfft(_c160_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array1D[np.complex128]](ihfft(_f64_1d, n=_i64, axis=_i64))
assert_type(ihfft(xp.ones(3)), Array)

# fft2 (same as ifft2)
assert_subtype[onp.Array2D[np.complex128]](fft2(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](fft2(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](fft2(_complex_2d))
assert_subtype[onp.Array2D[np.complex128]](fft2(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](fft2(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](fft2(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](fft2(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](fft2(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](fft2(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](fft2(_c160_2d))
assert_type(fft2(xp.ones((3, 3))), Array)

# ifft2 (same as fft2)
assert_subtype[onp.Array2D[np.complex128]](ifft2(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft2(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft2(_complex_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft2(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](ifft2(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft2(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ifft2(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](ifft2(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](ifft2(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ifft2(_c160_2d))
assert_type(ifft2(xp.ones((3, 3))), Array)

# rfft2 (same as ihfft2)
assert_subtype[onp.Array2D[np.complex128]](rfft2(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](rfft2(_float_2d))
rfft2(_complex_2d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](rfft2(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](rfft2(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](rfft2(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](rfft2(_f80_2d))
rfft2(_c64_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfft2(_c128_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfft2(_c160_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(rfft2(xp.ones((3, 3))), Array)

# irfft2 (same as hfft2)
assert_subtype[onp.Array2D[np.float64]](irfft2(_int_2d))
assert_subtype[onp.Array2D[np.float64]](irfft2(_float_2d))
assert_subtype[onp.Array2D[np.float64]](irfft2(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](irfft2(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](irfft2(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](irfft2(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](irfft2(_f80_2d))
assert_subtype[onp.Array2D[np.float32]](irfft2(_c64_2d))
assert_subtype[onp.Array2D[np.float64]](irfft2(_c128_2d))
assert_subtype[onp.Array2D[np.longdouble]](irfft2(_c160_2d))
assert_type(irfft2(xp.ones((3, 3))), Array)

# hfft2 (same as irfft2)
assert_subtype[onp.Array2D[np.float64]](hfft2(_int_2d))
assert_subtype[onp.Array2D[np.float64]](hfft2(_float_2d))
assert_subtype[onp.Array2D[np.float64]](hfft2(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](hfft2(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](hfft2(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](hfft2(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](hfft2(_f80_2d))
assert_subtype[onp.Array2D[np.float32]](hfft2(_c64_2d))
assert_subtype[onp.Array2D[np.float64]](hfft2(_c128_2d))
assert_subtype[onp.Array2D[np.longdouble]](hfft2(_c160_2d))
assert_type(hfft2(xp.ones((3, 3))), Array)

# ihfft2 (same as rfft2)
assert_subtype[onp.Array2D[np.complex128]](ihfft2(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](ihfft2(_float_2d))
ihfft2(_complex_2d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](ihfft2(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](ihfft2(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](ihfft2(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ihfft2(_f80_2d))
ihfft2(_c64_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfft2(_c128_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfft2(_c160_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(ihfft2(xp.ones((3, 3))), Array)

# fftn (same as ifftn)
assert_subtype[onp.Array1D[np.complex128]](fftn(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](fftn(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](fftn(_complex_1d))
assert_subtype[onp.Array1D[np.complex128]](fftn(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](fftn(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](fftn(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](fftn(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](fftn(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](fftn(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](fftn(_c160_1d))
assert_subtype[onp.Array2D[np.complex128]](fftn(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](fftn(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](fftn(_complex_2d))
assert_subtype[onp.Array2D[np.complex128]](fftn(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](fftn(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](fftn(_f64_2d))
assert_subtype[onp.Array2D[np.complex128]](fftn(_f64_2d, s=8, axes=0))
assert_subtype[onp.Array2D[np.clongdouble]](fftn(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](fftn(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](fftn(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](fftn(_c160_2d))
assert_type(fftn(xp.ones((3, 3))), Array)

# ifftn (same as fftn)
assert_subtype[onp.Array1D[np.complex128]](ifftn(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](ifftn(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](ifftn(_complex_1d))
assert_subtype[onp.Array1D[np.complex128]](ifftn(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](ifftn(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](ifftn(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](ifftn(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](ifftn(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](ifftn(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](ifftn(_c160_1d))
assert_subtype[onp.Array2D[np.complex128]](ifftn(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](ifftn(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](ifftn(_complex_2d))
assert_subtype[onp.Array2D[np.complex128]](ifftn(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](ifftn(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](ifftn(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ifftn(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](ifftn(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](ifftn(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ifftn(_c160_2d))
assert_type(ifftn(xp.ones((3, 3))), Array)

# rfftn (same as ihfftn)
assert_subtype[onp.Array1D[np.complex128]](rfftn(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](rfftn(_float_1d))
rfftn(_complex_1d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array1D[np.complex128]](rfftn(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](rfftn(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](rfftn(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](rfftn(_f80_1d))
rfftn(_c64_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfftn(_c128_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfftn(_c160_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](rfftn(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](rfftn(_float_2d))
rfftn(_complex_2d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](rfftn(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](rfftn(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](rfftn(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](rfftn(_f80_2d))
rfftn(_c64_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfftn(_c128_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
rfftn(_c160_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(rfftn(xp.ones((3, 3))), Array)

# irfftn (same as hfftn)
assert_subtype[onp.Array1D[np.float64]](irfftn(_int_1d))
assert_subtype[onp.Array1D[np.float64]](irfftn(_float_1d))
assert_subtype[onp.Array1D[np.float64]](irfftn(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](irfftn(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](irfftn(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](irfftn(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](irfftn(_f80_1d))
assert_subtype[onp.Array1D[np.float32]](irfftn(_c64_1d))
assert_subtype[onp.Array1D[np.float64]](irfftn(_c128_1d))
assert_subtype[onp.Array1D[np.longdouble]](irfftn(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](irfftn(_int_2d))
assert_subtype[onp.Array2D[np.float64]](irfftn(_float_2d))
assert_subtype[onp.Array2D[np.float64]](irfftn(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](irfftn(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](irfftn(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](irfftn(_f64_2d))
assert_subtype[onp.Array2D[np.float64]](irfftn(_f64_2d, s=8, axes=0))
assert_subtype[onp.Array2D[np.longdouble]](irfftn(_f80_2d))
assert_subtype[onp.Array2D[np.float32]](irfftn(_c64_2d))
assert_subtype[onp.Array2D[np.float64]](irfftn(_c128_2d))
assert_subtype[onp.Array2D[np.longdouble]](irfftn(_c160_2d))
assert_type(irfftn(xp.ones((3, 3))), Array)

# hfftn (same as irfftn)
assert_subtype[onp.Array1D[np.float64]](hfftn(_int_1d))
assert_subtype[onp.Array1D[np.float64]](hfftn(_float_1d))
assert_subtype[onp.Array1D[np.float64]](hfftn(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](hfftn(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](hfftn(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](hfftn(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](hfftn(_f80_1d))
assert_subtype[onp.Array1D[np.float32]](hfftn(_c64_1d))
assert_subtype[onp.Array1D[np.float64]](hfftn(_c128_1d))
assert_subtype[onp.Array1D[np.longdouble]](hfftn(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](hfftn(_int_2d))
assert_subtype[onp.Array2D[np.float64]](hfftn(_float_2d))
assert_subtype[onp.Array2D[np.float64]](hfftn(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](hfftn(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](hfftn(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](hfftn(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](hfftn(_f80_2d))
assert_subtype[onp.Array2D[np.float32]](hfftn(_c64_2d))
assert_subtype[onp.Array2D[np.float64]](hfftn(_c128_2d))
assert_subtype[onp.Array2D[np.longdouble]](hfftn(_c160_2d))
assert_type(hfftn(xp.ones((3, 3))), Array)

# ihfftn (same as rfftn)
assert_subtype[onp.Array1D[np.complex128]](ihfftn(_int_1d))
assert_subtype[onp.Array1D[np.complex128]](ihfftn(_float_1d))
ihfftn(_complex_1d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array1D[np.complex128]](ihfftn(_i16_1d))
assert_subtype[onp.Array1D[np.complex64]](ihfftn(_f32_1d))
assert_subtype[onp.Array1D[np.complex128]](ihfftn(_f64_1d))
assert_subtype[onp.Array1D[np.clongdouble]](ihfftn(_f80_1d))
ihfftn(_c64_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfftn(_c128_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfftn(_c160_1d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](ihfftn(_int_2d))
assert_subtype[onp.Array2D[np.complex128]](ihfftn(_float_2d))
ihfftn(_complex_2d)  # type:ignore[arg-type] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_subtype[onp.Array2D[np.complex128]](ihfftn(_i16_2d))
assert_subtype[onp.Array2D[np.complex64]](ihfftn(_f32_2d))
assert_subtype[onp.Array2D[np.complex128]](ihfftn(_f64_2d))
assert_subtype[onp.Array2D[np.clongdouble]](ihfftn(_f80_2d))
ihfftn(_c64_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfftn(_c128_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
ihfftn(_c160_2d)  # type:ignore[type-var] # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]
assert_type(ihfftn(xp.ones((3, 3))), Array)
