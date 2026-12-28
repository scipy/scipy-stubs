# type-tests for `signal/_signaltools.pyi`

from typing import Any, Literal, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.signal import (
    choose_conv_method,
    convolve,
    convolve2d,
    correlate,
    correlate2d,
    correlation_lags,
    decimate,
    deconvolve,
    detrend,
    dlti,
    envelope,
    fftconvolve,
    filtfilt,
    hilbert,
    hilbert2,
    invres,
    invresz,
    lfilter,
    lfilter_zi,
    lfiltic,
    medfilt,
    medfilt2d,
    oaconvolve,
    order_filter,
    resample,
    resample_poly,
    residue,
    residuez,
    sosfilt,
    sosfilt_zi,
    sosfiltfilt,
    unique_roots,
    vectorstrength,
    wiener,
)

###

# workaround for a strange bug in pyright's overlapping overload detection with `numpy<2.1`
type _WA = tuple[Any, *tuple[Any, ...]] | tuple[Any, ...]

###

_py_f: float
_py_c: complex
_i64: np.int64
_f32: np.float32
_f64: np.float64
_c64: np.complex64

_py_b_1d: list[bool]
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]
_py_fc_1d: list[float | complex]
_bool_1d: onp.Array1D[np.bool]
_i8_1d: onp.Array1D[np.int8]
_u8_1d: onp.Array1D[np.uint8]
_i16_1d: onp.Array1D[np.int16]
_i64_1d: onp.Array1D[np.int64]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f80_1d: onp.Array1D[npc.floating80]
_num_1d: onp.Array1D[npc.number]
_c64_1d: onp.Array1D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]
_c160_1d: onp.Array1D[npc.complexfloating160]
_f64_c128_1d: onp.Array1D[np.float64 | np.complex128]

_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]
_py_c_2d: list[list[complex]]
_f32_list_2d: list[list[np.float32]]
_f80_list_2d: list[list[npc.floating80]]
_i8_2d: onp.Array2D[np.int8]
_u8_2d: onp.Array2D[np.uint8]
_i16_2d: onp.Array2D[np.int16]
_f16_2d: onp.Array2D[np.float16]
_f16_3d: onp.Array3D[np.float16]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_f80_2d: onp.Array2D[npc.floating80]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]
_c160_2d: onp.Array2D[npc.complexfloating160]
_f_2d: onp.Array2D[np.float32 | np.float64]

_f64_3d: onp.Array3D[np.float64]

_u8_nd: onp.ArrayND[np.uint8]
_f16_nd: onp.ArrayND[np.float16]
_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_f80_nd: onp.ArrayND[npc.floating80]
_c64_nd: onp.ArrayND[np.complex64]
_c128_nd: onp.ArrayND[np.complex128]
_any_nd: onp.ArrayND[Any]

_dlti: dlti

###

# choose_conv_method

assert_type(choose_conv_method(_py_i_1d, _py_i_1d), Literal["direct", "fft"])
assert_type(choose_conv_method(_py_f_1d, _py_f_1d), Literal["direct", "fft"])
assert_type(choose_conv_method(_py_c_1d, _py_c_1d), Literal["direct", "fft"])
assert_type(choose_conv_method(_i16_1d, _i16_1d), Literal["direct", "fft"])
assert_type(choose_conv_method(_f32_1d, _f32_1d), Literal["direct", "fft"])
assert_type(choose_conv_method(_f64_1d, _f64_1d), Literal["direct", "fft"])
assert_type(choose_conv_method(_c64_1d, _c64_1d), Literal["direct", "fft"])
assert_type(choose_conv_method(_c128_1d, _c128_1d), Literal["direct", "fft"])

assert_type(choose_conv_method(_py_i_1d, _py_i_1d, measure=True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(_py_f_1d, _py_f_1d, measure=True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(_py_c_1d, _py_c_1d, measure=True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(_i16_1d, _i16_1d, measure=True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(_f32_1d, _f32_1d, measure=True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(_f64_1d, _f64_1d, measure=True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(_c64_1d, _c64_1d, measure=True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(_c128_1d, _c128_1d, measure=True)[0], Literal["direct", "fft", "oa"])

assert_type(choose_conv_method(_py_i_1d, _py_i_1d, measure=True)[1]["direct"], float)
assert_type(choose_conv_method(_py_f_1d, _py_f_1d, measure=True)[1]["direct"], float)
assert_type(choose_conv_method(_py_c_1d, _py_c_1d, measure=True)[1]["direct"], float)
assert_type(choose_conv_method(_i16_1d, _i16_1d, measure=True)[1]["direct"], float)
assert_type(choose_conv_method(_f32_1d, _f32_1d, measure=True)[1]["direct"], float)
assert_type(choose_conv_method(_f64_1d, _f64_1d, measure=True)[1]["direct"], float)
assert_type(choose_conv_method(_c64_1d, _c64_1d, measure=True)[1]["direct"], float)
assert_type(choose_conv_method(_c128_1d, _c128_1d, measure=True)[1]["direct"], float)

assert_type(choose_conv_method(_py_i_1d, _py_i_1d, measure=True)[1]["fft"], float)
assert_type(choose_conv_method(_py_f_1d, _py_f_1d, measure=True)[1]["fft"], float)
assert_type(choose_conv_method(_py_c_1d, _py_c_1d, measure=True)[1]["fft"], float)
assert_type(choose_conv_method(_i16_1d, _i16_1d, measure=True)[1]["fft"], float)
assert_type(choose_conv_method(_f32_1d, _f32_1d, measure=True)[1]["fft"], float)
assert_type(choose_conv_method(_f64_1d, _f64_1d, measure=True)[1]["fft"], float)
assert_type(choose_conv_method(_c64_1d, _c64_1d, measure=True)[1]["fft"], float)
assert_type(choose_conv_method(_c128_1d, _c128_1d, measure=True)[1]["fft"], float)

assert_type(choose_conv_method(_f64_1d, _f64_1d, measure=True)[1]["oa"], float)
assert_type(choose_conv_method(_f64_1d, _f64_1d, "full", True)[0], Literal["direct", "fft", "oa"])
assert_type(choose_conv_method(xp.ones(3), xp.ones(3)), Literal["direct", "fft"])

# convolve (same as correlate)

assert_type(convolve(_py_b_1d, _py_b_1d), onp.ArrayND[np.bool])
assert_type(convolve(_py_i_1d, _py_i_1d), onp.ArrayND[np.int64])
assert_type(convolve(_py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(convolve(_i64_1d, _i64_1d), onp.Array1D[np.int64])
assert_type(convolve(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(convolve(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(convolve(_f64_1d, _f64_1d, method="oa"), onp.Array1D[np.float64])
assert_type(convolve(_c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(convolve(_c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(convolve(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(convolve(_f64_2d, _f64_nd), onp.ArrayND[np.float64])
assert_type(convolve(_f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(convolve(_f64_nd, _c64_nd), onp.ArrayND[Any, _WA])
assert_type(convolve(_i64_1d, [0.25, 0.5]), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float64]](convolve(_any_nd, _any_nd))
assert_type(convolve(_i8_1d, _i64_1d), onp.ArrayND[np.int64])
assert_type(convolve(_f64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(convolve(_c128_1d, _f64_1d), onp.ArrayND[np.complex128])
assert_type(convolve(xp.ones(3), xp.ones(3)), Array)

# correlate (same as convolve)

assert_type(correlate(_py_b_1d, _py_b_1d), onp.ArrayND[np.bool])
assert_type(correlate(_py_i_1d, _py_i_1d), onp.ArrayND[np.int64])
assert_type(correlate(_py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(correlate(_i64_1d, _i64_1d), onp.Array1D[np.int64])
assert_type(correlate(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(correlate(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(correlate(_f64_1d, _f64_1d, method="oa"), onp.Array1D[np.float64])
assert_type(correlate(_c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(correlate(_c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(correlate(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(correlate(_f64_2d, _f64_nd), onp.ArrayND[np.float64])
assert_type(correlate(_f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(correlate(_f64_nd, _c64_nd), onp.ArrayND[Any, _WA])
assert_type(correlate(_i64_1d, [0.25, 0.5]), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float64]](correlate(_any_nd, _any_nd))
assert_type(correlate(_i8_1d, _i64_1d), onp.ArrayND[np.int64])
assert_type(correlate(_f64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(correlate(_c128_1d, _f64_1d), onp.ArrayND[np.complex128])
assert_type(correlate(xp.ones(3), xp.ones(3)), Array)

# convolve2d (same as correlate2d)

assert_type(convolve2d(_py_i_2d, _py_i_2d), onp.Array2D[np.int64])
assert_type(convolve2d(_py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(convolve2d(_i64_1d, _i64_1d), onp.Array2D[np.int64])
assert_type(convolve2d(_f32_1d, _f32_1d), onp.Array2D[np.float32])
assert_type(convolve2d(_f64_1d, _f64_1d), onp.Array2D[np.float64])
assert_type(convolve2d(_c64_1d, _c64_1d), onp.Array2D[np.complex64])
assert_type(convolve2d(_c128_1d, _c128_1d), onp.Array2D[np.complex128])
assert_type(convolve2d(_f32_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(convolve2d(_f64_2d, _c64_2d), onp.Array2D[Any])
assert_type(convolve2d(_u8_2d, [[0.25, 0.5]]), onp.Array2D[np.float64])
assert_type(convolve2d(_i8_2d, _py_i_2d), onp.Array2D[np.int64])
assert_type(convolve2d(_f64_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(convolve2d(_c128_2d, _f64_2d), onp.Array2D[np.complex128])
assert_type(convolve2d(xp.eye(3), xp.eye(3)), Array)

# correlate2d (same as convolve2d)

assert_type(correlate2d(_py_i_2d, _py_i_2d), onp.Array2D[np.int64])
assert_type(correlate2d(_py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(correlate2d(_i64_1d, _i64_1d), onp.Array2D[np.int64])
assert_type(correlate2d(_f32_1d, _f32_1d), onp.Array2D[np.float32])
assert_type(correlate2d(_f64_1d, _f64_1d), onp.Array2D[np.float64])
assert_type(correlate2d(_c64_1d, _c64_1d), onp.Array2D[np.complex64])
assert_type(correlate2d(_c128_1d, _c128_1d), onp.Array2D[np.complex128])
assert_type(correlate2d(_f32_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(correlate2d(_f64_2d, _c64_2d), onp.Array2D[Any])
assert_type(correlate2d(_u8_2d, [[0.25, 0.5]]), onp.Array2D[np.float64])
assert_type(correlate2d(_i8_2d, _py_i_2d), onp.Array2D[np.int64])
assert_type(correlate2d(_f64_2d, _c128_2d), onp.Array2D[np.complex128])
assert_type(correlate2d(_c128_2d, _f64_2d), onp.Array2D[np.complex128])
assert_type(correlate2d(xp.eye(3), xp.eye(3)), Array)

# fftconvolve

assert_type(fftconvolve(_py_i_1d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(fftconvolve(_py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(fftconvolve(_i64_1d, _i64_1d), onp.Array1D[np.float64])
assert_type(fftconvolve(_py_i_1d, _f32_1d), onp.ArrayND[np.float64])
assert_type(fftconvolve(_f32_1d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(fftconvolve(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(fftconvolve(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(fftconvolve(_c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(fftconvolve(_c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(fftconvolve(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float32]](fftconvolve(_f32_nd, _f32_nd))
assert_type(fftconvolve(_c128_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_subtype[onp.Array2D[np.float32]](fftconvolve(_f32_2d, _f32_nd))
assert_type(fftconvolve(_f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(fftconvolve(_f64_nd, _c64_nd), onp.ArrayND[Any])
assert_type(fftconvolve(_f64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(fftconvolve(_c128_1d, _f64_1d), onp.ArrayND[np.complex128])
assert_type(fftconvolve(xp.ones(3), xp.ones(3)), Array)

# oaconvolve

assert_type(oaconvolve(_py_i_1d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(oaconvolve(_py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(oaconvolve(_i64_1d, _i64_1d), onp.Array1D[np.float64])
assert_type(oaconvolve(_py_i_1d, _f32_1d), onp.ArrayND[np.float64])
assert_type(oaconvolve(_f32_1d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(oaconvolve(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(oaconvolve(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(oaconvolve(_c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(oaconvolve(_c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(oaconvolve(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float32]](oaconvolve(_f32_nd, _f32_nd))
assert_type(oaconvolve(_c128_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_subtype[onp.Array2D[np.float32]](oaconvolve(_f32_2d, _f32_nd))
assert_type(oaconvolve(_f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(oaconvolve(_f64_nd, _c64_nd), onp.ArrayND[Any])
assert_type(oaconvolve(_f64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(oaconvolve(_c128_1d, _f64_1d), onp.ArrayND[np.complex128])
assert_type(oaconvolve(xp.ones(3), xp.ones(3)), Array)

# deconvolve

assert_type(deconvolve(_py_i_1d, _py_i_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(deconvolve(_py_f_1d, _py_f_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(deconvolve(_i64_1d, _i64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(deconvolve(_f32_1d, _f32_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(deconvolve(_f64_1d, _f64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(deconvolve(_c64_1d, _c64_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]])
assert_type(deconvolve(_c128_1d, _c128_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]])
assert_type(deconvolve(_f80_1d, _f64_1d), tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]])
assert_type(deconvolve(_f64_1d, _f80_1d), tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]])
assert_type(deconvolve(_f64_1d, _c128_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]])
assert_type(deconvolve(_c160_1d, _f64_1d), tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]])
assert_type(deconvolve(_c64_1d, _c160_1d), tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]])
assert_type(deconvolve(_f80_1d, _c128_1d), tuple[onp.Array1D[Any], onp.Array1D[Any]])
assert_type(deconvolve(xp.ones(3), xp.ones(2)), tuple[Array, Array])

# correlation_lags

assert_type(correlation_lags(5, 3), onp.Array1D[np.int_])
assert_type(correlation_lags(5, 3, mode="valid"), onp.Array1D[np.int_])
assert_type(correlation_lags(5, 3, mode="same"), onp.Array1D[np.int_])
assert_type(correlation_lags(5, 3, mode="full"), onp.Array1D[np.int_])

# lfilter_zi

assert_type(lfilter_zi(_py_i_1d, _py_i_1d), onp.Array1D[np.float64])
assert_type(lfilter_zi(_py_f_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(lfilter_zi(_i16_1d, _i16_1d), onp.Array1D[np.float64])
assert_type(lfilter_zi(_i16_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(lfilter_zi(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(lfilter_zi(_f32_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(lfilter_zi(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(lfilter_zi(_f32_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(lfilter_zi(_c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(lfilter_zi(_c64_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(lfilter_zi(_c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(lfilter_zi(_py_f_1d, _py_f), onp.Array1D[np.float64])
assert_type(lfilter_zi(_f64, _f32_1d), onp.Array1D[np.float64])
assert_type(lfilter_zi(_f32_1d, _f64), onp.Array1D[np.float64])
assert_type(lfilter_zi(_f32_1d, _py_f), onp.Array1D[np.float32])
assert_type(lfilter_zi(_py_f, _f32_1d), onp.Array1D[np.float32])
assert_type(lfilter_zi(_c128_1d, _py_c), onp.Array1D[np.complex128])
assert_type(lfilter_zi(_py_c, _c128_1d), onp.Array1D[np.complex128])
assert_type(lfilter_zi(_c64_1d, _py_c), onp.Array1D[np.complex64])
assert_type(lfilter_zi(_py_c, _c64_1d), onp.Array1D[np.complex64])
assert_type(lfilter_zi(_f64_1d, _c64_1d), onp.Array1D[Any])
assert_type(lfilter_zi(xp.ones(3), xp.ones(3)), Array)
assert_type(lfilter_zi(1.0, xp.ones(3)), Array)

# lfiltic

assert_type(lfiltic(_py_i_1d, _py_i_1d, _py_i_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_py_f_1d, _py_f_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_i16_1d, _i16_1d, _i16_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_f32_1d, _f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(lfiltic(_f32_1d, _f32_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_f64_1d, _f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_f32_1d, _f32_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(lfiltic(_c64_1d, _c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(lfiltic(_c64_1d, _c64_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(lfiltic(_c128_1d, _c128_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(lfiltic(_py_f, _f32_1d, _f32_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_f32_1d, _py_f, _f32_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_f32, _f32_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(lfiltic(_f32, _f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(lfiltic(_py_c, _c64_1d, _c64_1d), onp.Array1D[np.complex128])
assert_type(lfiltic(_c64_1d, _py_c, _c64_1d), onp.Array1D[np.complex128])
assert_type(lfiltic(_c64, _c64_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(lfiltic(_c64, _c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(lfiltic(_f32_1d, _c64, _f32_1d), onp.Array1D[np.complex64])
assert_type(lfiltic(_f32, _f32_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(lfiltic(_f64_1d, _f32_1d, _f32), onp.Array1D[np.float64])
assert_type(lfiltic(_f32_1d, _f64_1d, _f32), onp.Array1D[np.float64])
assert_type(lfiltic(_f32_1d, _f32_1d, _py_f), onp.Array1D[np.float64])
assert_type(lfiltic(_f32_1d, _f32_1d, _f32, _f32), onp.Array1D[np.float32])
assert_type(lfiltic(_f32_1d, _f32_1d, _py_c), onp.Array1D[np.complex128])
assert_type(lfiltic(_f32_1d, _f32_1d, _c64, _f32), onp.Array1D[np.complex64])
assert_type(lfiltic(_f16_1d, _f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(lfiltic(_f16_1d, _f16_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(lfiltic(_f64_1d, _c64_1d, _f64_1d), onp.Array1D[Any])
assert_type(lfiltic(xp.ones(3), xp.ones(3), xp.ones(2)), Array)

# lfilter

assert_type(lfilter(_py_i_1d, _py_i_1d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_py_f_1d, _py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_i16_1d, _i16_1d, _i16_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_f32_1d, _f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(lfilter(_f32_1d, _f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_f64_1d, _f64_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_f32_1d, _f32_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(lfilter(_c64_1d, _c64_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(lfilter(_c64_1d, _c64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(lfilter(_c128_1d, _c128_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(lfilter(_py_f, _f32_1d, _f32_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_py_f, _f32_1d, _f32_1d, zi=_f64_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(lfilter(_f32_1d, _py_f, _f32_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_f32_1d, _py_f, _f32_1d, zi=_f64_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(lfilter(_f32, _f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(lfilter(_f32, _f32_1d, _f64_1d, zi=_f64_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(lfilter(_f32, _f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(lfilter(_f32, _f32_1d, _f32_1d, zi=_f32_1d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(lfilter(_py_c, _c64_1d, _c64_1d), onp.ArrayND[np.complex128])
assert_type(lfilter(_py_c, _c64_1d, _c64_1d, zi=_c128_1d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(lfilter(_c64_1d, _py_c, _c64_1d), onp.ArrayND[np.complex128])
assert_type(lfilter(_c64_1d, _py_c, _c64_1d, zi=_c128_1d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(lfilter(_c64, _c64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(lfilter(_c64, _c64_1d, _c128_1d, zi=_c128_1d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(lfilter(_c64, _c64_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(lfilter(_c64, _c64_1d, _c64_1d, zi=_c64_1d), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(lfilter(_f32_1d, _c64, _f32_1d), onp.ArrayND[np.complex64])
assert_type(lfilter(_f32_1d, _c64, _f32_1d, zi=_c64_1d), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(lfilter(_f32, _f32_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(lfilter(_f32, _f32_1d, _c64_1d, zi=_c64_1d), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(lfilter(_f16_1d, _f32_1d, _f32_1d, zi=_f32_1d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(lfilter(_f16_1d, _f16_1d, _f32_1d, zi=_f32_1d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(lfilter(_f64_1d, _c64_1d, _f64_1d), onp.ArrayND[Any])
assert_type(lfilter(_f64_1d, _c64_1d, _f64_1d, zi=_c128_1d), tuple[onp.ArrayND[Any], onp.ArrayND[Any]])
assert_type(lfilter(xp.ones(3), 1.0, xp.ones(9)), Array)
assert_type(lfilter(xp.ones(3), xp.ones(3), xp.ones(9), zi=xp.ones(2)), tuple[Array, Array])

# filtfilt

assert_type(filtfilt(_py_i_1d, _py_i_1d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_py_f_1d, _py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_i16_1d, _i16_1d, _i16_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_f32_1d, _f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(filtfilt(_f32_1d, _f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_f64_1d, _f64_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_f32_1d, _f32_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(filtfilt(_c64_1d, _c64_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(filtfilt(_c64_1d, _c64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(filtfilt(_c128_1d, _c128_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(filtfilt(_py_f, _f32_1d, _f32_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_f32_1d, _py_f, _f32_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_f32, _f32_1d, _f64_1d), onp.ArrayND[np.float64])
assert_type(filtfilt(_f32, _f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(filtfilt(_py_c, _c64_1d, _c64_1d), onp.ArrayND[np.complex128])
assert_type(filtfilt(_c64_1d, _py_c, _c64_1d), onp.ArrayND[np.complex128])
assert_type(filtfilt(_c64, _c64_1d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(filtfilt(_c64, _c64_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(filtfilt(_f32_1d, _c64, _f32_1d), onp.ArrayND[np.complex64])
assert_type(filtfilt(_f32, _f32_1d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(filtfilt(_f16_1d, _f32_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(filtfilt(_f16_1d, _f16_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(filtfilt(_f64_1d, _c64_1d, _f64_1d), onp.ArrayND[Any])
assert_type(filtfilt(xp.ones(3), 1.0, xp.ones(12)), Array)

# sosfilt_zi

assert_type(sosfilt_zi(_py_i_2d), onp.Array2D[np.float64])
assert_type(sosfilt_zi(_py_f_2d), onp.Array2D[np.float64])
assert_type(sosfilt_zi(_i16_2d), onp.Array2D[np.float64])
assert_type(sosfilt_zi(_f32_2d), onp.Array2D[np.float32])
assert_type(sosfilt_zi(_f64_2d), onp.Array2D[np.float64])
assert_type(sosfilt_zi(_py_c_2d), onp.Array2D[np.complex128])
assert_type(sosfilt_zi(xp.ones((1, 6))), Array)

# sosfiltfilt

assert_type(sosfiltfilt(_py_i_2d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(sosfiltfilt(_py_f_2d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(sosfiltfilt(_i16_2d, _i16_1d), onp.ArrayND[np.float64])
assert_type(sosfiltfilt(_f32_2d, _f32_1d), onp.ArrayND[np.float32])
assert_type(sosfiltfilt(_f32_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(sosfiltfilt(_f64_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(sosfiltfilt(_f32_2d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(sosfiltfilt(_c64_2d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(sosfiltfilt(_c64_2d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(sosfiltfilt(_c128_2d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(sosfiltfilt(_f64_2d, _c64_1d), onp.ArrayND[Any])
assert_type(sosfiltfilt(xp.ones((1, 6)), xp.ones(12)), Array)

# order_filter

assert_type(order_filter(_py_i_1d, _i16_2d, 0), onp.ArrayND[np.int_])
assert_type(order_filter(_py_f_1d, _i16_2d, 0), onp.ArrayND[np.float64])
assert_type(order_filter(_i16_1d, _i16_2d, 0), onp.Array1D[np.int16])
assert_type(order_filter(_f32_1d, _i16_2d, 0), onp.Array1D[np.float32])
assert_type(order_filter(_f64_1d, _i16_2d, 0), onp.Array1D[np.float64])

assert_type(order_filter(_py_i_2d, _i16_2d, 0), onp.ArrayND[np.int_])
assert_type(order_filter(_py_f_2d, _i16_2d, 0), onp.ArrayND[np.float64])
assert_type(order_filter(_i16_2d, _i16_2d, 0), onp.Array2D[np.int16])
assert_type(order_filter(_f32_2d, _i16_2d, 0), onp.Array2D[np.float32])
assert_type(order_filter(_f64_2d, _i16_2d, 0), onp.Array2D[np.float64])

assert_type(order_filter(_py_f_2d, _f64_2d, 0), onp.ArrayND[np.float64])
assert_type(order_filter(_i16_2d, _f64_2d, 0), onp.Array2D[np.int16])
assert_type(order_filter(_f64_2d, _f64_2d, 0), onp.Array2D[np.float64])
assert_type(order_filter([0.25, 0.5, 1.5], _f64_1d, 0), onp.ArrayND[np.float64])
assert_type(order_filter(_f64_2d, _f64_2d, _i64), onp.Array2D[np.float64])
assert_type(order_filter(xp.eye(3), xp.ones((3, 3)), 1), Array)

# medfilt

assert_type(medfilt(_py_i_1d), onp.ArrayND[np.int_])
assert_type(medfilt(_py_f_1d), onp.ArrayND[np.float64])
assert_type(medfilt(_i16_1d), onp.Array1D[np.int16])
assert_type(medfilt(_f32_1d), onp.Array1D[np.float32])
assert_type(medfilt(_f64_1d), onp.Array1D[np.float64])

assert_type(medfilt(_py_i_2d), onp.ArrayND[np.int_])
assert_type(medfilt(_py_f_2d), onp.ArrayND[np.float64])
assert_type(medfilt(_i16_2d), onp.Array2D[np.int16])
assert_type(medfilt(_f32_2d), onp.Array2D[np.float32])
assert_type(medfilt(_f64_2d), onp.Array2D[np.float64])
assert_type(medfilt([0.25, 0.5, 1.5]), onp.ArrayND[np.float64])
assert_type(medfilt(_f64_2d, _i64), onp.Array2D[np.float64])
assert_type(medfilt(xp.ones(3), 3), Array)

# medfilt2d

assert_type(medfilt2d(_py_i_2d), onp.Array2D[np.int_])
assert_type(medfilt2d(_py_f_2d), onp.Array2D[np.float64])
assert_type(medfilt2d(_u8_2d), onp.Array2D[np.uint8])
assert_type(medfilt2d(_f32_2d), onp.Array2D[np.float32])
assert_type(medfilt2d(_f64_2d), onp.Array2D[np.float64])
assert_type(medfilt2d(_f64_2d, _i64), onp.Array2D[np.float64])
assert_type(medfilt2d(xp.eye(3)), Array)

# wiener

assert_type(wiener(_py_i_1d), onp.ArrayND[np.float64])
assert_type(wiener(_py_f_1d), onp.ArrayND[np.float64])
assert_type(wiener(_u8_1d), onp.ArrayND[np.float64])
assert_type(wiener(_f32_1d), onp.ArrayND[np.float64])
assert_type(wiener(_f64_1d), onp.ArrayND[np.float64])
assert_type(wiener(_f80_1d), onp.ArrayND[np.longdouble])
assert_type(wiener(_c128_1d), onp.ArrayND[np.complex128])
assert_type(wiener(_c160_1d), onp.ArrayND[np.clongdouble])
assert_type(wiener(_f64_1d, _i64), onp.ArrayND[np.float64])
assert_type(wiener(xp.eye(3)), Array)

# hilbert

assert_type(hilbert(_py_i_1d), onp.Array1D[np.complex128])
assert_type(hilbert(_py_f_1d), onp.Array1D[np.complex128])
assert_type(hilbert(_bool_1d), onp.Array1D[np.complex128])
assert_type(hilbert(_u8_1d), onp.Array1D[np.complex128])
assert_type(hilbert(_f16_1d), onp.Array1D[np.complex64])
assert_type(hilbert(_f32_1d), onp.Array1D[np.complex64])
assert_type(hilbert(_f64_1d), onp.Array1D[np.complex128])
assert_type(hilbert(_f64_1d, _i64), onp.Array1D[np.complex128])
assert_type(hilbert(_f80_1d), onp.Array1D[np.clongdouble])

assert_type(hilbert(_py_i_2d), onp.Array2D[np.complex128])
assert_type(hilbert(_py_f_2d), onp.Array2D[np.complex128])
assert_type(hilbert(_u8_2d), onp.Array2D[np.complex128])
assert_type(hilbert(_f16_2d), onp.Array2D[np.complex64])
assert_type(hilbert(_f32_2d), onp.Array2D[np.complex64])
assert_type(hilbert(_f64_2d), onp.Array2D[np.complex128])
assert_type(hilbert(_f80_2d), onp.Array2D[np.clongdouble])

assert_type(hilbert(_u8_nd), onp.ArrayND[np.complex128])
assert_type(hilbert(_f16_nd), onp.ArrayND[np.complex64])
assert_type(hilbert(_f32_nd), onp.ArrayND[np.complex64])
assert_type(hilbert(_f64_nd), onp.ArrayND[np.complex128])
assert_type(hilbert(_f80_nd), onp.ArrayND[np.clongdouble])
assert_type(hilbert(_py_f_3d), onp.Array3D[np.complex128])
assert_type(hilbert(xp.ones(3)), Array)

# hilbert2

assert_type(hilbert2(_py_i_2d), onp.Array2D[np.complex128])
assert_type(hilbert2(_py_f_2d), onp.Array2D[np.complex128])
assert_type(hilbert2(_u8_2d), onp.Array2D[np.complex128])
assert_type(hilbert2(_f16_2d), onp.Array2D[np.complex64])
assert_type(hilbert2(_f32_2d), onp.Array2D[np.complex64])
assert_type(hilbert2(_f64_2d), onp.Array2D[np.complex128])
assert_type(hilbert2(_f80_2d), onp.Array2D[np.clongdouble])
assert_type(hilbert2(_f_2d), onp.ArrayND[np.complex128 | Any, tuple[int, int, *tuple[Any, ...]] | tuple[Any, ...]])
assert_type(hilbert2(_f32_list_2d), onp.Array2D[np.complex64])
assert_type(hilbert2(_f64_3d), onp.Array3D[np.complex128])
assert_type(hilbert2(_f80_list_2d), onp.Array2D[np.clongdouble])
assert_type(hilbert2(_f32_nd), onp.ArrayND[np.complex64])
hilbert2([[1j, 2j]])  # type: ignore[list-item] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[no-matching-overload]
assert_type(hilbert2(xp.eye(3)), Array)

# detrend

assert_type(detrend(_py_i_1d), onp.ArrayND[np.float64])
assert_type(detrend(_f64_1d), onp.ArrayND[np.float64])
assert_type(detrend(_f16_1d), onp.ArrayND[np.float64])
assert_type(detrend(_f32_1d), onp.ArrayND[np.float32])
assert_type(detrend(_c64_1d), onp.ArrayND[np.complex64])
assert_type(detrend(_c128_1d), onp.ArrayND[np.complex128])
assert_type(detrend(_f64_1d, type="l"), onp.ArrayND[np.float64])
assert_type(detrend(_f64_1d, type="c"), onp.ArrayND[np.float64])
assert_type(detrend(xp.ones(3)), Array)

# unique_roots

assert_type(unique_roots(_py_f_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.int_]])
assert_type(unique_roots(_f64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.int_]])
assert_type(unique_roots(_py_i_1d), tuple[onp.Array1D[np.int_], onp.Array1D[np.int_]])
assert_type(unique_roots(_c128_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.int_]])
assert_type(unique_roots(_py_i_1d, rtype="avg"), tuple[onp.Array1D[Any], onp.Array1D[np.int_]])
assert_subtype[tuple[onp.Array1D[Any], onp.Array1D[np.int_]]](unique_roots(_py_fc_1d))
assert_type(unique_roots(xp.ones(3)), tuple[Array, Array])

# residue

assert_type(
    residue(_f64_1d, _f64_1d),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64]],
)
assert_type(
    residue(_c128_1d, _f64_1d),
    tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]],
)
assert_type(
    residue(_f64_1d, _c128_1d),
    tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]],
)
assert_type(
    residue(_py_f, _f64_1d),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64]],
)
assert_subtype[tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]]](
    residue(_py_fc_1d, _f64_1d)
)
assert_type(residue(xp.ones(2), xp.ones(3)), tuple[Array, Array, Array])

# residuez

assert_type(
    residuez(_f64_1d, _f64_1d),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64]],
)
assert_type(
    residuez(_c128_1d, _f64_1d),
    tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]],
)
assert_type(
    residuez(_f64_1d, _c128_1d),
    tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]],
)
assert_type(
    residuez(_py_f, _f64_1d),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64]],
)
assert_subtype[tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]]](
    residuez(_py_fc_1d, _f64_1d)
)
assert_type(residuez(xp.ones(2), xp.ones(3)), tuple[Array, Array, Array])

# invres

assert_type(invres(_f64_1d, _f64_1d, _f64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(invres(_c128_1d, _f64_1d, _f64_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]])
assert_type(invres(_f64_1d, _f64_1d, _c128_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]])
assert_type(invres(_f64_1d, _c128_1d, _f64_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]])
assert_type(invres(_py_f, _py_f, _py_f), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(invres(_py_c, _py_c, _py_f), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]])
assert_type(invres(_f64_c128_1d, _f64_c128_1d, _f64_1d), tuple[onp.Array1D[Any], onp.Array1D[Any]])
assert_type(invres(xp.ones(2), xp.ones(2), xp.ones(1)), tuple[Array, Array])

# invresz

assert_type(invresz(_f64_1d, _f64_1d, _f64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(invresz(_c128_1d, _f64_1d, _f64_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]])
assert_type(invresz(_f64_1d, _f64_1d, _c128_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]])
assert_type(invresz(_f64_1d, _c128_1d, _f64_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]])
assert_type(invresz(_py_f, _py_f, _py_f), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(invresz(_py_c, _py_c, _py_f), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]])
assert_type(invresz(_f64_c128_1d, _f64_c128_1d, _f64_1d), tuple[onp.Array1D[Any], onp.Array1D[Any]])
assert_type(invresz(xp.ones(2), xp.ones(2), xp.ones(1)), tuple[Array, Array])

# resample

assert_type(resample(_py_i_1d, 1), onp.ArrayND[np.float64])
assert_type(resample(_py_f_1d, 1), onp.ArrayND[np.float64])
assert_type(resample(_i8_1d, 1), onp.Array1D[np.float64])
assert_type(resample(_f16_1d, 1), onp.Array1D[np.float32])
assert_type(resample(_f32_1d, 1), onp.Array1D[np.float32])
assert_type(resample(_f64_1d, 1), onp.Array1D[np.float64])
assert_type(resample(_f80_1d, 1), onp.Array1D[npc.floating80])
assert_type(resample(_c64_1d, 1), onp.Array1D[np.complex64])
assert_type(resample(_c128_1d, 1), onp.Array1D[np.complex128])
assert_type(resample(_c160_1d, 1), onp.Array1D[npc.complexfloating160])

assert_type(resample(_py_i_2d, 1), onp.ArrayND[np.float64])
assert_type(resample(_f64_nd, 1), onp.ArrayND[np.float64])
assert_type(resample(_i8_2d, 1), onp.Array2D[np.float64])
assert_type(resample(_f16_2d, 1), onp.Array2D[np.float32])
assert_type(resample(_f32_2d, 1), onp.Array2D[np.float32])
assert_type(resample(_f64_2d, 1), onp.Array2D[np.float64])
assert_type(resample(_f80_2d, 1), onp.Array2D[npc.floating80])
assert_type(resample(_c64_2d, 1), onp.Array2D[np.complex64])
assert_type(resample(_c128_2d, 1), onp.Array2D[np.complex128])
assert_type(resample(_c160_2d, 1), onp.Array2D[npc.complexfloating160])

assert_type(resample(_f64_nd, 1, _f64_1d), tuple[onp.ArrayND[np.float64], onp.Array1D[np.float64]])
assert_type(resample(_c128_nd, 1), onp.ArrayND[np.complex128])
assert_type(resample(_c128_nd, 1, _f64_1d), tuple[onp.ArrayND[np.complex128], onp.Array1D[np.float64]])
assert_type(resample(_py_c_1d, 1), onp.ArrayND[np.complex128])
assert_type(resample(_py_c_1d, 1, _f64_1d), tuple[onp.ArrayND[np.complex128], onp.Array1D[np.float64]])
assert_type(resample(_f32_1d, 1, window="hann"), onp.ArrayND[Any, _WA])
assert_type(resample(_f64_1d, 1, window="hann"), onp.Array1D[np.float64])
assert_type(resample(_f32_1d, 1, _f64_1d, window="hann"), tuple[onp.ArrayND[Any, _WA], onp.Array1D[np.float64]])
assert_type(resample(_f32_1d, _i64), onp.ArrayND[Any, _WA])
assert_subtype[onp.Array2D[Any]](resample(_f32_list_2d, 3))
assert_type(resample(_f32_1d, 1, _f64_1d), tuple[onp.Array1D[np.float32], onp.Array1D[np.float64]])
assert_type(resample(_i8_1d, 1, _f64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(resample(_f16_1d, 1, _f64_1d), tuple[onp.Array1D[np.float32], onp.Array1D[np.float64]])
assert_type(resample(_py_f_1d, 1, _f64_1d), tuple[onp.ArrayND[np.float64], onp.Array1D[np.float64]])
assert_type(resample(xp.ones(4), 2), Array)
assert_type(resample(xp.ones(4), 2, xp.linspace(0, 1, 4)), tuple[Array, Array])

# resample_poly

assert_type(resample_poly(_py_i_1d, 1, 1), onp.Array1D[np.float64])
assert_type(resample_poly(_py_f_1d, 1, 1), onp.Array1D[np.float64])
assert_type(resample_poly(_i8_1d, 1, 1), onp.Array1D[np.float64])
assert_type(resample_poly(_f16_1d, 1, 1), onp.Array1D[np.float32])
assert_type(resample_poly(_f32_1d, 1, 1), onp.Array1D[np.float32])
assert_type(resample_poly(_f64_1d, 1, 1), onp.Array1D[np.float64])
# pyrefly: ignore [no-matching-overload]
resample_poly(_f80_1d, 1, 1)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(resample_poly(_c64_1d, 1, 1), onp.Array1D[np.complex64])
assert_type(resample_poly(_c128_1d, 1, 1), onp.Array1D[np.complex128])
# pyrefly: ignore [no-matching-overload]
resample_poly(_c160_1d, 1, 1)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]

assert_type(resample_poly(_py_i_2d, 1, 1), onp.ArrayND[np.float64])
assert_type(resample_poly(_f64_nd, 1, 1), onp.ArrayND[np.float64])
assert_type(resample_poly(_i8_2d, 1, 1), onp.Array2D[np.float64])
assert_type(resample_poly(_f16_2d, 1, 1), onp.Array2D[np.float32])
assert_type(resample_poly(_f32_2d, 1, 1), onp.Array2D[np.float32])
# pyrefly: ignore [no-matching-overload]
resample_poly(_f80_2d, 1, 1)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(resample_poly(_f64_2d, 1, 1), onp.Array2D[np.float64])
assert_type(resample_poly(_c64_2d, 1, 1), onp.Array2D[np.complex64])
assert_type(resample_poly(_c128_2d, 1, 1), onp.Array2D[np.complex128])
# pyrefly: ignore [no-matching-overload]
resample_poly(_c160_2d, 1, 1)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]

assert_type(resample_poly(_py_c_1d, 1, 1), onp.Array1D[np.complex128])
assert_type(resample_poly(_py_c_2d, 1, 1), onp.ArrayND[np.complex128])

assert_type(resample_poly(_f64_1d, 1, 1, window=_f64_1d), onp.Array1D[np.float64])
assert_type(resample_poly(_f64_1d, 1, 1, window=[1.0, 2.0, 3.0]), onp.Array1D[np.float64])
assert_type(resample_poly(_f64_1d, 1, 1, padtype="smooth"), onp.Array1D[np.float64])
assert_type(resample_poly(_f64_1d, 1, 2, window=_c128_1d), onp.ArrayND[Any, _WA])
assert_type(resample_poly(_f32_1d, 1, 2, window=_f32_1d), onp.Array1D[np.float32])
assert_type(resample_poly(_f32_1d, 1, 2, window=_f64_1d), onp.Array1D[np.float64])
assert_type(resample_poly(_f64_1d, _i64, _i64), onp.Array1D[np.float64])
assert_type(resample_poly(xp.ones(9), 2, 3), Array)

# sosfilt

assert_type(sosfilt(_py_i_2d, _py_i_1d), onp.ArrayND[np.float64])
assert_type(sosfilt(_py_f_2d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(sosfilt(_i16_2d, _i16_1d), onp.ArrayND[np.float64])
assert_type(sosfilt(_f32_2d, _f32_1d), onp.ArrayND[np.float32])
assert_type(sosfilt(_f64_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(sosfilt(_c64_2d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(sosfilt(_c128_2d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(sosfilt(_f64_2d, _f80_1d), onp.ArrayND[Any])

assert_type(sosfilt(_f64_2d, _f64_1d, zi=_f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(sosfilt(_f32_2d, _f32_1d, zi=_f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(sosfilt(_c128_2d, _c128_1d, zi=_c128_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(sosfilt(_c64_2d, _c64_1d, zi=_c64_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(sosfilt(_f64_2d, _f80_1d, zi=_f64_nd), tuple[onp.ArrayND[Any], onp.ArrayND[Any]])
assert_type(sosfilt(_f32_2d, _f64_1d), onp.ArrayND[np.float64])
assert_type(sosfilt(_c64_2d, _c128_1d), onp.ArrayND[np.complex128])
assert_type(sosfilt(_f32_2d, _c64_1d), onp.ArrayND[np.complex64])
assert_type(sosfilt(_f32_2d, _f64_1d, zi=_f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(sosfilt(_f16_2d, _f32_1d, zi=_f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(sosfilt(_c64_2d, _c128_1d, zi=_c128_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(sosfilt(_f32_2d, _c64_1d, zi=_c64_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(sosfilt(xp.ones((1, 6)), xp.ones(9)), Array)
assert_type(sosfilt(xp.ones((1, 6)), xp.ones(9), zi=xp.ones((1, 2))), tuple[Array, Array])

# decimate

assert_type(decimate(_py_i_1d, 2), onp.ArrayND[np.float64])
assert_type(decimate(_f64_1d, 2), onp.ArrayND[np.float64])
assert_type(decimate(_f64_1d, _i64, _i64), onp.ArrayND[np.float64])
assert_type(decimate(_f32_1d, 2), onp.ArrayND[np.float32])
assert_type(decimate(_c128_1d, 2), onp.ArrayND[np.complex128])
assert_type(decimate(_c64_1d, 2), onp.ArrayND[np.complex64])
assert_type(decimate(_f80_1d, 2), onp.ArrayND[npc.floating80])
assert_type(decimate(_num_1d, 2), onp.ArrayND[Any])
assert_type(decimate(_f64_1d, 2, ftype=_dlti), onp.ArrayND[Any])
assert_type(decimate(_c128_1d, 2, ftype=_dlti), onp.ArrayND[np.complex128])

# vectorstrength

assert_type(vectorstrength(_f64_1d, 1.0), tuple[np.float64, np.float64])
assert_type(vectorstrength(_f32, _i64), tuple[np.float64, np.float64])
assert_type(vectorstrength(_f64_1d, _f64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(vectorstrength(_f64_1d, _f32), tuple[np.float64 | Any, np.float64 | Any])
assert_type(vectorstrength(_f64_1d, _f32_1d), tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.float64 | Any]])
assert_type(vectorstrength(_f64_1d, [1, 2.5]), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(vectorstrength(_f64_1d, _i64_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(vectorstrength(xp.ones(3), 1.0), tuple[Array, Array])

# envelope

assert_type(envelope(_f16_1d), onp.Array2D[np.float32])
assert_type(envelope(_f16_2d), onp.Array3D[np.float32])
assert_type(envelope(_f32_1d), onp.Array2D[np.float32])
assert_type(envelope(_f32_2d), onp.Array3D[np.float32])
assert_type(envelope(_f64_1d), onp.Array2D[np.float64])
assert_type(envelope(_f64_2d), onp.Array3D[np.float64])
assert_type(envelope(_c64_1d, residual="all"), onp.Array2D[np.complex64])
assert_type(envelope(_c128_2d, residual="all"), onp.Array3D[np.complex128])
assert_type(envelope(_f16_1d, residual=None), onp.Array1D[np.float32])
assert_type(envelope(_f16_2d, residual=None), onp.Array2D[np.float32])
assert_type(envelope(_f32_1d, residual=None), onp.Array1D[np.float32])
assert_type(envelope(_f64_1d, residual=None), onp.Array1D[np.float64])
assert_type(envelope(_f64_2d, residual=None), onp.Array2D[np.float64])
assert_type(envelope(_f80_1d, residual=None), onp.Array1D[npc.floating80])
assert_type(envelope(_c64_1d, residual=None), onp.Array1D[np.float32])
assert_type(envelope(_c64_2d, residual=None), onp.Array2D[np.float32])
assert_type(envelope(_c128_1d, residual=None), onp.Array1D[np.float64])
assert_type(envelope(_c128_2d, residual=None), onp.Array2D[np.float64])
assert_type(envelope(_c160_1d, residual=None), onp.Array1D[np.longdouble])
assert_type(envelope(_i64_1d), onp.ArrayND[np.float64])
assert_type(envelope(_i64_1d, residual=None), onp.Array1D[np.float64])
assert_subtype[onp.ArrayND[np.float64]](envelope(_f64_nd))
assert_subtype[onp.ArrayND[np.float32]](envelope(_f16_nd))
assert_type(envelope(_f16_3d), onp.ArrayND[np.float32])
assert_type(envelope(_f64_3d), onp.ArrayND[np.float64])
assert_type(envelope(xp.ones(9)), Array)
