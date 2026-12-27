# type-tests for `signal/_short_time_fft.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.signal import ShortTimeFFT, closest_STFT_dual_window

###

_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_c128_1d: onp.Array1D[np.complex128]
_i64: np.int64
_i64_1d: onp.Array1D[np.int64]
_i64_3d: onp.Array3D[np.int64]

def _detr_f32(x: onp.ArrayND[np.float32], /) -> onp.ArrayND[np.float32]: ...

###
# ShortTimeFFT.from_window / from_dual / from_win_equals_dual

_stft_f64_1 = ShortTimeFFT.from_window("hann", 1.0, 64, 32)
_stft_f64_2 = ShortTimeFFT.from_window("hann", 1.0, 64, 32, fft_mode="twosided")
assert_type(_stft_f64_1, ShortTimeFFT[np.float64, np.float64])
assert_type(_stft_f64_2, ShortTimeFFT[np.float64, np.complex128])

_stft_c128_1 = ShortTimeFFT(_c128_1d, hop=32, fs=1.0)
_stft_c128_2 = ShortTimeFFT(_c128_1d, hop=32, fs=1.0, fft_mode="twosided")
assert_type(_stft_c128_1, ShortTimeFFT[np.complex128, np.float64])
assert_type(_stft_c128_2, ShortTimeFFT[np.complex128, np.complex128])
assert_type(ShortTimeFFT(_f32_1d, 32, 1.0, dual_win=_f64_1d), ShortTimeFFT[np.float32, np.float64])
assert_type(ShortTimeFFT(_f64_1d, _i64, 1.0), ShortTimeFFT[np.float64, np.float64])
assert_type(ShortTimeFFT.from_window("hann", 1.0, 64, _i64), ShortTimeFFT[np.float64, np.float64])

assert_type(ShortTimeFFT.from_dual(_f32_1d, 1, 1.0), ShortTimeFFT[np.float32, np.float64])
assert_type(ShortTimeFFT.from_dual(_f32_1d, 1, 1.0, fft_mode="twosided"), ShortTimeFFT[np.float32, np.complex128])
assert_type(ShortTimeFFT.from_win_equals_dual(_f32_1d, 1, 1.0), ShortTimeFFT[np.float32, np.float64])
assert_type(ShortTimeFFT.from_win_equals_dual(_f32_1d, 1, 1.0, fft_mode="twosided"), ShortTimeFFT[np.float32, np.complex128])

###
# properties

assert_type(_stft_f64_1.win, onp.Array1D[np.float64])
assert_type(_stft_f64_1.dual_win, onp.Array1D[np.float64])
assert_type(_stft_f64_1.hop, int)
assert_type(_stft_f64_1.f, onp.Array1D[np.float64])
assert_type(_stft_f64_1.invertible, bool)
assert_type(_stft_f64_1.f_pts, int)
assert_type(_stft_f64_1.m_num, int)
assert_type(_stft_f64_1.delta_t, float)
assert_type(_stft_f64_1.delta_f, float)

###
# t / k_max / p_range / upper_border_begin / lower_border_end

assert_type(_stft_f64_1.t(128), onp.Array1D[np.float64])
assert_type(_stft_f64_1.k_max(128), int)
assert_type(_stft_f64_1.p_num(128), int)
assert_type(_stft_f64_1.p_range(128), tuple[int, int])
assert_type(_stft_f64_1.upper_border_begin(128), tuple[int, int])
assert_type(_stft_f64_1.lower_border_end, tuple[int, int])

###
# stft

assert_type(_stft_f64_1.stft(_i64_1d), onp.Array2D[np.complex128])
assert_type(_stft_f64_1.stft(_f64_2d), onp.Array3D[np.complex128])
assert_type(_stft_f64_1.stft(_i64_3d), onp.ArrayND[np.complex128])
assert_subtype[onp.ArrayND[np.complex128]](_stft_f64_1.stft(_f64_nd))

###
# stft_detrend

assert_type(_stft_f64_1.stft_detrend(_i64_1d, "constant"), onp.Array2D[np.complex128])
assert_type(_stft_f64_1.stft_detrend(_f64_2d, None), onp.Array3D[np.complex128])
assert_type(_stft_f64_1.stft_detrend(_i64_3d, None), onp.ArrayND[np.complex128])
assert_subtype[onp.ArrayND[np.complex128]](_stft_f64_1.stft_detrend(_f64_nd, None))
assert_type(_stft_f64_1.stft_detrend(_f32_1d, _detr_f32), onp.Array2D[np.complex128])

###
# spectrogram

assert_type(_stft_f64_1.spectrogram(_i64_1d), onp.Array2D[np.float64])
assert_type(_stft_f64_1.spectrogram(_i64_1d, _i64_1d), onp.Array2D[np.complex128])
assert_type(_stft_f64_1.spectrogram(_f64_2d), onp.Array3D[np.float64])
assert_type(_stft_f64_1.spectrogram(_f64_2d, _f64_2d), onp.Array3D[np.complex128])
assert_type(_stft_f64_1.spectrogram(_i64_3d), onp.ArrayND[np.float64])
assert_type(_stft_f64_1.spectrogram(_i64_3d, _i64_3d), onp.ArrayND[np.complex128])
assert_subtype[onp.ArrayND[np.float64]](_stft_f64_1.spectrogram(_f64_nd))
assert_subtype[onp.ArrayND[np.complex128]](_stft_f64_1.spectrogram(_f64_nd, _f64_nd))
assert_subtype[onp.ArrayND[np.complex128]](_stft_f64_1.spectrogram(_f64_1d, _f64_nd))
assert_type(_stft_f64_1.spectrogram(_f32_1d, detr=_detr_f32), onp.Array2D[np.float64])

###
# istft

assert_type(_stft_f64_1.istft(_i64_3d), onp.ArrayND[np.float64])
assert_type(_stft_f64_2.istft(_f64_2d), onp.ArrayND[np.complex128])
assert_type(_stft_c128_1.istft(_f64_2d), onp.ArrayND[np.float64])
assert_type(_stft_c128_2.istft(_f64_2d), onp.ArrayND[np.complex128])

###
# extent

assert_type(_stft_f64_1.extent(128), tuple[float, float, float, float])

###
# closest_STFT_dual_window

assert_type(closest_STFT_dual_window(_f64_1d, 32, scaled=True), tuple[onp.Array1D[np.float64], np.float64])
assert_type(closest_STFT_dual_window(_f64_1d, 32, scaled=False), tuple[onp.Array1D[np.float64], float])
assert_type(closest_STFT_dual_window(_f64_1d, _i64), tuple[onp.Array1D[np.float64], np.float64])
assert_type(closest_STFT_dual_window(_f32_1d, 32, _f64_1d), tuple[onp.Array1D[Any], Any])
