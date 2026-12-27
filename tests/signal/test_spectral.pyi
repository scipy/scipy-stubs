# type-tests for `signal/_spectral_py.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array

from scipy.signal import check_COLA, check_NOLA, coherence, csd, istft, lombscargle, periodogram, spectrogram, stft, welch

###

type _F64_1D = onp.Array1D[np.float64]
type _F32_ND = onp.ArrayND[np.float32]
type _F64_ND = onp.ArrayND[np.float64]
type _F80_ND = onp.ArrayND[np.float96 | np.float128]
type _C64_ND = onp.ArrayND[np.complex64]
type _C128_ND = onp.ArrayND[np.complex128]
type _C160_ND = onp.ArrayND[np.complex192 | np.complex256]

###

_i64: np.int64
_f32: np.float32

_i16_1d: onp.Array1D[np.int16]
_i64_1d: onp.Array1D[np.int64]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f80_1d: onp.Array1D[np.float96 | np.float128]
_c64_1d: onp.Array1D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]
_c64_c128_2d: onp.Array2D[np.complex64 | np.complex128]
_c160_1d: onp.Array1D[np.complex192 | np.complex256]
_num_1d: onp.Array1D[npc.number]

###

# lombscargle

assert_type(lombscargle(_i64_1d, _i64_1d, _i64_1d), _F64_1D)
assert_type(lombscargle(_f32_1d, _f32_1d, _f32_1d), _F64_1D)
assert_type(lombscargle(_f64_1d, _f64_1d, _f64_1d), _F64_1D)
assert_type(lombscargle(_f64_1d, _f64_1d, _f64_1d, normalize="amplitude"), onp.Array1D[np.complex128])
assert_type(lombscargle(xp.linspace(0, 1, 3), xp.ones(3), xp.ones(2)), Array)

# periodogram

assert_type(periodogram(_i64_1d), tuple[_F64_1D, _F64_ND])
assert_type(periodogram(_i16_1d), tuple[_F64_1D, _F32_ND])
assert_type(periodogram(_f32_1d), tuple[_F64_1D, _F32_ND])
assert_type(periodogram(_f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(periodogram(_f80_1d), tuple[_F64_1D, _F80_ND])
assert_type(periodogram(_c64_1d), tuple[_F64_1D, _F32_ND])
assert_type(periodogram(_c128_1d), tuple[_F64_1D, _F64_ND])
assert_type(periodogram(_c160_1d), tuple[_F64_1D, _F80_ND])
assert_type(periodogram(_f64_1d, window=_f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(periodogram(_f64_1d, _f32, nfft=_i64), tuple[_F64_1D, _F64_ND])
assert_type(periodogram(_num_1d), tuple[_F64_1D, onp.ArrayND[np.float64 | Any]])
assert_type(periodogram(xp.ones(9)), tuple[Array, Array])

# welch

assert_type(welch(_i64_1d), tuple[_F64_1D, _F64_ND])
assert_type(welch(_i16_1d), tuple[_F64_1D, _F32_ND])
assert_type(welch(_f32_1d), tuple[_F64_1D, _F32_ND])
assert_type(welch(_f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(welch(_f80_1d), tuple[_F64_1D, _F80_ND])
assert_type(welch(_c64_1d), tuple[_F64_1D, _F32_ND])
assert_type(welch(_c128_1d), tuple[_F64_1D, _F64_ND])
assert_type(welch(_c160_1d), tuple[_F64_1D, _F80_ND])
assert_type(welch(_f64_1d, window=_f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(welch(_f64_1d, window=[1.0, 2.0, 3.0]), tuple[_F64_1D, _F64_ND])
assert_type(welch(_f64_1d, _f32, nperseg=_i64), tuple[_F64_1D, _F64_ND])
assert_type(welch(_num_1d), tuple[_F64_1D, onp.ArrayND[np.float64 | Any]])
assert_type(welch(_f64_1d, detrend=None), tuple[_F64_1D, _F64_ND])
assert_type(welch(xp.ones(9), nperseg=4), tuple[Array, Array])

# csd

assert_type(csd(_i64_1d, _i64_1d), tuple[_F64_1D, _C128_ND])
assert_type(csd(_i16_1d, _i16_1d), tuple[_F64_1D, _C64_ND])
assert_type(csd(_f32_1d, _f32_1d), tuple[_F64_1D, _C64_ND])
assert_type(csd(_f64_1d, _f64_1d), tuple[_F64_1D, _C128_ND])
assert_type(csd(_f80_1d, _f80_1d), tuple[_F64_1D, _C160_ND])
assert_type(csd(_c64_1d, _c64_1d), tuple[_F64_1D, _C64_ND])
assert_type(csd(_c128_1d, _c128_1d), tuple[_F64_1D, _C128_ND])
assert_type(csd(_c160_1d, _c160_1d), tuple[_F64_1D, _C160_ND])
assert_type(csd(_f64_1d, _f64_1d, window=_f64_1d), tuple[_F64_1D, _C128_ND])
assert_type(csd(_f64_1d, _f64_1d, _f32, nperseg=_i64), tuple[_F64_1D, _C128_ND])
assert_type(csd(_c64_1d, _f64_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[Any]])

# spectrogram

assert_type(spectrogram(_i64_1d), tuple[_F64_1D, _F64_1D, _F64_ND])
assert_type(spectrogram(_i16_1d), tuple[_F64_1D, _F64_1D, _F32_ND])
assert_type(spectrogram(_f32_1d), tuple[_F64_1D, _F64_1D, _F32_ND])
assert_type(spectrogram(_f64_1d), tuple[_F64_1D, _F64_1D, _F64_ND])
assert_type(spectrogram(_f80_1d), tuple[_F64_1D, _F64_1D, _F80_ND])
assert_type(spectrogram(_c64_1d), tuple[_F64_1D, _F64_1D, _F32_ND])
assert_type(spectrogram(_c128_1d), tuple[_F64_1D, _F64_1D, _F64_ND])
assert_type(spectrogram(_c160_1d), tuple[_F64_1D, _F64_1D, _F80_ND])

assert_type(spectrogram(_i64_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C128_ND])
assert_type(spectrogram(_i16_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C64_ND])
assert_type(spectrogram(_f32_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C64_ND])
assert_type(spectrogram(_f64_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C128_ND])
assert_type(spectrogram(_f80_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C160_ND])
assert_type(spectrogram(_c64_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C64_ND])
assert_type(spectrogram(_c128_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C128_ND])
assert_type(spectrogram(_c160_1d, mode="complex"), tuple[_F64_1D, _F64_1D, _C160_ND])

assert_type(spectrogram(_f64_1d, window=_f64_1d), tuple[_F64_1D, _F64_1D, _F64_ND])
assert_type(spectrogram(_f64_1d, detrend=None), tuple[_F64_1D, _F64_1D, _F64_ND])
assert_type(spectrogram(_f64_1d, _f32, nperseg=_i64), tuple[_F64_1D, _F64_1D, _F64_ND])

# check_{COLA,NOLA}

assert_type(check_COLA(256, 128, 256), np.bool)
assert_type(check_NOLA(256, 128, 256), np.bool)
assert_type(check_COLA(_f64_1d, 8, 4), np.bool)
assert_type(check_NOLA(_f64_1d, 8, 4), np.bool)
assert_type(check_COLA("hann", 8, _i64), np.bool)
assert_type(check_NOLA("hann", 8, _i64), np.bool)
assert_type(check_NOLA(xp.ones(4), 4, 2), Array)

# stft

assert_type(stft(_i64_1d), tuple[_F64_1D, _F64_1D, _C128_ND])
assert_type(stft(_i16_1d), tuple[_F64_1D, _F64_1D, _C64_ND])
assert_type(stft(_f32_1d), tuple[_F64_1D, _F64_1D, _C64_ND])
assert_type(stft(_f64_1d), tuple[_F64_1D, _F64_1D, _C128_ND])
assert_type(stft(_f80_1d), tuple[_F64_1D, _F64_1D, _C160_ND])
assert_type(stft(_c64_1d), tuple[_F64_1D, _F64_1D, _C64_ND])
assert_type(stft(_c128_1d), tuple[_F64_1D, _F64_1D, _C128_ND])
assert_type(stft(_c160_1d), tuple[_F64_1D, _F64_1D, _C160_ND])

assert_type(stft(_f64_1d, window=_f64_1d), tuple[_F64_1D, _F64_1D, _C128_ND])
assert_type(stft(_f64_1d, _f32, nperseg=_i64), tuple[_F64_1D, _F64_1D, _C128_ND])

# istft

assert_type(istft(_i16_1d), tuple[_F64_1D, _F64_ND])
assert_type(istft(_f16_1d), tuple[_F64_1D, _F32_ND])
assert_type(istft(_f32_1d), tuple[_F64_1D, _F32_ND])
assert_type(istft(_f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(istft(_f80_1d), tuple[_F64_1D, _F80_ND])
assert_type(istft(_c64_1d), tuple[_F64_1D, _F32_ND])
assert_type(istft(_c128_1d), tuple[_F64_1D, _F64_ND])
assert_type(istft(_c160_1d), tuple[_F64_1D, _F80_ND])
assert_type(istft(_c64_c128_2d), tuple[_F64_1D, onp.Array])

assert_type(istft(_i16_1d, input_onesided=False), tuple[_F64_1D, _C128_ND])
assert_type(istft(_f16_1d, input_onesided=False), tuple[_F64_1D, _C64_ND])
assert_type(istft(_f32_1d, input_onesided=False), tuple[_F64_1D, _C64_ND])
assert_type(istft(_f64_1d, input_onesided=False), tuple[_F64_1D, _C128_ND])
assert_type(istft(_f80_1d, input_onesided=False), tuple[_F64_1D, _C160_ND])
assert_type(istft(_c64_1d, input_onesided=False), tuple[_F64_1D, _C64_ND])
assert_type(istft(_c128_1d, input_onesided=False), tuple[_F64_1D, _C128_ND])
assert_type(istft(_c160_1d, input_onesided=False), tuple[_F64_1D, _C160_ND])

assert_type(istft(_c128_1d, window=_f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(istft(_c128_1d, _f32, nfft=_i64), tuple[_F64_1D, _F64_ND])

# coherence

assert_type(coherence(_i64_1d, _i64_1d), tuple[_F64_1D, _F64_ND])
assert_type(coherence(_i16_1d, _i16_1d), tuple[_F64_1D, _F32_ND])
assert_type(coherence(_f32_1d, _f32_1d), tuple[_F64_1D, _F32_ND])
assert_type(coherence(_f64_1d, _f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(coherence(_f80_1d, _f80_1d), tuple[_F64_1D, _F80_ND])
assert_type(coherence(_c64_1d, _c64_1d), tuple[_F64_1D, _F32_ND])
assert_type(coherence(_c128_1d, _c128_1d), tuple[_F64_1D, _F64_ND])
assert_type(coherence(_c160_1d, _c160_1d), tuple[_F64_1D, _F80_ND])

assert_type(coherence(_f64_1d, _f64_1d, window=_f64_1d), tuple[_F64_1D, _F64_ND])
assert_type(coherence(_f64_1d, _f64_1d, _f32, nperseg=_i64), tuple[_F64_1D, _F64_ND])
assert_type(coherence(_f64_1d, _f32_1d), tuple[onp.Array1D[np.float64], onp.ArrayND[Any]])
