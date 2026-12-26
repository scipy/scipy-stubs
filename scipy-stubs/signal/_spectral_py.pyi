from collections.abc import Callable
from typing import Any, Literal, SupportsIndex, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._signaltools import _ToWindowOrArray, _TrendType
from .windows._windows import _ToWindow
from scipy._typing import XPArray

__all__ = ["check_COLA", "check_NOLA", "coherence", "csd", "istft", "lombscargle", "periodogram", "spectrogram", "stft", "welch"]

###

type _float64_1d = onp.Array1D[np.float64]  # ruff: ignore[snake-case-type-alias]
type _float32_nd = onp.ArrayND[np.float32]  # ruff: ignore[snake-case-type-alias]
type _float64_nd = onp.ArrayND[np.float64]  # ruff: ignore[snake-case-type-alias]
type _float80_nd = onp.ArrayND[np.float96 | np.float128]  # ruff: ignore[snake-case-type-alias]
type _complex64_nd = onp.ArrayND[np.complex64]  # ruff: ignore[snake-case-type-alias]
type _complex128_nd = onp.ArrayND[np.complex128]  # ruff: ignore[snake-case-type-alias]
type _complex160_nd = onp.ArrayND[np.complex192 | np.complex256]  # ruff: ignore[snake-case-type-alias]

type _ToInexact32ND = onp.ToArrayND[npc.inexact32, npc.inexact32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool]
type _ToInexact64ND = onp.ToArrayND[complex, npc.inexact64 | npc.integer64 | npc.integer32]
type _ToInexact80ND = onp.ToArrayND[npc.inexact80, npc.inexact80]

type _Detrend = _TrendType | Literal[False] | Callable[[onp.ArrayND], onp.ArrayND] | None
type _DetrendXP = _TrendType | Literal[False] | Callable[[Any], Any] | None
type _Scaling = Literal["density", "spectrum"]
type _LegacyScaling = Literal["psd", "spectrum"]
type _Average = Literal["mean", "median"]
type _Boundary = Literal["even", "odd", "constant", "zeros"] | None

###

@overload  # array API
def lombscargle[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    freqs: XPArray,
    *,
    normalize: Literal["power", "normalize", "amplitude"] | bool = False,
    weights: XPArray | None = None,
    floating_mean: bool = False,
) -> ArrayT: ...
@overload  # normalize=<other> (default)
def lombscargle(
    x: onp.ToFloat1D,
    y: onp.ToFloat1D,
    freqs: onp.ToFloat1D,
    *,
    normalize: Literal["power", "normalize"] | bool = False,
    weights: onp.ToFloat1D | None = None,
    floating_mean: bool = False,
) -> _float64_1d: ...
@overload  # normalize="amplitude"
def lombscargle(
    x: onp.ToFloat1D,
    y: onp.ToFloat1D,
    freqs: onp.ToFloat1D,
    *,
    normalize: Literal["amplitude"],
    weights: onp.ToFloat1D | None = None,
    floating_mean: bool = False,
) -> onp.Array1D[np.complex128]: ...

# NOTE: 9/9 of mypy's false positive `overload-overlap` errors in this module are only reported with numpy<2.5
# mypy: disable-error-code=overload-overlap

#
@overload  # array API
def periodogram[ArrayT: XPArray](
    x: ArrayT,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindow | XPArray | None = "boxcar",
    nfft: SupportsIndex | None = None,
    detrend: _DetrendXP = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # f64
def periodogram(
    x: _ToInexact64ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray | None = "boxcar",
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
) -> tuple[_float64_1d, _float64_nd]: ...
@overload  # f32
def periodogram(
    x: _ToInexact32ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray | None = "boxcar",
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
) -> tuple[_float64_1d, _float32_nd]: ...
@overload  # f80
def periodogram(
    x: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray | None = "boxcar",
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
) -> tuple[_float64_1d, _float80_nd]: ...
@overload  # fallback
def periodogram(
    x: onp.ToComplexND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray | None = "boxcar",
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
) -> tuple[_float64_1d, onp.ArrayND[np.float64 | Any]]: ...

#
@overload  # array API
def welch[ArrayT: XPArray](
    x: ArrayT,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindow | XPArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _DetrendXP = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[ArrayT, ArrayT]: ...
@overload  # f64
def welch(
    x: _ToInexact64ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, _float64_nd]: ...
@overload  # f64
def welch(
    x: _ToInexact32ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, _float32_nd]: ...
@overload  # f64
def welch(
    x: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, _float80_nd]: ...
@overload  # fallback
def welch(
    x: onp.ToComplexND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, onp.ArrayND[np.float64 | Any]]: ...

# NOTE: We assume that `x is not y` always holds here.
# See https://github.com/scipy/scipy/issues/24285 for details.
@overload  # c128
def csd(
    x: _ToInexact64ND,
    y: _ToInexact64ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, _complex128_nd]: ...
@overload  # c64
def csd(
    x: _ToInexact32ND,
    y: _ToInexact32ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, _complex64_nd]: ...
@overload  # c160
def csd(
    x: _ToInexact80ND,
    y: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, _complex160_nd]: ...
@overload  # fallback
def csd(
    x: onp.ToComplexND,
    y: onp.ToComplexND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    average: _Average = "mean",
) -> tuple[_float64_1d, onp.Array]: ...

# NOTE: Even though it is theoretically possible to pass `mode` as positional argument, it's unlikely to be done in practice,
# and would significantly complicate the overloads. Thus, we only support passing `mode` as keyword argument here (if "complex").
@overload  # f64, mode != "complex"
def spectrogram(
    x: _ToInexact64ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = ("tukey_periodic", 0.25),
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    mode: Literal["psd", "magnitude", "angle", "phase"] = "psd",
) -> tuple[_float64_1d, _float64_1d, _float64_nd]: ...
@overload  # c128, mode == "complex"
def spectrogram(
    x: _ToInexact64ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = ("tukey_periodic", 0.25),
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    *,
    mode: Literal["complex"],
) -> tuple[_float64_1d, _float64_1d, _complex128_nd]: ...
@overload  # f32, mode != "complex"
def spectrogram(
    x: _ToInexact32ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = ("tukey_periodic", 0.25),
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    mode: Literal["psd", "magnitude", "angle", "phase"] = "psd",
) -> tuple[_float64_1d, _float64_1d, _float32_nd]: ...
@overload  # c64, mode == "complex"
def spectrogram(
    x: _ToInexact32ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = ("tukey_periodic", 0.25),
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    *,
    mode: Literal["complex"],
) -> tuple[_float64_1d, _float64_1d, _complex64_nd]: ...
@overload  # f80, mode != "complex"
def spectrogram(
    x: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = ("tukey_periodic", 0.25),
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    mode: Literal["psd", "magnitude", "angle", "phase"] = "psd",
) -> tuple[_float64_1d, _float64_1d, _float80_nd]: ...
@overload  # c80, mode == "complex"
def spectrogram(
    x: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = ("tukey_periodic", 0.25),
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    *,
    mode: Literal["complex"],
) -> tuple[_float64_1d, _float64_1d, _complex160_nd]: ...
@overload  # fallback
def spectrogram(
    x: onp.ToComplexND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = ("tukey_periodic", 0.25),
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    return_onesided: bool = True,
    scaling: _Scaling = "density",
    axis: int = -1,
    mode: str = "psd",
) -> tuple[_float64_1d, _float64_1d, onp.Array]: ...

#
def check_COLA(window: _ToWindowOrArray, nperseg: SupportsIndex, noverlap: SupportsIndex, tol: float = 1e-10) -> np.bool: ...
@overload  # array API
def check_NOLA[ArrayT: XPArray](
    window: ArrayT, nperseg: SupportsIndex, noverlap: SupportsIndex, tol: float = 1e-10
) -> ArrayT: ...
@overload
def check_NOLA(window: _ToWindowOrArray, nperseg: SupportsIndex, noverlap: SupportsIndex, tol: float = 1e-10) -> np.bool: ...

#
@overload  # c128
def stft(
    x: _ToInexact64ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex = 256,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = False,
    return_onesided: bool = True,
    boundary: _Boundary = "zeros",
    padded: bool = True,
    axis: int = -1,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _float64_1d, _complex128_nd]: ...
@overload  # c64
def stft(
    x: _ToInexact32ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex = 256,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = False,
    return_onesided: bool = True,
    boundary: _Boundary = "zeros",
    padded: bool = True,
    axis: int = -1,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _float64_1d, _complex64_nd]: ...
@overload  # c160
def stft(
    x: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex = 256,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = False,
    return_onesided: bool = True,
    boundary: _Boundary = "zeros",
    padded: bool = True,
    axis: int = -1,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _float64_1d, _complex160_nd]: ...
@overload  # fallback
def stft(
    x: onp.ToComplexND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex = 256,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = False,
    return_onesided: bool = True,
    boundary: _Boundary = "zeros",
    padded: bool = True,
    axis: int = -1,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _float64_1d, onp.Array]: ...

# NOTE: Even though it is theoretically possible to pass `input_onesided` positionally, it's unlikely to be done in practice
# and would significantly complicate the overloads. Thus, we only support passing it as keyword argument here (if `False`).
@overload  # f64, input_onesided=True (default)
def istft(
    Zxx: onp.ToArrayND[complex, npc.inexact64 | npc.integer | np.bool],
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    input_onesided: Literal[True] = True,
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _float64_nd]: ...
@overload  # c128, input_onesided=False
def istft(
    Zxx: onp.ToArrayND[complex, npc.inexact64 | npc.integer | np.bool],
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    *,
    input_onesided: Literal[False],
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _complex128_nd]: ...
@overload  # f32, input_onesided=True (default)
def istft(
    Zxx: onp.ToArrayND[npc.inexact32, npc.inexact32 | npc.floating16],
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    input_onesided: Literal[True] = True,
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _float32_nd]: ...
@overload  # c64, input_onesided=False
def istft(
    Zxx: onp.ToArrayND[npc.inexact32, npc.inexact32 | npc.floating16],
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    *,
    input_onesided: Literal[False],
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _complex64_nd]: ...
@overload  # f80, input_onesided=True (default)
def istft(
    Zxx: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    input_onesided: Literal[True] = True,
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _float80_nd]: ...
@overload  # c160, input_onesided=False
def istft(
    Zxx: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    *,
    input_onesided: Literal[False],
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, _complex160_nd]: ...
@overload  # fallback
def istft(
    Zxx: onp.ToComplexND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    *,
    input_onesided: bool = True,
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
    scaling: _LegacyScaling = "spectrum",
) -> tuple[_float64_1d, onp.Array]: ...

#
@overload  # f64
def coherence(
    x: _ToInexact64ND,
    y: _ToInexact64ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    axis: int = -1,
) -> tuple[_float64_1d, _float64_nd]: ...
@overload  # f32
def coherence(
    x: _ToInexact32ND,
    y: _ToInexact32ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    axis: int = -1,
) -> tuple[_float64_1d, _float32_nd]: ...
@overload  # f80
def coherence(
    x: _ToInexact80ND,
    y: _ToInexact80ND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    axis: int = -1,
) -> tuple[_float64_1d, _float80_nd]: ...
@overload  # fallback
def coherence(
    x: onp.ToComplexND,
    y: onp.ToComplexND,
    fs: onp.ToFloat64 = 1.0,
    window: _ToWindowOrArray = "hann_periodic",
    nperseg: SupportsIndex | None = None,
    noverlap: SupportsIndex | None = None,
    nfft: SupportsIndex | None = None,
    detrend: _Detrend = "constant",
    axis: int = -1,
) -> tuple[_float64_1d, onp.Array]: ...
