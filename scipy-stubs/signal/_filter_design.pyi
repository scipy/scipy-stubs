from _typeshed import Incomplete, Unused
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any, Literal as L, Never, SupportsIndex, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import CanStack, XPArray

__all__ = [
    "BadCoefficients",
    "band_stop_obj",
    "bessel",
    "besselap",
    "bilinear",
    "bilinear_zpk",
    "buttap",
    "butter",
    "buttord",
    "cheb1ap",
    "cheb1ord",
    "cheb2ap",
    "cheb2ord",
    "cheby1",
    "cheby2",
    "ellip",
    "ellipap",
    "ellipord",
    "findfreqs",
    "freqs",
    "freqs_zpk",
    "freqz",
    "freqz_sos",
    "freqz_zpk",
    "gammatone",
    "group_delay",
    "iircomb",
    "iirdesign",
    "iirfilter",
    "iirnotch",
    "iirpeak",
    "invfreqz",
    "lp2bp",
    "lp2bp_zpk",
    "lp2bs",
    "lp2bs_zpk",
    "lp2hp",
    "lp2hp_zpk",
    "lp2lp",
    "lp2lp_zpk",
    "normalize",
    "sos2tf",
    "sos2zpk",
    "sosfreqz",
    "tf2sos",
    "tf2zpk",
    "zpk2sos",
    "zpk2tf",
]

###

type _Float1D = onp.Array1D[np.float64]
type _Float2D = onp.Array2D[np.float64]
type _FloatND = onp.ArrayND[np.float64]
type _Complex1D = onp.Array1D[np.complex128]
type _ComplexND = onp.ArrayND[np.complex128]

# workaround for https://github.com/microsoft/pyright/issues/10232
type _JustAnyShape = tuple[Never, Never, Never, Never]

type _Order = L[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]

type _ZPK[ZT: np.generic, PT: np.generic, KT: np.generic | float] = tuple[onp.Array1D[ZT], onp.Array1D[PT], KT]

type _Ba1D[InexactT: npc.inexact] = tuple[onp.Array1D[InexactT], onp.Array1D[InexactT]]
type _BaND[InexactT: npc.inexact] = tuple[onp.ArrayND[InexactT], onp.Array1D[InexactT]]

# excludes `float16` and `longdouble`
type _ToFloat = float | np.float32 | np.float64 | npc.integer
type _ToFloat1D = Sequence[_ToFloat] | onp.CanArrayND[np.float32 | np.float64 | npc.integer]

type _ToFloatMax1D = onp.ToFloat | onp.ToFloat1D
type _ToComplexMax1D = onp.ToComplex | onp.ToComplex1D
type _AsF64Max1D = onp.ToInt | onp.ToInt1D | onp.ToJustFloat64 | onp.ToJustFloat64_1D
type _AsF64_1D = onp.ToArray1D[float, npc.floating64 | npc.integer | np.bool]
type _ToJustF32Max1D = onp.ToJustFloat32 | onp.ToJustFloat32_1D
type _ToJustC64Max1D = onp.ToJustComplex64 | onp.ToJustComplex64_1D
type _ToJustC128Max1D = onp.ToJustComplex128 | onp.ToJustComplex128_1D
type _AsF64MaxND = float | npc.floating64 | npc.integer | np.bool | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool]
type _AsC128MaxND = (
    complex | npc.inexact64 | npc.integer | np.bool | onp.ToArrayND[complex, npc.inexact64 | npc.integer | np.bool]
)
type _ToC128MaxND = onp.ToComplex128 | onp.ToComplex128_ND
type _ToJustC128MaxND = onp.ToJustComplex128 | onp.ToJustComplex128_ND

type _BandStop = L["butter", "cheby", "ellip"]
type _FTypeAllPole = L["butter", "butterworth", "cheby1", "chebyshev1", "chebyshevi"]
type _FTypeFiniteZero = L["cheby2", "chebyshev2", "chebyshevii", "ellip", "elliptic", "cauer"]
type _FTypeBessel = L["bessel", "bessel_phase", "bessel_delay", "bessel_mag"]
type _FType0 = _FTypeAllPole | _FTypeFiniteZero
type _FType = _FType0 | _FTypeBessel
type _BType0 = L["bandpass", "lowpass", "highpass", "bandstop"]
type _BType = _BType0 | L["band", "pass", "bp", "bands", "stop", "bs", "low", "lp", "l", "high", "hp", "h"]
type _BTypeSingle = L["l", "lp", "low", "lowpass", "h", "hp", "high", "highpass"]
type _BTypeDouble = L["bp", "band", "pass", "bandpass", "bs", "bands", "stop", "bandstop"]
type _Pairing = L["nearest", "keep_odd", "minimal"]
type _Norm = L["phase", "delay", "mag"]

type _WorNReal = onp.ToFloat | onp.ToFloat1D | None
type _WorNAsF64 = _AsF64Max1D | None
type _WorNComplex = onp.ToJustComplex | onp.ToJustComplex1D
type _WorNInexact = op.JustComplex | op.Just[float] | npc.inexact | onp.ToComplex1D

###

class BadCoefficients(UserWarning): ...

#
@overload  # array API
def findfreqs[ArrayT: XPArray](num: ArrayT, den: XPArray, N: SupportsIndex, kind: L["ba", "zp"] = "ba") -> ArrayT: ...
@overload
def findfreqs(num: onp.ToComplex1D, den: onp.ToComplex1D, N: SupportsIndex, kind: L["ba", "zp"] = "ba") -> _Float1D: ...

#
@overload  # array API
def freqs[ArrayT: XPArray](
    b: ArrayT, a: XPArray, worN: onp.ToComplex | XPArray | None = 200, plot: Callable[[Any, Any], Unused] | None = None
) -> tuple[ArrayT, ArrayT]: ...
@overload  # ~f64 | ~c128, +c160, worN: ~f64
def freqs(
    b: _AsF64_1D | onp.ToJustComplex128_1D,
    a: onp.ToComplex1D,
    worN: _WorNAsF64 = 200,
    plot: Callable[[onp.Array1D[Any], onp.Array1D[Any]], Unused] | None = None,
) -> tuple[_Float1D, _Complex1D]: ...
@overload  # ~f32 | ~c64, ~f32 | ~c64, worN: int | ~f32
def freqs(
    b: onp.ToArray1D[npc.inexact32, npc.inexact32],
    a: onp.ToArray1D[npc.inexact32, npc.inexact32],
    worN: onp.ToJustInt | onp.ToJustFloat32 | onp.ToJustFloat32_1D | None = 200,
    plot: Callable[[onp.Array1D[Any], onp.Array1D[Any]], Unused] | None = None,
) -> tuple[onp.Array1D[np.float32], onp.Array1D[np.complex64]]: ...
@overload  # worN: complex
def freqs(
    b: onp.ToComplex1D,
    a: onp.ToComplex1D,
    worN: _WorNComplex,
    plot: Callable[[onp.Array1D[Any], onp.Array1D[Any]], Unused] | None = None,
) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # worN: real, fallback
def freqs(
    b: onp.ToComplex1D,
    a: onp.ToComplex1D,
    worN: _WorNReal = 200,
    plot: Callable[[onp.Array1D[Any], onp.Array1D[Any]], Unused] | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.complex128 | Any]]: ...

#
@overload  # array API
def freqs_zpk[ArrayT: XPArray](
    z: ArrayT, p: XPArray, k: XPArray | float, worN: onp.ToComplex | XPArray | None = 200
) -> tuple[ArrayT, ArrayT]: ...
@overload  # ~f64 | ~c128, +c160, worN: ~f64
def freqs_zpk(
    z: _AsF64Max1D | _ToJustC128Max1D, p: _ToComplexMax1D, k: onp.ToFloat, worN: _WorNAsF64 = 200
) -> tuple[_Float1D, _Complex1D]: ...
@overload  # worN: complex
def freqs_zpk(z: _ToComplexMax1D, p: _ToComplexMax1D, k: onp.ToFloat, worN: _WorNComplex) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # worN: real, fallback
def freqs_zpk(
    z: _ToComplexMax1D, p: _ToComplexMax1D, k: onp.ToFloat, worN: _WorNReal = 200
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.complex128 | Any]]: ...

#
@overload  # array API
def freqz[ArrayT: XPArray](
    b: ArrayT,
    a: XPArray | complex = 1,
    worN: onp.ToComplex | XPArray | None = 512,
    whole: onp.ToBool = False,
    plot: Callable[[Any, Any], Unused] | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API
def freqz[ArrayT: XPArray](
    b: complex,
    a: ArrayT,
    worN: onp.ToComplex | XPArray | None = 512,
    whole: onp.ToBool = False,
    plot: Callable[[Any, Any], Unused] | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # b, a: ~f64 | ~c128 | +integer; worN: int | None
def freqz(
    b: _AsC128MaxND,
    a: _AsC128MaxND = 1,
    worN: onp.ToInt | None = 512,
    whole: onp.ToBool = False,
    plot: Callable[[_Float1D, _ComplexND], Unused] | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[_Float1D, _ComplexND]: ...
@overload  # b, a: ~f64 | +integer
def freqz(
    b: _AsF64MaxND,
    a: _AsF64MaxND = 1,
    worN: onp.ToComplex | onp.ToComplex1D | None = 512,
    whole: onp.ToBool = False,
    plot: Callable[[_Float1D, _ComplexND], Unused] | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[_Float1D, _ComplexND]: ...
@overload  # b: ~c128, a: +c128; worN: inexact | 1d  (keyword)
def freqz(
    b: _ToJustC128MaxND,
    a: _ToC128MaxND = 1,
    *,
    worN: _WorNInexact,
    whole: onp.ToBool = False,
    plot: Callable[[_Complex1D, _ComplexND], Unused] | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[_Complex1D, _ComplexND]: ...
@overload  # b: ~c128, a: +c128; worN: inexact | 1d  (positional)
def freqz(
    b: _ToJustC128MaxND,
    a: _ToC128MaxND,
    worN: _WorNInexact,
    whole: onp.ToBool = False,
    plot: Callable[[_Complex1D, _ComplexND], Unused] | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[_Complex1D, _ComplexND]: ...
@overload  # b: +c128, a: ~c128; worN: inexact | 1d
def freqz(
    b: _ToC128MaxND,
    a: _ToJustC128MaxND,
    worN: _WorNInexact,
    whole: onp.ToBool = False,
    plot: Callable[[_Complex1D, _ComplexND], Unused] | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[_Complex1D, _ComplexND]: ...
@overload  # fallback
def freqz(
    b: onp.ToComplex | onp.ToComplexND,
    a: onp.ToComplex | onp.ToComplexND = 1,
    worN: onp.ToComplex | onp.ToComplex1D | None = 512,
    whole: onp.ToBool = False,
    plot: Callable[[onp.Array1D[Any], onp.ArrayND[Any]], Unused] | None = None,
    fs: float = 6.283185307179586,
    include_nyquist: bool = False,
) -> tuple[onp.Array1D[np.float64 | Any], onp.ArrayND[np.complex128 | Any]]: ...

#
@overload  # array API
def freqz_zpk[ArrayT: XPArray](
    z: ArrayT,
    p: XPArray,
    k: XPArray | float,
    worN: onp.ToComplex | XPArray | None = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # ~f64 | ~c128, +c160, worN: ~f64
def freqz_zpk(
    z: _AsF64Max1D | _ToJustC128Max1D,
    p: _ToComplexMax1D,
    k: onp.ToFloat,
    worN: _WorNAsF64 = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[_Float1D, _Complex1D]: ...
@overload  # worN: complex
def freqz_zpk(
    z: _ToComplexMax1D,
    p: _ToComplexMax1D,
    k: onp.ToFloat,
    worN: _WorNComplex,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # worN: real, fallback
def freqz_zpk(
    z: _ToComplexMax1D,
    p: _ToComplexMax1D,
    k: onp.ToFloat,
    worN: _WorNReal = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.complex128 | Any]]: ...

#
@overload  # array API
def invfreqz[ArrayT: XPArray](
    H: ArrayT,
    n_zeros: SupportsIndex,
    n_poles: SupportsIndex,
    *,
    U: XPArray | None = None,
    w: XPArray | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    maxiter: SupportsIndex = 0,
    tol: float = 1e-8,
    stabilize: bool = False,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # H: +c128; U: +int | ~f64 | ~c128
def invfreqz(
    H: onp.ToComplex128_1D,
    n_zeros: SupportsIndex,
    n_poles: SupportsIndex,
    *,
    U: onp.ToArray1D[complex, npc.inexact64 | npc.integer | np.bool] | None = None,
    w: onp.ToFloat1D | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    maxiter: SupportsIndex = 0,
    tol: float = 1e-8,
    stabilize: bool = False,
) -> _Ba1D[np.float64]: ...
@overload  # fallback
def invfreqz(
    H: onp.ToComplex1D,
    n_zeros: SupportsIndex,
    n_poles: SupportsIndex,
    *,
    U: onp.ToComplex1D | None = None,
    w: onp.ToFloat1D | None = None,
    fs: onp.ToFloat = 6.283185307179586,
    maxiter: SupportsIndex = 0,
    tol: float = 1e-8,
    stabilize: bool = False,
) -> tuple[onp.Array1D[np.float64 | Any], _Float1D]: ...

#
@overload  # array API
def group_delay[ArrayT: XPArray](
    system: tuple[ArrayT, XPArray | complex] | tuple[complex, ArrayT],
    w: onp.ToComplex | XPArray | None = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # w: ~f64
def group_delay(
    system: tuple[onp.ToComplex | onp.ToComplex1D, onp.ToComplex | onp.ToComplex1D],
    w: _WorNAsF64 = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> _Ba1D[np.float64]: ...
@overload  # w: complex
def group_delay(
    system: tuple[onp.ToComplex | onp.ToComplex1D, onp.ToComplex | onp.ToComplex1D],
    w: _WorNComplex,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[_Complex1D, _Float1D]: ...
@overload  # w: real, fallback
def group_delay(
    system: tuple[onp.ToComplex | onp.ToComplex1D, onp.ToComplex | onp.ToComplex1D],
    w: _WorNReal = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> _Ba1D[np.float64 | Any]: ...

#
@overload  # array API
def freqz_sos[ArrayT: XPArray](
    sos: ArrayT, worN: onp.ToComplex | XPArray | None = 512, whole: onp.ToBool = False, fs: onp.ToFloat = 6.283185307179586
) -> tuple[ArrayT, ArrayT]: ...
@overload  # ~f64 | +integer
def freqz_sos(
    sos: onp.ToArray2D[float, npc.floating64 | npc.integer | np.bool],
    worN: onp.ToComplex | onp.ToComplex1D | None = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[_Float1D, _Complex1D]: ...
@overload  # fallback
def freqz_sos(
    sos: onp.ToComplex2D,
    worN: onp.ToComplex | onp.ToComplex1D | None = 512,
    whole: onp.ToBool = False,
    fs: onp.ToFloat = 6.283185307179586,
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.complex128 | Any]]: ...

sosfreqz = freqz_sos

# 2/4 of mypy's false positive `overload-overlap` errors for `tf2zpk` are only reported with numpy<2.5
# mypy: disable-error-code=overload-overlap

# for real input the return dtype is either real or complex, depending on the values
@overload  # array API
def tf2zpk[ArrayT: XPArray](b: XPArray | complex, a: ArrayT) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # ~f64, +f64
def tf2zpk(
    b: onp.ToJustFloat64_1D | onp.ToInt1D, a: onp.ToFloat64_1D
) -> _ZPK[np.float64 | np.complex128, np.float64 | np.complex128, np.float64]: ...
@overload  # +f64, ~f64
def tf2zpk(
    b: onp.ToFloat64 | onp.ToFloat64_1D, a: onp.ToJustFloat64_1D | onp.ToInt1D
) -> _ZPK[np.float64 | np.complex128, np.float64 | np.complex128, np.float64]: ...
@overload  # ~c128, +c128
def tf2zpk(b: onp.ToJustComplex128_1D, a: onp.ToComplex128_1D) -> _ZPK[np.complex128, np.complex128, np.complex128]: ...
@overload  # +c128, ~c128
def tf2zpk(b: onp.ToComplex128_1D, a: onp.ToJustComplex128_1D) -> _ZPK[np.complex128, np.complex128, np.complex128]: ...
@overload  # ~f16 | ~f32, ~f16 | ~f32
def tf2zpk(
    b: onp.ToJustFloat32_1D | onp.ToJustFloat16_1D, a: onp.ToJustFloat32_1D | onp.ToJustFloat16_1D
) -> _ZPK[np.float32 | np.complex64, np.float32 | np.complex64, np.float32]: ...
@overload  # ~c64, +c64
def tf2zpk(b: onp.ToJustComplex64_1D, a: onp.ToComplex64_1D) -> _ZPK[np.complex64, np.complex64, np.complex64]: ...
@overload  # +c64, ~c64
def tf2zpk(b: onp.ToComplex64_1D, a: onp.ToJustComplex64_1D) -> _ZPK[np.complex64, np.complex64, np.complex64]: ...
@overload  # fallback
def tf2zpk(b: onp.ToComplex | onp.ToComplex1D, a: onp.ToComplex1D) -> _ZPK[Any, Any, Any]: ...

#
@overload  # array API
def tf2sos[ArrayT: XPArray](
    b: XPArray | float, a: ArrayT, pairing: _Pairing | None = None, *, analog: onp.ToBool = False
) -> ArrayT: ...
@overload
def tf2sos(
    b: _ToFloat | _ToFloat1D, a: _ToFloat1D, pairing: _Pairing | None = None, *, analog: onp.ToBool = False
) -> _Float2D: ...

#
@overload  # array API
def zpk2tf[ArrayT: XPArray](z: ArrayT, p: XPArray, k: XPArray | complex) -> tuple[ArrayT, ArrayT]: ...
@overload  # ?d  (workaround)
def zpk2tf(
    z: onp.ArrayND[npc.number | np.bool, _JustAnyShape], p: _ToComplexMax1D, k: onp.ToComplex
) -> _BaND[np.float64 | Any]: ...
@overload  # <=1d +f64, ~f64
def zpk2tf(
    z: onp.ToFloat64 | onp.ToFloat64Strict1D, p: onp.ToJustFloat64 | onp.ToJustFloat64_1D, k: float
) -> _Ba1D[np.float64]: ...
@overload  # <=1d
def zpk2tf(z: onp.ToComplex | onp.ToComplexStrict1D, p: _ToComplexMax1D, k: onp.ToComplex) -> _Ba1D[np.float64 | Any]: ...
@overload  # 2d
def zpk2tf(z: onp.ToComplex2D, p: _ToComplexMax1D, k: onp.ToComplex) -> _BaND[np.float64 | Any]: ...

#
@overload  # array API
def zpk2sos[ArrayT: XPArray](
    z: ArrayT, p: XPArray, k: XPArray | float, pairing: _Pairing | None = None, *, analog: onp.ToBool = False
) -> ArrayT: ...
@overload
def zpk2sos(
    z: onp.ToComplex1D, p: onp.ToComplex1D, k: onp.ToFloat, pairing: _Pairing | None = None, *, analog: onp.ToBool = False
) -> _Float2D: ...

#
@overload  # array API
def normalize[ArrayT: XPArray](b: XPArray | complex, a: ArrayT) -> tuple[ArrayT, ArrayT]: ...
@overload  # +f64, ~f64
def normalize(b: onp.ToFloat64 | onp.ToFloat64_ND, a: onp.ToIntND | onp.ToJustFloat64_ND) -> _BaND[np.float64]: ...
@overload  # +c128, ~c128
def normalize(b: onp.ToComplex128_ND, a: onp.ToJustComplex128_ND) -> _BaND[np.complex128]: ...
@overload  # ~T, ~T
def normalize[ST: (np.float16, np.float32, np.float64, npc.floating80, np.complex64, np.complex128, npc.complexfloating160)](
    b: onp.ArrayND[ST], a: onp.ArrayND[ST]
) -> _BaND[ST]: ...
@overload  # fallback
def normalize(b: onp.ToComplex | onp.ToComplexND, a: onp.ToComplex | onp.ToComplexND) -> _BaND[Any]: ...

#
@overload  # array API
def sos2tf[ArrayT: XPArray](sos: ArrayT) -> tuple[ArrayT, ArrayT]: ...
@overload  # f64
def sos2tf(sos: onp.ToInt2D | onp.ToJustFloat64_2D) -> tuple[_Float1D, _Float1D]: ...
@overload  # c128
def sos2tf(sos: onp.ToJustComplex128_2D) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # T: inexact
def sos2tf[InexactT: npc.inexact](sos: onp.Array2D[InexactT]) -> tuple[onp.Array1D[InexactT], onp.Array1D[InexactT]]: ...
@overload  # fallback
def sos2tf(sos: onp.ToComplex2D) -> tuple[onp.Array1D, onp.Array1D]: ...

# unlike `sos2tf`, `sos2zpk` does not accept `float16` or `[c]longdouble`
@overload  # array API
def sos2zpk[ArrayT: XPArray](sos: ArrayT) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # f64
def sos2zpk(sos: onp.ToInt2D | onp.ToJustFloat64_2D) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # c128
def sos2zpk(sos: onp.ToJustComplex128_2D) -> _ZPK[np.complex128, np.complex128, np.complex128]: ...
@overload  # f32
def sos2zpk(sos: onp.ToJustFloat32_2D) -> _ZPK[np.complex128, np.complex128, np.float32]: ...
@overload  # c64
def sos2zpk(sos: onp.ToJustComplex64_2D) -> _ZPK[np.complex128, np.complex128, np.complex64]: ...
@overload  # fallback
def sos2zpk(sos: onp.ToJustComplex2D) -> _ZPK[np.complex128, np.complex128, Any]: ...

# upcasts to at least 64-bit inexact
@overload  # array API
def lp2lp[ArrayT: XPArray](b: XPArray | complex, a: ArrayT, wo: float | XPArray = 1.0) -> tuple[ArrayT, ArrayT]: ...
@overload  # +f64, +f64
def lp2lp(b: onp.ToFloat64 | onp.ToFloat64_ND, a: onp.ToFloat64_1D, wo: float = 1.0) -> tuple[_FloatND, _Float1D]: ...
@overload  # +c128, ~c128
def lp2lp(
    b: onp.ToComplex128_ND, a: onp.ToJustComplex64_1D | onp.ToJustComplex128_1D, wo: float = 1.0
) -> tuple[_ComplexND, _Complex1D]: ...
@overload  # ~c128, +c128
def lp2lp(
    b: onp.ToJustComplex64_ND | onp.ToJustComplex128_ND, a: onp.ToComplex128_1D, wo: float = 1.0
) -> tuple[_ComplexND, _Complex1D]: ...
@overload  # +f80, ~f80
def lp2lp(
    b: onp.ToFloatND, a: onp.ToJustLongDouble1D, wo: float = 1.0
) -> tuple[onp.ArrayND[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # ~f80, +f80
def lp2lp(
    b: onp.ToJustLongDoubleND, a: onp.ToFloat1D, wo: float = 1.0
) -> tuple[onp.ArrayND[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # +c160, ~c160
def lp2lp(
    b: onp.ToComplexND, a: onp.ToJustCLongDouble1D, wo: float = 1.0
) -> tuple[onp.ArrayND[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # ~c160, +c160
def lp2lp(
    b: onp.ToJustCLongDoubleND, a: onp.ToComplex1D, wo: float = 1.0
) -> tuple[onp.ArrayND[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # fallback
def lp2lp(
    b: onp.ToComplex | onp.ToComplexND, a: onp.ToComplex1D, wo: float = 1.0
) -> tuple[onp.ArrayND[Any], onp.Array1D[Any]]: ...

# lp2hp
@overload  # array API
def lp2hp[ArrayT: XPArray](b: XPArray | complex, a: ArrayT, wo: float | XPArray = 1.0) -> tuple[ArrayT, ArrayT]: ...
@overload  # ~f64 | +integer, ~f64 | +integer
def lp2hp(b: float | npc.floating64 | _AsF64_1D, a: _AsF64_1D, wo: float = 1.0) -> tuple[_Float1D, _Float1D]: ...
@overload  # +c128, ~c128
def lp2hp(b: onp.ToComplex128_1D, a: onp.ToJustComplex128_1D, wo: float = 1.0) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # ~c128, +c128
def lp2hp(b: onp.ToJustComplex128_1D, a: onp.ToComplex128_1D, wo: float = 1.0) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # +f80, ~f80
def lp2hp(
    b: onp.ToFloat1D, a: onp.ToJustLongDouble1D, wo: float = 1.0
) -> tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # ~f80, +f80
def lp2hp(
    b: onp.ToJustLongDouble1D, a: onp.ToFloat1D, wo: float = 1.0
) -> tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # +c160, ~c160
def lp2hp(
    b: onp.ToComplex1D, a: onp.ToJustCLongDouble1D, wo: float = 1.0
) -> tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # ~c160, +c160
def lp2hp(
    b: onp.ToJustCLongDouble1D, a: onp.ToComplex1D, wo: float = 1.0
) -> tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # fallback
def lp2hp(
    b: onp.ToComplex | onp.ToComplex1D, a: onp.ToComplex1D, wo: float = 1.0
) -> tuple[onp.Array1D[Any], onp.Array1D[Any]]: ...

# keep in sync with `lp2hp` (above)
@overload  # array API
def lp2bp[ArrayT: XPArray](
    b: XPArray | complex, a: ArrayT, wo: float | XPArray = 1.0, bw: float | XPArray = 1.0
) -> tuple[ArrayT, ArrayT]: ...
@overload  # ~f64 | +integer, ~f64 | +integer
def lp2bp(b: float | npc.floating64 | _AsF64_1D, a: _AsF64_1D, wo: float = 1.0, bw: float = 1.0) -> tuple[_Float1D, _Float1D]: ...
@overload  # +c128, ~c128
def lp2bp(
    b: onp.ToComplex128_1D, a: onp.ToJustComplex128_1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # ~c128, +c128
def lp2bp(
    b: onp.ToJustComplex128_1D, a: onp.ToComplex128_1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # +f80, ~f80
def lp2bp(
    b: onp.ToFloat1D, a: onp.ToJustLongDouble1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # ~f80, +f80
def lp2bp(
    b: onp.ToJustLongDouble1D, a: onp.ToFloat1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # +c160, ~c160
def lp2bp(
    b: onp.ToComplex1D, a: onp.ToJustCLongDouble1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # ~c160, +c160
def lp2bp(
    b: onp.ToJustCLongDouble1D, a: onp.ToComplex1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # fallback
def lp2bp(
    b: onp.ToComplex | onp.ToComplex1D, a: onp.ToComplex1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[Any], onp.Array1D[Any]]: ...

# keep in sync with `lp2bp` (above)
@overload  # array API
def lp2bs[ArrayT: XPArray](
    b: XPArray | complex, a: ArrayT, wo: float | XPArray = 1.0, bw: float | XPArray = 1.0
) -> tuple[ArrayT, ArrayT]: ...
@overload  # ~f64 | +integer, ~f64 | +integer
def lp2bs(b: float | npc.floating64 | _AsF64_1D, a: _AsF64_1D, wo: float = 1.0, bw: float = 1.0) -> tuple[_Float1D, _Float1D]: ...
@overload  # +c128, ~c128
def lp2bs(
    b: onp.ToComplex128_1D, a: onp.ToJustComplex128_1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # ~c128, +c128
def lp2bs(
    b: onp.ToJustComplex128_1D, a: onp.ToComplex128_1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[_Complex1D, _Complex1D]: ...
@overload  # +f80, ~f80
def lp2bs(
    b: onp.ToFloat1D, a: onp.ToJustLongDouble1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # ~f80, +f80
def lp2bs(
    b: onp.ToJustLongDouble1D, a: onp.ToFloat1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.longdouble], onp.Array1D[np.longdouble]]: ...
@overload  # +c160, ~c160
def lp2bs(
    b: onp.ToComplex1D, a: onp.ToJustCLongDouble1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # ~c160, +c160
def lp2bs(
    b: onp.ToJustCLongDouble1D, a: onp.ToComplex1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[np.clongdouble], onp.Array1D[np.clongdouble]]: ...
@overload  # fallback
def lp2bs(
    b: onp.ToComplex | onp.ToComplex1D, a: onp.ToComplex1D, wo: float = 1.0, bw: float = 1.0
) -> tuple[onp.Array1D[Any], onp.Array1D[Any]]: ...

# lp2lp_zpk
@overload  # array API
def lp2lp_zpk[ArrayT: XPArray](z: ArrayT, p: XPArray, k: float, wo: float | XPArray = 1.0) -> tuple[ArrayT, ArrayT, float]: ...
@overload  # array API
def lp2lp_zpk[ArrayT: XPArray](z: ArrayT, p: XPArray, k: XPArray, wo: float | XPArray = 1.0) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload
def lp2lp_zpk(z: _AsF64Max1D, p: _AsF64Max1D, k: onp.ToFloat64, wo: float = 1.0) -> _ZPK[np.float64, np.float64, float]: ...
@overload
def lp2lp_zpk(
    z: _ToJustC128Max1D, p: _AsF64Max1D, k: onp.ToFloat64, wo: float = 1.0
) -> _ZPK[np.complex128, np.float64, float]: ...
@overload
def lp2lp_zpk(
    z: _AsF64Max1D, p: _ToJustC128Max1D, k: onp.ToFloat64, wo: float = 1.0
) -> _ZPK[np.float64, np.complex128, float]: ...
@overload
def lp2lp_zpk(
    z: _ToJustC128Max1D, p: _ToJustC128Max1D, k: onp.ToFloat64, wo: float = 1.0
) -> _ZPK[np.complex128, np.complex128, float]: ...
@overload
def lp2lp_zpk(
    z: _ToJustF32Max1D, p: _ToJustF32Max1D, k: onp.ToJustFloat32, wo: float = 1.0
) -> _ZPK[np.float32, np.float32, np.float32]: ...
@overload
def lp2lp_zpk(
    z: _ToJustC64Max1D, p: _ToJustF32Max1D, k: onp.ToJustFloat32, wo: float = 1.0
) -> _ZPK[np.complex64, np.float32, np.float32]: ...
@overload
def lp2lp_zpk(
    z: _ToJustF32Max1D, p: _ToJustC64Max1D, k: onp.ToJustFloat32, wo: float = 1.0
) -> _ZPK[np.float32, np.complex64, np.float32]: ...
@overload
def lp2lp_zpk(
    z: _ToJustC64Max1D, p: _ToJustC64Max1D, k: onp.ToJustFloat32, wo: float = 1.0
) -> _ZPK[np.complex64, np.complex64, np.float32]: ...
@overload
def lp2lp_zpk(
    z: _ToFloatMax1D, p: _ToFloatMax1D, k: onp.ToFloat, wo: float = 1.0
) -> _ZPK[np.float64 | Any, np.float64 | Any, float | Any]: ...
@overload
def lp2lp_zpk(
    z: _ToComplexMax1D, p: _ToComplexMax1D, k: onp.ToFloat, wo: float = 1.0
) -> _ZPK[np.complex128 | Any, np.complex128 | Any, float | Any]: ...

#
@overload  # array API
def lp2hp_zpk[ArrayT: XPArray](
    z: ArrayT, p: XPArray, k: XPArray | complex, wo: float | XPArray = 1.0
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload
def lp2hp_zpk(z: _AsF64Max1D, p: _AsF64Max1D, k: onp.ToFloat64, wo: float = 1.0) -> _ZPK[np.float64, np.float64, np.float64]: ...
@overload
def lp2hp_zpk(
    z: _ToJustC128Max1D, p: _AsF64Max1D, k: onp.ToFloat64, wo: float = 1.0
) -> _ZPK[np.complex128, np.float64, np.float64]: ...
@overload
def lp2hp_zpk(
    z: _AsF64Max1D, p: _ToJustC128Max1D, k: onp.ToFloat64, wo: float = 1.0
) -> _ZPK[np.float64, np.complex128, np.float64]: ...
@overload
def lp2hp_zpk(
    z: _ToJustC128Max1D, p: _ToJustC128Max1D, k: onp.ToFloat64, wo: float = 1.0
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload
def lp2hp_zpk(
    z: _ToJustF32Max1D, p: _ToJustF32Max1D, k: onp.ToFloat32, wo: float = 1.0
) -> _ZPK[np.float64, np.float32, np.float32]: ...
@overload
def lp2hp_zpk(
    z: _ToJustC64Max1D, p: _ToJustF32Max1D, k: onp.ToFloat32, wo: float = 1.0
) -> _ZPK[np.complex128, np.float32, np.float32]: ...
@overload
def lp2hp_zpk(
    z: _ToJustF32Max1D, p: _ToJustC64Max1D, k: onp.ToFloat32, wo: float = 1.0
) -> _ZPK[np.float64, np.complex64, np.float32]: ...
@overload
def lp2hp_zpk(
    z: _ToJustC64Max1D, p: _ToJustC64Max1D, k: onp.ToFloat32, wo: float = 1.0
) -> _ZPK[np.complex128, np.complex64, np.float32]: ...
@overload
def lp2hp_zpk(
    z: _ToFloatMax1D, p: _ToFloatMax1D, k: onp.ToFloat, wo: float = 1.0
) -> _ZPK[np.float64 | Any, np.float64 | Any, np.float64 | Any]: ...
@overload
def lp2hp_zpk(
    z: _ToComplexMax1D, p: _ToComplexMax1D, k: onp.ToFloat, wo: float = 1.0
) -> _ZPK[np.complex128 | Any, np.complex128 | Any, np.float64 | Any]: ...

# lp2bp_zpk
@overload  # array API
def lp2bp_zpk[ArrayT: XPArray](
    z: ArrayT, p: XPArray, k: float, wo: float | XPArray = 1.0, bw: float | XPArray = 1.0
) -> tuple[ArrayT, ArrayT, float]: ...
@overload  # array API
def lp2bp_zpk[ArrayT: XPArray](
    z: ArrayT, p: XPArray, k: XPArray, wo: float | XPArray = 1.0, bw: float | XPArray = 1.0
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload
def lp2bp_zpk[FloatT: npc.floating](
    z: _ToComplexMax1D, p: _ToComplexMax1D, k: FloatT, wo: float = 1.0, bw: float = 1.0
) -> _ZPK[np.complex128, np.complex128, FloatT]: ...
@overload
def lp2bp_zpk(
    z: _ToComplexMax1D, p: _ToComplexMax1D, k: float | npc.integer | np.bool, wo: float = 1.0, bw: float = 1.0
) -> _ZPK[np.complex128, np.complex128, float]: ...

# lp2bs_zpk
@overload  # array API
def lp2bs_zpk[ArrayT: XPArray](
    z: ArrayT, p: XPArray, k: XPArray | complex, wo: float | XPArray = 1.0, bw: float | XPArray = 1.0
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload
def lp2bs_zpk(
    z: _AsF64Max1D | _ToJustC128Max1D, p: _AsF64Max1D | _ToJustC128Max1D, k: onp.ToFloat64, wo: float = 1.0, bw: float = 1.0
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload
def lp2bs_zpk(
    z: _ToJustF32Max1D | _ToJustC64Max1D, p: _ToJustF32Max1D | _ToJustC64Max1D, k: onp.ToFloat32, wo: float = 1.0, bw: float = 1.0
) -> _ZPK[np.complex128, np.complex128, np.float32]: ...
@overload
def lp2bs_zpk(
    z: _ToComplexMax1D, p: _ToComplexMax1D, k: onp.ToFloat, wo: float = 1.0, bw: float = 1.0
) -> _ZPK[np.complex128, np.complex128, np.float64 | Any]: ...

#
@overload  # array API
def bilinear[ArrayT: XPArray](b: XPArray | complex, a: ArrayT, fs: onp.ToFloat = 1.0) -> tuple[ArrayT, ArrayT]: ...
@overload  # +float, +float
def bilinear(b: onp.ToFloat64 | onp.ToFloat1D, a: onp.ToFloat64 | onp.ToFloat1D, fs: onp.ToFloat = 1.0) -> _Ba1D[np.float64]: ...
@overload  # +complex, +complex
def bilinear(
    b: onp.ToComplex | onp.ToComplex1D, a: onp.ToComplex | onp.ToComplex1D, fs: onp.ToFloat = 1.0
) -> tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.float64 | Any]]: ...

#
@overload  # array API
def bilinear_zpk[ArrayT: XPArray](
    z: ArrayT, p: XPArray, k: XPArray | complex, fs: onp.ToFloat
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload
def bilinear_zpk(
    z: _AsF64Max1D, p: _AsF64Max1D, k: onp.ToFloat64, fs: onp.ToFloat
) -> _ZPK[np.float64, np.float64, np.float64]: ...
@overload
def bilinear_zpk(
    z: _ToJustC128Max1D, p: _AsF64Max1D, k: onp.ToFloat64, fs: onp.ToFloat
) -> _ZPK[np.complex128, np.float64, np.float64]: ...
@overload
def bilinear_zpk(
    z: _AsF64Max1D, p: _ToJustC128Max1D, k: onp.ToFloat64, fs: onp.ToFloat
) -> _ZPK[np.float64, np.complex128, np.float64]: ...
@overload
def bilinear_zpk(
    z: _ToJustC128Max1D, p: _ToJustC128Max1D, k: onp.ToFloat64, fs: onp.ToFloat
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload
def bilinear_zpk(
    z: _ToJustF32Max1D, p: _ToJustF32Max1D, k: onp.ToFloat32, fs: onp.ToFloat
) -> _ZPK[np.float64, np.float32, np.float32]: ...
@overload
def bilinear_zpk(
    z: _ToJustC64Max1D, p: _ToJustF32Max1D, k: onp.ToFloat32, fs: onp.ToFloat
) -> _ZPK[np.complex128, np.float32, np.float32]: ...
@overload
def bilinear_zpk(
    z: _ToJustF32Max1D, p: _ToJustC64Max1D, k: onp.ToFloat32, fs: onp.ToFloat
) -> _ZPK[np.float64, np.complex64, np.float32]: ...
@overload
def bilinear_zpk(
    z: _ToJustC64Max1D, p: _ToJustC64Max1D, k: onp.ToFloat32, fs: onp.ToFloat
) -> _ZPK[np.complex128, np.complex64, np.float32]: ...
@overload
def bilinear_zpk(
    z: _ToFloatMax1D, p: _ToFloatMax1D, k: onp.ToFloat, fs: onp.ToFloat
) -> _ZPK[np.float64 | Any, np.float64 | Any, np.float64 | Any]: ...
@overload
def bilinear_zpk(
    z: _ToComplexMax1D, p: _ToComplexMax1D, k: onp.ToFloat, fs: onp.ToFloat
) -> _ZPK[np.complex128 | Any, np.complex128 | Any, np.float64 | Any]: ...

#
@overload  # array API, output="ba" (default)
def iirdesign[ArrayT: XPArray](
    wp: ArrayT,
    ws: XPArray | float,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    ftype: _FType0 = "ellip",
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API, output="zpk"
def iirdesign[ArrayT: XPArray](
    wp: ArrayT,
    ws: XPArray | float,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    ftype: _FType0 = "ellip",
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT | Any]: ...
@overload  # array API, output="sos"
def iirdesign[ArrayT: XPArray](
    wp: ArrayT,
    ws: XPArray | float,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    ftype: _FType0 = "ellip",
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload  # output="ba" (default)
def iirdesign(
    wp: float | onp.ToFloat1D,
    ws: float | onp.ToFloat1D,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    ftype: _FType0 = "ellip",
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> _Ba1D[np.float64]: ...
@overload  # ftype={"cheby2", "ellip"} (default), output="zpk"
def iirdesign(
    wp: float | onp.ToFloat1D,
    ws: float | onp.ToFloat1D,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    ftype: _FTypeFiniteZero = "ellip",
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # ftype={"butter", "cheby1"}, lowpass/highpass (scalar wp/ws), output="zpk"
def iirdesign(
    wp: float,
    ws: float,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    *,
    ftype: _FTypeAllPole,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, np.float64]: ...
@overload  # ftype={"butter", "cheby1"}, bandpass/bandstop (array wp/ws), output="zpk"
def iirdesign(
    wp: onp.ToFloat1D,
    ws: onp.ToFloat1D,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    *,
    ftype: _FTypeAllPole,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # output="sos"
def iirdesign(
    wp: float | onp.ToFloat1D,
    ws: float | onp.ToFloat1D,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    ftype: _FType0 = "ellip",
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> _Float2D: ...

#
@overload  # array API, output="ba" (default)
def iirfilter[ArrayT: XPArray](
    N: int,
    Wn: ArrayT,
    rp: float | None = None,
    rs: float | None = None,
    btype: _BType = "bandpass",
    analog: onp.ToBool = False,
    ftype: _FType = "butter",
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API, output="zpk"
def iirfilter[ArrayT: XPArray](
    N: int,
    Wn: ArrayT,
    rp: float | None = None,
    rs: float | None = None,
    btype: _BType = "bandpass",
    analog: onp.ToBool = False,
    ftype: _FType = "butter",
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT | Any]: ...
@overload  # array API, output="sos"
def iirfilter[ArrayT: XPArray](
    N: int,
    Wn: ArrayT,
    rp: float | None = None,
    rs: float | None = None,
    btype: _BType = "bandpass",
    analog: onp.ToBool = False,
    ftype: _FType = "butter",
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload  # output="ba" (default)
def iirfilter(
    N: int,
    Wn: onp.ToFloat | onp.ToFloat1D,
    rp: float | None = None,
    rs: float | None = None,
    btype: _BType = "bandpass",
    analog: onp.ToBool = False,
    ftype: _FType = "butter",
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> _Ba1D[np.float64]: ...
@overload  # btype={"bandpass", "bandstop"} (default), output="zpk", analog=True
def iirfilter(
    N: int,
    Wn: onp.ToFloat1D,
    rp: float | None = None,
    rs: float | None = None,
    btype: _BTypeDouble = "bandpass",
    ftype: _FType = "butter",
    *,
    analog: onp.ToTrue,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, float]: ...
@overload  # btype={"bandpass", "bandstop"} (default), output="zpk"
def iirfilter(
    N: int,
    Wn: onp.ToFloat1D,
    rp: float | None = None,
    rs: float | None = None,
    btype: _BTypeDouble = "bandpass",
    analog: onp.ToFalse = False,
    ftype: _FType = "butter",
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # btype={"lowpass", "highpass"}, ftype={"butter", "cheby1", "bessel"} (default), output="zpk", analog=True
def iirfilter(
    N: int,
    Wn: onp.ToFloat,
    rp: float | None = None,
    rs: float | None = None,
    *,
    analog: onp.ToTrue,
    btype: _BTypeSingle,
    ftype: _FTypeAllPole | _FTypeBessel = "butter",
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, float]: ...
@overload  # btype={"lowpass", "highpass"}, ftype={"butter", "cheby1", "bessel"} (default), output="zpk"
def iirfilter(
    N: int,
    Wn: onp.ToFloat,
    rp: float | None = None,
    rs: float | None = None,
    *,
    btype: _BTypeSingle,
    analog: onp.ToFalse = False,
    ftype: _FTypeAllPole | _FTypeBessel = "butter",
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, np.float64]: ...
@overload  # btype={"lowpass", "highpass"}, ftype={"cheby2", "ellip"}, output="zpk", analog=True
def iirfilter(
    N: int,
    Wn: onp.ToFloat,
    rp: float | None = None,
    rs: float | None = None,
    *,
    analog: onp.ToTrue,
    btype: _BTypeSingle,
    ftype: _FTypeFiniteZero,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, float]: ...
@overload  # btype={"lowpass", "highpass"}, ftype={"cheby2", "ellip"}, output="zpk"
def iirfilter(
    N: int,
    Wn: onp.ToFloat,
    rp: float | None = None,
    rs: float | None = None,
    *,
    btype: _BTypeSingle,
    analog: onp.ToFalse = False,
    ftype: _FTypeFiniteZero,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # btype={"lowpass", "highpass"} (positional), output="zpk"
def iirfilter(
    N: int,
    Wn: onp.ToFloat,
    rp: float | None,
    rs: float | None,
    btype: _BTypeSingle,
    analog: onp.ToBool = False,
    ftype: _FType = "butter",
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128 | Any, np.complex128, float]: ...
@overload  # output="sos"
def iirfilter(
    N: int,
    Wn: onp.ToFloat | onp.ToFloat1D,
    rp: float | None = None,
    rs: float | None = None,
    btype: _BType = "bandpass",
    analog: onp.ToBool = False,
    ftype: _FType = "butter",
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> _Float2D: ...

#
@overload  # array API, output="ba" (default)
def butter[ArrayT: XPArray](
    N: int,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API, output="zpk"
def butter[ArrayT: XPArray](
    N: int, Wn: ArrayT, btype: _BType = "lowpass", analog: onp.ToBool = False, *, output: L["zpk"], fs: onp.ToFloat | None = None
) -> tuple[ArrayT, ArrayT, ArrayT | Any]: ...
@overload  # array API, output="sos"
def butter[ArrayT: XPArray](
    N: int, Wn: ArrayT, btype: _BType = "lowpass", analog: onp.ToBool = False, *, output: L["sos"], fs: onp.ToFloat | None = None
) -> ArrayT: ...
@overload  # output="ba" (default)
def butter(
    N: int,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> _Ba1D[np.float64]: ...
@overload  # btype={"lowpass", "highpass"} (default), output="zpk", analog=True
def butter(
    N: int,
    Wn: onp.ToFloat,
    btype: _BTypeSingle = "lowpass",
    *,
    analog: onp.ToTrue,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, float]: ...
@overload  # btype={"lowpass", "highpass"} (default), output="zpk"
def butter(
    N: int,
    Wn: onp.ToFloat,
    btype: _BTypeSingle = "lowpass",
    analog: onp.ToFalse = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, np.float64]: ...
@overload  # btype={"bandpass", "bandstop"}, output="zpk", analog=True
def butter(
    N: int, Wn: onp.ToFloat1D, btype: _BTypeDouble, *, analog: onp.ToTrue, output: L["zpk"], fs: onp.ToFloat | None = None
) -> _ZPK[np.complex128, np.complex128, float]: ...
@overload  # btype={"bandpass", "bandstop"}, output="zpk"
def butter(
    N: int,
    Wn: onp.ToFloat1D,
    btype: _BTypeDouble,
    analog: onp.ToFalse = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # output="sos"
def butter(
    N: int,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> _Float2D: ...

#
@overload  # array API, output="ba" (default)
def cheby1[ArrayT: XPArray](
    N: int,
    rp: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API, output="zpk"
def cheby1[ArrayT: XPArray](
    N: int,
    rp: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # array API, output="sos"
def cheby1[ArrayT: XPArray](
    N: int,
    rp: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload  # output="ba" (default)
def cheby1(
    N: int,
    rp: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> _Ba1D[np.float64]: ...
@overload  # btype={"lowpass", "highpass"} (default), output="zpk"
def cheby1(
    N: int,
    rp: float,
    Wn: onp.ToFloat,
    btype: _BTypeSingle = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, np.float64]: ...
@overload  # btype={"bandpass", "bandstop"}, output="zpk"
def cheby1(
    N: int,
    rp: float,
    Wn: onp.ToFloat1D,
    btype: _BTypeDouble,
    analog: onp.ToBool = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # output="sos"
def cheby1(
    N: int,
    rp: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> _Float2D: ...

#
@overload  # array API, output="ba" (default)
def cheby2[ArrayT: XPArray](
    N: int,
    rs: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API, output="zpk"
def cheby2[ArrayT: XPArray](
    N: int,
    rs: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # array API, output="sos"
def cheby2[ArrayT: XPArray](
    N: int,
    rs: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload  # output="ba" (default)
def cheby2(
    N: int,
    rs: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> _Ba1D[np.float64]: ...
@overload  # output="zpk"
def cheby2(
    N: int,
    rs: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # output="sos"
def cheby2(
    N: int,
    rs: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> _Float2D: ...

#
@overload  # array API, output="ba" (default)
def ellip[ArrayT: XPArray](
    N: int,
    rp: float,
    rs: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API, output="zpk"
def ellip[ArrayT: XPArray](
    N: int,
    rp: float,
    rs: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT | Any]: ...
@overload  # array API, output="sos"
def ellip[ArrayT: XPArray](
    N: int,
    rp: float,
    rs: float,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload  # output="ba" (default)
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    fs: onp.ToFloat | None = None,
) -> _Ba1D[np.float64]: ...
@overload  # output="zpk", analog=True
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    *,
    analog: onp.ToTrue,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, float]: ...
@overload  # output="zpk"
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToFalse = False,
    *,
    output: L["zpk"],
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # output="sos"
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    fs: onp.ToFloat | None = None,
) -> _Float2D: ...

#
@overload  # array API, output="ba" (default)
def bessel[ArrayT: XPArray](
    N: int,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API, output="zpk"
def bessel[ArrayT: XPArray](
    N: int,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["zpk"],
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT | Any]: ...
@overload  # array API, output="sos"
def bessel[ArrayT: XPArray](
    N: int,
    Wn: ArrayT,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload  # output="ba" (default)
def bessel(
    N: int,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    output: L["ba"] = "ba",
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> _Ba1D[np.float64]: ...
@overload  # btype={"lowpass", "highpass"} (default), output="zpk", analog=True
def bessel(
    N: int,
    Wn: onp.ToFloat,
    btype: _BTypeSingle = "lowpass",
    *,
    analog: onp.ToTrue,
    output: L["zpk"],
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, float]: ...
@overload  # btype={"lowpass", "highpass"} (default), output="zpk"
def bessel(
    N: int,
    Wn: onp.ToFloat,
    btype: _BTypeSingle = "lowpass",
    analog: onp.ToFalse = False,
    *,
    output: L["zpk"],
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.float64, np.complex128, np.float64]: ...
@overload  # btype={"bandpass", "bandstop"}, output="zpk", analog=True
def bessel(
    N: int,
    Wn: onp.ToFloat1D,
    btype: _BTypeDouble,
    *,
    analog: onp.ToTrue,
    output: L["zpk"],
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, float]: ...
@overload  # btype={"bandpass", "bandstop"}, output="zpk"
def bessel(
    N: int,
    Wn: onp.ToFloat1D,
    btype: _BTypeDouble,
    analog: onp.ToFalse = False,
    *,
    output: L["zpk"],
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> _ZPK[np.complex128, np.complex128, np.float64]: ...
@overload  # output="sos"
def bessel(
    N: int,
    Wn: onp.ToFloat | onp.ToFloat1D,
    btype: _BType = "lowpass",
    analog: onp.ToBool = False,
    *,
    output: L["sos"],
    norm: _Norm = "phase",
    fs: onp.ToFloat | None = None,
) -> _Float2D: ...

#
@overload  # +float64, +float64
def band_stop_obj(
    wp: float,
    ind: L[0, 1] | npc.integer,
    passb: onp.ArrayND[np.float64 | np.float32 | np.float16 | npc.integer],
    stopb: onp.ArrayND[np.float64 | np.float32 | np.float16 | npc.integer],
    gpass: float,
    gstop: float,
    type: _BandStop,
) -> np.float64: ...
@overload  # +longdouble, +longdouble  (we can't have specific longdouble overloads due to numpy <2.2 compatibility)
def band_stop_obj(
    wp: float,
    ind: L[0, 1] | npc.integer,
    passb: onp.ArrayND[npc.floating],
    stopb: onp.ArrayND[npc.floating],
    gpass: float,
    gstop: float,
    type: _BandStop,
) -> np.longdouble | Any: ...

#
@overload  # array API
def buttord[ArrayT: XPArray](
    wp: ArrayT, ws: XPArray | float, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, ArrayT]: ...
@overload
def buttord(
    wp: float, ws: float | onp.ToFloat64_ND, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, np.float64]: ...
@overload
def buttord(
    wp: float, ws: onp.ToJustLongDoubleND, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, np.longdouble]: ...
@overload
def buttord(  # N-d longdouble gets downcast to float64 for some reason
    wp: onp.ToFloatND,
    ws: float | onp.ToFloatND,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    fs: onp.ToFloat | None = None,
) -> tuple[int, onp.Array1D[np.float64]]: ...

#
@overload  # array API
def cheb1ord[ArrayT: XPArray](
    wp: ArrayT, ws: XPArray | float, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, ArrayT]: ...
@overload
def cheb1ord(
    wp: float, ws: float | onp.ToFloat64_1D, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, np.float64]: ...
@overload
def cheb1ord(
    wp: float, ws: onp.ToJustLongDouble1D, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, np.longdouble]: ...
@overload  # N-d longdouble gets downcast to float64 for some reason
def cheb1ord(
    wp: onp.ToFloatND,
    ws: float | onp.ToFloat1D,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    fs: onp.ToFloat | None = None,
) -> tuple[int, onp.Array1D[np.float64]]: ...

#
@overload  # array API
def cheb2ord[ArrayT: XPArray](
    wp: ArrayT, ws: XPArray | float, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, ArrayT]: ...
@overload
def cheb2ord(
    wp: float, ws: float | onp.ToFloat64_1D, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, np.float64]: ...
@overload
def cheb2ord(
    wp: float, ws: onp.ToJustLongDouble1D, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, np.longdouble]: ...
@overload  # N-d longdouble gets downcast to float64 for some reason
def cheb2ord(
    wp: onp.ToFloatND,
    ws: float | onp.ToFloat1D,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    fs: onp.ToFloat | None = None,
) -> tuple[int, onp.Array1D[np.float64]]: ...

# unlike the order `*ord` functions, `ellipord` does not support `longdouble` input
@overload  # array API
def ellipord[ArrayT: XPArray](
    wp: ArrayT, ws: XPArray | float, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, ArrayT]: ...
@overload
def ellipord(
    wp: float, ws: float | onp.ToFloat64_1D, gpass: float, gstop: float, analog: onp.ToBool = False, fs: onp.ToFloat | None = None
) -> tuple[int, np.float64]: ...
@overload
def ellipord(
    wp: onp.ToFloatND,
    ws: float | onp.ToFloat64_1D,
    gpass: float,
    gstop: float,
    analog: onp.ToBool = False,
    fs: onp.ToFloat | None = None,
) -> tuple[int, onp.Array1D[np.float64]]: ...

#
@overload
def buttap(N: int, *, xp: None = None, device: None = None) -> tuple[_Float1D, _Complex1D, float]: ...
@overload
def buttap[ArrayT](N: int, *, xp: CanStack[ArrayT], device: object = None) -> tuple[ArrayT, ArrayT, float]: ...
@overload
def buttap(N: int, *, xp: ModuleType, device: object = None) -> tuple[Incomplete, Incomplete, float]: ...

#
@overload
def cheb1ap(N: int, rp: float, *, xp: None = None, device: None = None) -> tuple[_Float1D, _Complex1D, float]: ...
@overload
def cheb1ap[ArrayT](N: int, rp: float, *, xp: CanStack[ArrayT], device: object = None) -> tuple[ArrayT, ArrayT, Any]: ...
@overload
def cheb1ap(N: int, rp: float, *, xp: ModuleType, device: object = None) -> tuple[Incomplete, Incomplete, Incomplete]: ...

#
@overload
def cheb2ap(N: int, rs: float, *, xp: None = None, device: None = None) -> tuple[_Complex1D, _Complex1D, float]: ...
@overload
def cheb2ap[ArrayT](N: int, rs: float, *, xp: CanStack[ArrayT], device: object = None) -> tuple[ArrayT, ArrayT, Any]: ...
@overload
def cheb2ap(N: int, rs: float, *, xp: ModuleType, device: object = None) -> tuple[Incomplete, Incomplete, Incomplete]: ...

#
@overload
def ellipap(N: int, rp: float, rs: float, *, xp: None = None, device: None = None) -> tuple[_Complex1D, _Complex1D, float]: ...
@overload
def ellipap[ArrayT](
    N: int, rp: float, rs: float, *, xp: CanStack[ArrayT], device: object = None
) -> tuple[ArrayT, ArrayT, float]: ...
@overload
def ellipap(N: int, rp: float, rs: float, *, xp: ModuleType, device: object = None) -> tuple[Incomplete, Incomplete, float]: ...

#
@overload
def besselap(N: int, norm: _Norm = "phase", *, xp: None = None, device: None = None) -> tuple[_Float1D, _Complex1D, float]: ...
@overload
def besselap[ArrayT](
    N: int, norm: _Norm = "phase", *, xp: CanStack[ArrayT], device: object = None
) -> tuple[ArrayT, ArrayT, float]: ...
@overload
def besselap(N: int, norm: _Norm = "phase", *, xp: ModuleType, device: object = None) -> tuple[Incomplete, Incomplete, float]: ...

#
@overload
def iirnotch(w0: float, Q: float, fs: onp.ToFloat = 2.0, *, xp: None = None, device: None = None) -> _Ba1D[np.float64]: ...
@overload
def iirnotch[ArrayT](
    w0: float, Q: float, fs: onp.ToFloat = 2.0, *, xp: CanStack[ArrayT], device: object = None
) -> tuple[ArrayT, ArrayT]: ...
@overload
def iirnotch(
    w0: float, Q: float, fs: onp.ToFloat = 2.0, *, xp: ModuleType, device: object = None
) -> tuple[Incomplete, Incomplete]: ...

#
@overload
def iirpeak(w0: float, Q: float, fs: onp.ToFloat = 2.0, *, xp: None = None, device: None = None) -> _Ba1D[np.float64]: ...
@overload
def iirpeak[ArrayT](
    w0: float, Q: float, fs: onp.ToFloat = 2.0, *, xp: CanStack[ArrayT], device: object = None
) -> tuple[ArrayT, ArrayT]: ...
@overload
def iirpeak(
    w0: float, Q: float, fs: onp.ToFloat = 2.0, *, xp: ModuleType, device: object = None
) -> tuple[Incomplete, Incomplete]: ...

#
@overload
def iircomb(
    w0: float,
    Q: float,
    ftype: L["notch", "peak"] = "notch",
    fs: onp.ToFloat = 2.0,
    *,
    pass_zero: bool = False,
    xp: None = None,
    device: None = None,
) -> _Ba1D[np.float64]: ...
@overload
def iircomb[ArrayT](
    w0: float,
    Q: float,
    ftype: L["notch", "peak"] = "notch",
    fs: onp.ToFloat = 2.0,
    *,
    pass_zero: bool = False,
    xp: CanStack[ArrayT],
    device: object = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload
def iircomb(
    w0: float,
    Q: float,
    ftype: L["notch", "peak"] = "notch",
    fs: onp.ToFloat = 2.0,
    *,
    pass_zero: bool = False,
    xp: ModuleType,
    device: object = None,
) -> tuple[Incomplete, Incomplete]: ...

#
@overload
def gammatone(
    freq: float,
    ftype: L["fir", "iir"],
    order: _Order | None = None,
    numtaps: int | None = None,
    fs: onp.ToFloat | None = None,
    *,
    xp: None = None,
    device: None = None,
) -> _Ba1D[np.float64]: ...
@overload
def gammatone[ArrayT](
    freq: float,
    ftype: L["fir", "iir"],
    order: _Order | None = None,
    numtaps: int | None = None,
    fs: onp.ToFloat | None = None,
    *,
    xp: CanStack[ArrayT],
    device: object = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload
def gammatone(
    freq: float,
    ftype: L["fir", "iir"],
    order: _Order | None = None,
    numtaps: int | None = None,
    fs: onp.ToFloat | None = None,
    *,
    xp: ModuleType,
    device: object = None,
) -> tuple[Incomplete, Incomplete]: ...

# ???
def maxflat() -> None: ...
def yulewalk() -> None: ...
