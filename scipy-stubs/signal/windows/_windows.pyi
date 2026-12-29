from _typeshed import Incomplete
from types import ModuleType
from typing import Literal, overload

import numpy as np
import optype.numpy as onp

from scipy._typing import CanStack, XPArray

__all__ = [
    "barthann",
    "bartlett",
    "blackman",
    "blackmanharris",
    "bohman",
    "boxcar",
    "chebwin",
    "cosine",
    "dpss",
    "exponential",
    "flattop",
    "gaussian",
    "general_cosine",
    "general_gaussian",
    "general_hamming",
    "get_window",
    "hamming",
    "hann",
    "kaiser",
    "kaiser_bessel_derived",
    "lanczos",
    "nuttall",
    "parzen",
    "taylor",
    "triang",
    "tukey",
]

###

type _Float64_0D = onp.Array0D[np.float64]
type _Float64_1D = onp.Array1D[np.float64]
type _Float64_2D = onp.Array2D[np.float64]

type _DeviceNP = Literal["cpu"]
type _Norm = Literal[2, "approximate", "subsample"]

type _ToWindow = (
    float
    | str
    | tuple[str]
    | tuple[str, float | onp.ToFloat1D | None]
    | tuple[str, float | None, float]
    | tuple[str, int, float, bool]
)  # fmt: skip

###

@overload
def get_window(
    window: _ToWindow, Nx: onp.ToJustInt, fftbins: bool = True, *, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def get_window[ArrayT](
    window: _ToWindow, Nx: onp.ToJustInt, fftbins: bool = True, *, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def get_window(
    window: _ToWindow, Nx: onp.ToJustInt, fftbins: bool = True, *, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload
def barthann(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def barthann[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def barthann(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def bartlett(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def bartlett[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def bartlett(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def blackman(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def blackman[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def blackman(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def blackmanharris(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def blackmanharris[ArrayT](
    M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def blackmanharris(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def bohman(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def bohman[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def bohman(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def boxcar(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def boxcar[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def boxcar(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def cosine(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def cosine[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def cosine(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def flattop(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def flattop[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def flattop(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def hamming(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def hamming[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def hamming(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def hann(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def hann[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def hann(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def lanczos(M: onp.ToJustInt, *, sym: bool = True, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def lanczos[ArrayT](M: onp.ToJustInt, *, sym: bool = True, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def lanczos(M: onp.ToJustInt, *, sym: bool = True, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def nuttall(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def nuttall[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def nuttall(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def parzen(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def parzen[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def parzen(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def triang(M: onp.ToJustInt, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None) -> _Float64_1D: ...
@overload
def triang[ArrayT](M: onp.ToJustInt, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None) -> ArrayT: ...
@overload
def triang(M: onp.ToJustInt, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None) -> Incomplete: ...

#
@overload
def chebwin(
    M: onp.ToJustInt, at: onp.ToFloat64, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def chebwin[ArrayT](
    M: onp.ToJustInt, at: onp.ToFloat64, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def chebwin(
    M: onp.ToJustInt, at: onp.ToFloat64, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload
def gaussian(
    M: onp.ToJustInt, std: onp.ToFloat64, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def gaussian[ArrayT](
    M: onp.ToJustInt, std: onp.ToFloat64, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def gaussian(
    M: onp.ToJustInt, std: onp.ToFloat64, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload
def general_hamming(
    M: onp.ToJustInt, alpha: onp.ToFloat64, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def general_hamming[ArrayT](
    M: onp.ToJustInt, alpha: onp.ToFloat64, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def general_hamming(
    M: onp.ToJustInt, alpha: onp.ToFloat64, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload
def kaiser(
    M: onp.ToJustInt, beta: onp.ToFloat64, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def kaiser[ArrayT](
    M: onp.ToJustInt, beta: onp.ToFloat64, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def kaiser(
    M: onp.ToJustInt, beta: onp.ToFloat64, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload
def kaiser_bessel_derived(
    M: onp.ToJustInt, beta: onp.ToFloat64, *, sym: bool = True, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def kaiser_bessel_derived[ArrayT](
    M: onp.ToJustInt, beta: onp.ToFloat64, *, sym: bool = True, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def kaiser_bessel_derived(
    M: onp.ToJustInt, beta: onp.ToFloat64, *, sym: bool = True, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload
def tukey(
    M: onp.ToJustInt, alpha: onp.ToFloat64 = 0.5, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def tukey[ArrayT](
    M: onp.ToJustInt, alpha: onp.ToFloat64 = 0.5, sym: bool = True, *, xp: CanStack[ArrayT], device: object | None = None
) -> ArrayT: ...
@overload
def tukey(
    M: onp.ToJustInt, alpha: onp.ToFloat64 = 0.5, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload  # array API
def general_cosine[ArrayT: XPArray](M: onp.ToJustInt, a: ArrayT, sym: bool = True) -> ArrayT: ...
@overload
def general_cosine(M: onp.ToJustInt, a: onp.ToFloat1D, sym: bool = True) -> _Float64_1D: ...

#
@overload
def exponential(
    M: onp.ToJustInt,
    center: onp.ToFloat64 | None = None,
    tau: onp.ToFloat64 = 1.0,
    sym: bool = True,
    *,
    xp: None = None,
    device: _DeviceNP | None = None,
) -> _Float64_1D: ...
@overload
def exponential[ArrayT](
    M: onp.ToJustInt,
    center: onp.ToFloat64 | None = None,
    tau: onp.ToFloat64 = 1.0,
    sym: bool = True,
    *,
    xp: CanStack[ArrayT],
    device: object | None = None,
) -> ArrayT: ...
@overload
def exponential(
    M: onp.ToJustInt,
    center: onp.ToFloat64 | None = None,
    tau: onp.ToFloat64 = 1.0,
    sym: bool = True,
    *,
    xp: ModuleType,
    device: Incomplete | None = None,
) -> Incomplete: ...

#
@overload
def general_gaussian(
    M: onp.ToJustInt, p: onp.ToFloat64, sig: onp.ToFloat64, sym: bool = True, *, xp: None = None, device: _DeviceNP | None = None
) -> _Float64_1D: ...
@overload
def general_gaussian[ArrayT](
    M: onp.ToJustInt,
    p: onp.ToFloat64,
    sig: onp.ToFloat64,
    sym: bool = True,
    *,
    xp: CanStack[ArrayT],
    device: object | None = None,
) -> ArrayT: ...
@overload
def general_gaussian(
    M: onp.ToJustInt, p: onp.ToFloat64, sig: onp.ToFloat64, sym: bool = True, *, xp: ModuleType, device: Incomplete | None = None
) -> Incomplete: ...

#
@overload
def taylor(
    M: onp.ToJustInt,
    nbar: onp.ToInt = 4,
    sll: onp.ToFloat = 30,
    norm: bool = True,
    sym: bool = True,
    *,
    xp: None = None,
    device: _DeviceNP | None = None,
) -> _Float64_1D: ...
@overload
def taylor[ArrayT](
    M: onp.ToJustInt,
    nbar: onp.ToInt = 4,
    sll: onp.ToFloat = 30,
    norm: bool = True,
    sym: bool = True,
    *,
    xp: CanStack[ArrayT],
    device: object | None = None,
) -> ArrayT: ...
@overload
def taylor(
    M: onp.ToJustInt,
    nbar: onp.ToInt = 4,
    sll: onp.ToFloat = 30,
    norm: bool = True,
    sym: bool = True,
    *,
    xp: ModuleType,
    device: Incomplete | None = None,
) -> Incomplete: ...

#
@overload  # Kmax=None, return_ratios=False
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: None = None,
    sym: bool = True,
    norm: _Norm | None = None,
    return_ratios: Literal[False] = False,
    *,
    xp: None = None,
    device: _DeviceNP | None = None,
) -> _Float64_1D: ...
@overload  # Kmax=None, return_ratios=True, /
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: None,
    sym: bool,
    norm: _Norm | None,
    return_ratios: Literal[True],
    *,
    xp: None = None,
    device: _DeviceNP | None = None,
) -> tuple[_Float64_1D, _Float64_0D]: ...
@overload  # Kmax=None, *, return_ratios=True
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: None = None,
    sym: bool = True,
    norm: _Norm | None = None,
    *,
    return_ratios: Literal[True],
    xp: None = None,
    device: _DeviceNP | None = None,
) -> tuple[_Float64_1D, _Float64_0D]: ...
@overload  # Kmax, return_ratios=False
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: onp.ToJustInt,
    sym: bool = True,
    norm: _Norm | None = None,
    return_ratios: Literal[False] = False,
    *,
    xp: None = None,
    device: _DeviceNP | None = None,
) -> _Float64_2D: ...
@overload  # Kmax, return_ratios=True, /
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: onp.ToJustInt,
    sym: bool,
    norm: _Norm | None,
    return_ratios: Literal[True],
    *,
    xp: None = None,
    device: _DeviceNP | None = None,
) -> tuple[_Float64_2D, _Float64_1D]: ...
@overload  # Kmax, *, return_ratios=True
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: onp.ToJustInt,
    sym: bool = True,
    norm: _Norm | None = None,
    *,
    return_ratios: Literal[True],
    xp: None = None,
    device: _DeviceNP | None = None,
) -> tuple[_Float64_2D, _Float64_1D]: ...
@overload  # xp: CanStack, return_ratios=True
def dpss[ArrayT](
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: onp.ToJustInt | None = None,
    sym: bool = True,
    norm: _Norm | None = None,
    *,
    return_ratios: Literal[True],
    xp: CanStack[ArrayT],
    device: object | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # xp: ModuleType, return_ratios=True
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: onp.ToJustInt | None = None,
    sym: bool = True,
    norm: _Norm | None = None,
    *,
    return_ratios: Literal[True],
    xp: ModuleType,
    device: Incomplete | None = None,
) -> tuple[Incomplete, Incomplete]: ...
@overload  # xp: CanStack
def dpss[ArrayT](
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: onp.ToJustInt | None = None,
    sym: bool = True,
    norm: _Norm | None = None,
    return_ratios: Literal[False] = False,
    *,
    xp: CanStack[ArrayT],
    device: object | None = None,
) -> ArrayT: ...
@overload  # xp: ModuleType
def dpss(
    M: onp.ToJustInt,
    NW: onp.ToFloat64,
    Kmax: onp.ToJustInt | None = None,
    sym: bool = True,
    norm: _Norm | None = None,
    return_ratios: Literal[False] = False,
    *,
    xp: ModuleType,
    device: Incomplete | None = None,
) -> Incomplete: ...
