from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from .windows._windows import _ToWindow
from scipy._typing import XPArray

__all__ = ["firls", "firwin", "firwin2", "firwin_2d", "kaiser_atten", "kaiser_beta", "kaiserord", "minimum_phase", "remez"]

###

type _IIRFilterType = Literal["bandpass", "lowpass", "highpass", "bandstop"]
type _RemezFilterType = Literal["bandpass", "differentiator", "hilbert"]
type _LinearPhaseFIRMethod = Literal["homomorphic", "hilbert"]

###

#
def kaiser_beta(a: float) -> float: ...
def kaiser_atten[InexactT: float | npc.inexact](numtaps: int, width: InexactT) -> InexactT: ...
def kaiserord(ripple: float, width: float) -> tuple[int, float]: ...

#
@overload  # array API
def firwin[ArrayT: XPArray](
    numtaps: int,
    cutoff: ArrayT,
    *,
    width: float | None = None,
    window: _ToWindow = "hamming",
    pass_zero: _IIRFilterType | bool = True,
    scale: bool = True,
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload
def firwin(
    numtaps: int,
    cutoff: onp.ToFloat | onp.ToFloat1D,
    *,
    width: float | None = None,
    window: _ToWindow = "hamming",
    pass_zero: _IIRFilterType | bool = True,
    scale: bool = True,
    fs: onp.ToFloat | None = None,
) -> onp.Array1D[np.float64]: ...

#
@overload  # `fc` required, `circular=True`
def firwin_2d(
    hsize: tuple[int, int] | list[int],
    window: _ToWindow,
    *,
    fc: onp.ToFloat | onp.ToFloat1D,
    fs: onp.ToFloat = 2,
    circular: Literal[True],
    pass_zero: _IIRFilterType | bool = True,
    scale: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # `fc` optional, `circular=False` (default)
def firwin_2d(
    hsize: tuple[int, int] | list[int],
    window: Sequence[_ToWindow],
    *,
    fc: onp.ToFloat | onp.ToFloat1D | None = None,
    fs: onp.ToFloat = 2,
    circular: Literal[False] = False,
    pass_zero: _IIRFilterType | bool = True,
    scale: bool = True,
) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def firwin2[ArrayT: XPArray](
    numtaps: int,
    freq: ArrayT,
    gain: XPArray,
    *,
    nfreqs: int | None = None,
    window: _ToWindow | None = "hamming",
    antisymmetric: bool = False,
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload
def firwin2(
    numtaps: int,
    freq: onp.ToFloat1D,
    gain: onp.ToFloat1D,
    *,
    nfreqs: int | None = None,
    window: _ToWindow | None = "hamming",
    antisymmetric: bool = False,
    fs: onp.ToFloat | None = None,
) -> onp.Array1D[np.float64]: ...

#
@overload  # array API
def firls[ArrayT: XPArray](
    numtaps: int, bands: ArrayT, desired: XPArray, *, weight: XPArray | None = None, fs: onp.ToFloat | None = None
) -> ArrayT: ...
@overload
def firls(
    numtaps: int,
    bands: onp.ToFloat1D | onp.ToFloat2D,
    desired: onp.ToFloat1D | onp.ToFloat2D,
    *,
    weight: onp.ToFloat1D | None = None,
    fs: onp.ToFloat | None = None,
) -> onp.Array1D[np.float64]: ...

#
@overload  # array API
def remez[ArrayT: XPArray](
    numtaps: int,
    bands: ArrayT,
    desired: XPArray,
    *,
    weight: XPArray | None = None,
    type: _RemezFilterType = "bandpass",
    maxiter: int = 25,
    grid_density: int = 16,
    fs: onp.ToFloat | None = None,
) -> ArrayT: ...
@overload
def remez(
    numtaps: int,
    bands: onp.ToFloat1D,
    desired: onp.ToFloat1D,
    *,
    weight: onp.ToFloat1D | None = None,
    type: _RemezFilterType = "bandpass",
    maxiter: int = 25,
    grid_density: int = 16,
    fs: onp.ToFloat | None = None,
) -> onp.Array1D[np.float64]: ...

#
@overload  # array API
def minimum_phase[ArrayT: XPArray](
    h: ArrayT, method: _LinearPhaseFIRMethod = "homomorphic", n_fft: int | None = None, *, half: bool = True
) -> ArrayT: ...
@overload  # ~f64 | int
def minimum_phase(
    h: onp.ToJustFloat64_1D | onp.ToInt1D,
    method: _LinearPhaseFIRMethod = "homomorphic",
    n_fft: int | None = None,
    *,
    half: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # ~f32 | ~f16, method: homomorphic
def minimum_phase(
    h: onp.ToJustFloat32_1D | onp.ToJustFloat16_1D,
    method: Literal["homomorphic"] = "homomorphic",
    n_fft: int | None = None,
    *,
    half: bool = True,
) -> onp.Array1D[np.float32]: ...
@overload  # fallback
def minimum_phase(
    h: onp.ToFloat1D, method: _LinearPhaseFIRMethod = "homomorphic", n_fft: int | None = None, *, half: bool = True
) -> onp.Array1D[np.float64 | Any]: ...
