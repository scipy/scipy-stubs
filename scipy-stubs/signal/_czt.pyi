from _typeshed import Incomplete
from types import ModuleType
from typing import Any, Final, Literal, Never, SupportsIndex, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import CanStack, XPArray

__all__ = ["CZT", "ZoomFFT", "czt", "czt_points", "zoom_fft"]

###

type _ToInexact80ND = onp.ToArrayND[npc.inexact80, npc.inexact80]

# workaround for non-overload-spec-compliant type-checkers
type _JustAnyShape = tuple[Never, Never, Never, Never]
type _ToComplex128StrictND = onp.ArrayND[npc.number64 | npc.number32 | npc.number16 | npc.integer | np.bool, _JustAnyShape]

###

class CZT:
    w: Final[complex | Any]
    a: Final[complex | Any]
    m: Final[int]
    n: Final[int]

    def __init__(
        self,
        /,
        n: SupportsIndex,
        m: SupportsIndex | None = None,
        w: onp.ToComplex | None = None,
        a: onp.ToComplex = 1 + 0j,
        *,
        xp: ModuleType | None = None,
        device: object | None = None,
        dtype: object | None = None,
    ) -> None: ...

    #
    @overload
    def __call__(self, /, x: _ToComplex128StrictND, *, axis: SupportsIndex = -1) -> onp.ArrayND[np.complex128 | Any]: ...
    @overload
    def __call__(self, /, x: onp.ToComplex128Strict1D, *, axis: SupportsIndex = -1) -> onp.Array1D[np.complex128 | Any]: ...
    @overload
    def __call__(self, /, x: onp.ToComplex128Strict2D, *, axis: SupportsIndex = -1) -> onp.Array2D[np.complex128 | Any]: ...
    @overload
    def __call__(self, /, x: onp.ToComplex128Strict3D, *, axis: SupportsIndex = -1) -> onp.Array3D[np.complex128 | Any]: ...
    @overload
    def __call__(self, /, x: _ToInexact80ND, *, axis: SupportsIndex = -1) -> onp.ArrayND[np.clongdouble]: ...
    @overload
    def __call__(self, /, x: onp.ToComplexND, *, axis: SupportsIndex = -1) -> onp.ArrayND[np.complex128 | Any]: ...

    #
    def points(self, /) -> onp.Array1D[np.complex128 | Any]: ...

class ZoomFFT(CZT):
    f1: float | Any
    f2: float | Any
    fs: float | Any

    def __init__(
        self,
        /,
        n: SupportsIndex,
        fn: onp.ToFloat64 | onp.ToFloat1D,
        m: SupportsIndex | None = None,
        *,
        fs: onp.ToFloat64 = 2,
        endpoint: bool = False,
    ) -> None: ...

#
def _validate_sizes(n: int, m: int | None) -> int: ...

#
@overload
def czt_points(
    m: SupportsIndex,
    w: onp.ToComplex128 | None = None,
    a: onp.ToComplex128 = 1 + 0j,
    *,
    xp: None = None,
    device: Literal["cpu"] | None = None,
    dtype: None = None,
) -> onp.Array1D[np.complex128]: ...
@overload
def czt_points(
    m: SupportsIndex,
    w: onp.ToComplex | None = None,
    a: onp.ToComplex = 1 + 0j,
    *,
    xp: None = None,
    device: Literal["cpu"] | None = None,
    dtype: None = None,
) -> onp.Array1D[np.complex128 | Any]: ...
@overload
def czt_points[ComplexT: npc.complexfloating](
    m: SupportsIndex,
    w: onp.ToComplex | None = None,
    a: onp.ToComplex = 1 + 0j,
    *,
    xp: None = None,
    device: Literal["cpu"] | None = None,
    dtype: onp.ToDType[ComplexT],
) -> onp.Array1D[ComplexT]: ...
@overload
def czt_points[ArrayT](
    m: SupportsIndex,
    w: onp.ToComplex | None = None,
    a: onp.ToComplex = 1 + 0j,
    *,
    xp: CanStack[ArrayT],
    device: object | None = None,
    dtype: object | None = None,
) -> ArrayT: ...
@overload
def czt_points(
    m: SupportsIndex,
    w: onp.ToComplex | None = None,
    a: onp.ToComplex = 1 + 0j,
    *,
    xp: ModuleType,
    device: object | None = None,
    dtype: object | None = None,
) -> Incomplete: ...

#
@overload  # array API
def czt[ArrayT: XPArray](
    x: ArrayT,
    m: SupportsIndex | None = None,
    w: onp.ToComplex | None = None,
    a: onp.ToComplex = 1 + 0j,
    *,
    axis: SupportsIndex = -1,
) -> ArrayT: ...
@overload
def czt(
    x: _ToComplex128StrictND,
    m: SupportsIndex | None = None,
    w: onp.ToComplex128 | None = None,
    a: onp.ToComplex128 = 1 + 0j,
    *,
    axis: SupportsIndex = -1,
) -> onp.ArrayND[np.complex128]: ...
@overload
def czt(
    x: onp.ToComplex128Strict1D,
    m: SupportsIndex | None = None,
    w: onp.ToComplex128 | None = None,
    a: onp.ToComplex128 = 1 + 0j,
    *,
    axis: SupportsIndex = -1,
) -> onp.Array1D[np.complex128]: ...
@overload
def czt(
    x: onp.ToComplex128Strict2D,
    m: SupportsIndex | None = None,
    w: onp.ToComplex128 | None = None,
    a: onp.ToComplex128 = 1 + 0j,
    *,
    axis: SupportsIndex = -1,
) -> onp.Array2D[np.complex128]: ...
@overload
def czt(
    x: onp.ToComplex128Strict3D,
    m: SupportsIndex | None = None,
    w: onp.ToComplex128 | None = None,
    a: onp.ToComplex128 = 1 + 0j,
    *,
    axis: SupportsIndex = -1,
) -> onp.Array3D[np.complex128]: ...
@overload
def czt(
    x: _ToInexact80ND,
    m: SupportsIndex | None = None,
    w: onp.ToComplex | None = None,
    a: onp.ToComplex = 1 + 0j,
    *,
    axis: SupportsIndex = -1,
) -> onp.ArrayND[np.clongdouble]: ...
@overload
def czt(
    x: onp.ToComplexND,
    m: SupportsIndex | None = None,
    w: onp.ToComplex | None = None,
    a: onp.ToComplex = 1 + 0j,
    *,
    axis: SupportsIndex = -1,
) -> onp.ArrayND[np.complex128 | Any]: ...

#
@overload  # array API
def zoom_fft[ArrayT: XPArray](
    x: ArrayT,
    fn: onp.ToFloat64 | XPArray,
    m: SupportsIndex | None = None,
    *,
    fs: onp.ToFloat64 = 2,
    endpoint: bool = False,
    axis: SupportsIndex = -1,
) -> ArrayT: ...
@overload
def zoom_fft(
    x: _ToComplex128StrictND,
    fn: onp.ToFloat64 | onp.ToFloat1D,
    m: SupportsIndex | None = None,
    *,
    fs: onp.ToFloat64 = 2,
    endpoint: bool = False,
    axis: SupportsIndex = -1,
) -> onp.ArrayND[np.complex128]: ...
@overload
def zoom_fft(
    x: onp.ToComplex128Strict1D,
    fn: onp.ToFloat64 | onp.ToFloat1D,
    m: SupportsIndex | None = None,
    *,
    fs: onp.ToFloat64 = 2,
    endpoint: bool = False,
    axis: SupportsIndex = -1,
) -> onp.Array1D[np.complex128]: ...
@overload
def zoom_fft(
    x: onp.ToComplex128Strict2D,
    fn: onp.ToFloat64 | onp.ToFloat1D,
    m: SupportsIndex | None = None,
    *,
    fs: onp.ToFloat64 = 2,
    endpoint: bool = False,
    axis: SupportsIndex = -1,
) -> onp.Array2D[np.complex128]: ...
@overload
def zoom_fft(
    x: onp.ToComplex128Strict3D,
    fn: onp.ToFloat64 | onp.ToFloat1D,
    m: SupportsIndex | None = None,
    *,
    fs: onp.ToFloat64 = 2,
    endpoint: bool = False,
    axis: SupportsIndex = -1,
) -> onp.Array3D[np.complex128]: ...
@overload
def zoom_fft(
    x: _ToInexact80ND,
    fn: onp.ToFloat64 | onp.ToFloat1D,
    m: SupportsIndex | None = None,
    *,
    fs: onp.ToFloat64 = 2,
    endpoint: bool = False,
    axis: SupportsIndex = -1,
) -> onp.ArrayND[np.clongdouble]: ...
@overload
def zoom_fft(
    x: onp.ToComplexND,
    fn: onp.ToFloat64 | onp.ToFloat1D,
    m: SupportsIndex | None = None,
    *,
    fs: onp.ToFloat64 = 2,
    endpoint: bool = False,
    axis: SupportsIndex = -1,
) -> onp.ArrayND[np.complex128 | Any]: ...
