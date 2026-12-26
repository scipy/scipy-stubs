from typing import Any, overload

import numpy as np
import numpy_typing_compat as nptc
import optype.numpy as onp
import optype.numpy.compat as npc

from ._spline import sepfir2d
from scipy._typing import XPArray

__all__ = [
    "cspline1d",
    "cspline1d_eval",
    "cspline2d",
    "gauss_spline",
    "qspline1d",
    "qspline1d_eval",
    "qspline2d",
    "sepfir2d",
    "spline_filter",
    "symiirorder1",
    "symiirorder2",
]

###

type _FloatQ = np.float64 | np.longdouble
type _ComplexQ = np.complex128 | np.clongdouble

# workaround for a strange bug in pyright's overlapping overload detection with `numpy<2.1`
type _WorkaroundForPyright = tuple[int] | tuple[Any, ...]

###

#
@overload  # array API
def spline_filter[ArrayT: XPArray](Iin: ArrayT, lmbda: onp.ToFloat = 5.0) -> ArrayT: ...
@overload
def spline_filter[InexactDT: npc.inexact32 | npc.inexact64](
    Iin: onp.ArrayND[InexactDT], lmbda: onp.ToFloat = 5.0
) -> onp.Array2D[InexactDT]: ...
@overload
def spline_filter(Iin: onp.ToJustFloat64_2D, lmbda: onp.ToFloat = 5.0) -> onp.Array2D[np.float64]: ...

# NOTE: Mypy reports a false positive `overload-overlap` error with `numpy<2.1`.
# mypy: disable-error-code=overload-overlap

#
@overload  # array API
def gauss_spline[ArrayT: XPArray](x: ArrayT, n: onp.ToFloat) -> ArrayT: ...
@overload
def gauss_spline(x: float | npc.integer | np.bool, n: onp.ToFloat) -> np.float64: ...
@overload
def gauss_spline[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[npc.integer | np.bool, ShapeT], n: onp.ToFloat
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload
def gauss_spline[InexactQT: npc.inexact, ShapeT: tuple[int, ...]](
    x: onp.ArrayND[InexactQT, ShapeT], n: onp.ToFloat
) -> onp.ArrayND[InexactQT, ShapeT]: ...
@overload
def gauss_spline(x: onp.ToFloatStrict1D, n: onp.ToFloat) -> onp.Array1D[_FloatQ]: ...
@overload
def gauss_spline(x: onp.ToFloatStrict2D, n: onp.ToFloat) -> onp.Array2D[_FloatQ]: ...
@overload
def gauss_spline(x: onp.ToFloatStrict3D, n: onp.ToFloat) -> onp.Array3D[_FloatQ]: ...
@overload  # the weird shape-type is a workaround for a bug in pyright's overlapping overload detection
def gauss_spline(x: onp.ToFloatND, n: onp.ToFloat) -> onp.ArrayND[_FloatQ, tuple[int] | tuple[Any, ...]]: ...
@overload
def gauss_spline(x: onp.ToJustComplexStrict1D, n: onp.ToFloat) -> onp.Array1D[_ComplexQ]: ...
@overload
def gauss_spline(x: onp.ToJustComplexStrict2D, n: onp.ToFloat) -> onp.Array2D[_ComplexQ]: ...
@overload
def gauss_spline(x: onp.ToJustComplexStrict3D, n: onp.ToFloat) -> onp.Array3D[_ComplexQ]: ...
@overload
def gauss_spline(x: onp.ToJustComplexND, n: onp.ToFloat) -> onp.ArrayND[_ComplexQ]: ...

#
@overload  # array API
def cspline1d[ArrayT: XPArray](signal: ArrayT, lamb: onp.ToFloat = 0.0) -> ArrayT: ...
@overload
def cspline1d[InexactQT: npc.inexact64 | npc.inexact80](
    signal: onp.ArrayND[InexactQT], lamb: onp.ToFloat = 0.0
) -> onp.Array1D[InexactQT]: ...
@overload
def cspline1d(signal: onp.ToFloatND, lamb: onp.ToFloat = 0.0) -> onp.Array1D[_FloatQ]: ...
@overload
def cspline1d(signal: onp.ToJustComplexND, lamb: onp.ToFloat = 0.0) -> onp.Array1D[_ComplexQ]: ...

#
@overload  # array API
def qspline1d[ArrayT: XPArray](signal: ArrayT, lamb: onp.ToFloat = 0.0) -> ArrayT: ...
@overload
def qspline1d[InexactQT: npc.inexact64 | npc.inexact80](
    signal: onp.ArrayND[InexactQT], lamb: onp.ToFloat = 0.0
) -> onp.Array1D[InexactQT]: ...
@overload
def qspline1d(signal: onp.ToFloatND, lamb: onp.ToFloat = 0.0) -> onp.Array1D[_FloatQ]: ...
@overload
def qspline1d(signal: onp.ToJustComplexND, lamb: onp.ToFloat = 0.0) -> onp.Array1D[_ComplexQ]: ...

#
@overload  # array API
def cspline2d[ArrayT: XPArray](signal: ArrayT, lamb: onp.ToFloat = 0.0, precision: onp.ToFloat = -1.0) -> ArrayT: ...
@overload
def cspline2d[InexactDT: npc.inexact32 | npc.inexact64, ShapeT: tuple[int, ...]](
    signal: onp.ArrayND[InexactDT, ShapeT], lamb: onp.ToFloat = 0.0, precision: onp.ToFloat = -1.0
) -> onp.ArrayND[InexactDT, ShapeT]: ...
@overload
def cspline2d(signal: onp.ToFloatND, lamb: onp.ToFloat = 0.0, precision: onp.ToFloat = -1.0) -> onp.Array2D[np.float64]: ...
@overload
def cspline2d(
    signal: onp.ToJustComplexND, lamb: onp.ToFloat = 0.0, precision: onp.ToFloat = -1.0
) -> onp.Array2D[np.complex128]: ...

#
@overload  # array API
def qspline2d[ArrayT: XPArray](signal: ArrayT, lamb: onp.ToFloat = 0.0, precision: onp.ToFloat = -1.0) -> ArrayT: ...
@overload
def qspline2d[InexactDT: npc.inexact32 | npc.inexact64, ShapeT: tuple[int, ...]](
    signal: onp.ArrayND[InexactDT, ShapeT], lamb: onp.ToFloat = 0.0, precision: onp.ToFloat = -1.0
) -> onp.ArrayND[InexactDT, ShapeT]: ...
@overload
def qspline2d(signal: onp.ToFloatND, lamb: onp.ToFloat = 0.0, precision: onp.ToFloat = -1.0) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def cspline1d_eval[ArrayT: XPArray](cj: ArrayT, newx: XPArray | float, dx: onp.ToFloat = 1.0, x0: onp.ToFloat = 0) -> ArrayT: ...
@overload
def cspline1d_eval[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    cj: onp.Array1D[InexactT],
    newx: nptc.CanArray[ShapeT, np.dtype[npc.floating | npc.integer | np.bool]],
    dx: onp.ToFloat = 1.0,
    x0: onp.ToFloat = 0,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload
def cspline1d_eval[InexactT: npc.inexact](
    cj: onp.Array1D[InexactT], newx: onp.ToFloat | onp.ToFloatND, dx: onp.ToFloat = 1.0, x0: onp.ToFloat = 0
) -> onp.ArrayND[InexactT, _WorkaroundForPyright]: ...

#
@overload  # array API
def qspline1d_eval[ArrayT: XPArray](cj: ArrayT, newx: XPArray | float, dx: onp.ToFloat = 1.0, x0: onp.ToFloat = 0) -> ArrayT: ...
@overload
def qspline1d_eval[ShapeT: tuple[int, ...]](
    cj: onp.Array1D[npc.floating | npc.integer],
    newx: nptc.CanArray[ShapeT, np.dtype[npc.floating64 | npc.integer | np.bool]],
    dx: onp.ToFloat = 1.0,
    x0: onp.ToFloat = 0,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload
def qspline1d_eval[ShapeT: tuple[int, ...]](
    cj: onp.Array1D[npc.floating | npc.integer],
    newx: nptc.CanArray[ShapeT, np.dtype[npc.floating32]],
    dx: onp.ToFloat = 1.0,
    x0: onp.ToFloat = 0,
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload
def qspline1d_eval[ShapeT: tuple[int, ...]](
    cj: onp.Array1D[npc.floating | npc.integer],
    newx: nptc.CanArray[ShapeT, np.dtype[npc.floating80]],
    dx: onp.ToFloat = 1.0,
    x0: onp.ToFloat = 0,
) -> onp.ArrayND[np.longdouble, ShapeT]: ...
@overload
def qspline1d_eval(
    cj: onp.Array1D[npc.floating | npc.integer],
    newx: onp.ToJustFloat64 | onp.ToInt | onp.ToJustFloat64_ND | onp.ToIntND,
    dx: onp.ToFloat = 1.0,
    x0: onp.ToFloat = 0,
) -> onp.ArrayND[np.float64, _WorkaroundForPyright]: ...
@overload
def qspline1d_eval(
    cj: onp.Array1D[np.float64 | npc.floating80], newx: onp.ToFloat | onp.ToFloatND, dx: onp.ToFloat = 1.0, x0: onp.ToFloat = 0
) -> onp.ArrayND[np.float64 | Any, _WorkaroundForPyright]: ...

#
@overload  # array API
def symiirorder1[ArrayT: XPArray](
    signal: ArrayT, c0: onp.ToComplex, z1: onp.ToComplex, precision: onp.ToFloat = -1.0
) -> ArrayT: ...
@overload
def symiirorder1[InexactDT: npc.inexact32 | npc.inexact64, ShapeT: tuple[int, ...]](
    signal: onp.ArrayND[InexactDT, ShapeT], c0: onp.ToComplex, z1: onp.ToComplex, precision: onp.ToFloat = -1.0
) -> onp.ArrayND[InexactDT, ShapeT]: ...
@overload
def symiirorder1[ShapeT: tuple[int, ...]](
    signal: onp.ArrayND[npc.integer | np.bool, ShapeT], c0: onp.ToFloat, z1: onp.ToFloat, precision: onp.ToFloat = -1.0
) -> onp.ArrayND[np.float64, ShapeT]: ...

#
@overload  # array API
def symiirorder2[ArrayT: XPArray](input: ArrayT, r: onp.ToFloat, omega: onp.ToFloat, precision: onp.ToFloat = -1.0) -> ArrayT: ...
@overload
def symiirorder2[FloatDT: np.float32 | np.float64, ShapeT: tuple[int, ...]](
    input: onp.ArrayND[FloatDT, ShapeT], r: onp.ToFloat, omega: onp.ToFloat, precision: onp.ToFloat = -1.0
) -> onp.ArrayND[FloatDT, ShapeT]: ...
@overload
def symiirorder2[ShapeT: tuple[int, ...]](
    input: onp.ArrayND[npc.integer | np.bool, ShapeT], r: onp.ToFloat, omega: onp.ToFloat, precision: onp.ToFloat = -1.0
) -> onp.ArrayND[np.float64, ShapeT]: ...
