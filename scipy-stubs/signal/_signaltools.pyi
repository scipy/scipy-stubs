# NOTE: Due to the many false positive overlap mypy errors in this file, we disable the error code, and instead rely on pyright to
# catch incompatible overlapping overloads.

# mypy: disable-error-code=overload-overlap

from collections.abc import Callable, Sequence
from typing import Any, Literal as L, Never, SupportsIndex, overload, type_check_only
from typing_extensions import TypedDict

import numpy as np
import numpy_typing_compat as nptc
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._ltisys import dlti
from .windows._windows import _ToWindow
from scipy._typing import AnyShape, XPArray

__all__ = [
    "choose_conv_method",
    "convolve",
    "convolve2d",
    "correlate",
    "correlate2d",
    "correlation_lags",
    "decimate",
    "deconvolve",
    "detrend",
    "envelope",
    "fftconvolve",
    "filtfilt",
    "hilbert",
    "hilbert2",
    "invres",
    "invresz",
    "lfilter",
    "lfilter_zi",
    "lfiltic",
    "medfilt",
    "medfilt2d",
    "oaconvolve",
    "order_filter",
    "resample",
    "resample_poly",
    "residue",
    "residuez",
    "sosfilt",
    "sosfilt_zi",
    "sosfiltfilt",
    "unique_roots",
    "vectorstrength",
    "wiener",
]

###

type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _3D = tuple[int, int, int]  # ruff: ignore[snake-case-type-alias]
type _JustAnyShape = tuple[Never, Never, Never, Never]

type _Tuple2[_T] = tuple[_T, _T]

type _ConvMethod = L["direct", "fft", "oa"]
type _ToConvMethod = L["auto", _ConvMethod]
type _BoundaryConditions = L["fill", "wrap", "symm"]
type _ResidueType = L["avg", "mean", "min", "minimum", "max", "maximum"]
type _Domain = L["time", "freq"]
type _TrendType = L["linear", "l", "constant", "c"]
type _PadType = L[
    "constant", "line", "mean", "median", "maximum", "minimum",
    "symmetric", "antisymmetric", "reflect", "antireflect", "edge", "smooth", "wrap",
]  # fmt: skip
type _FiltFiltPadType = L["odd", "even", "constant"] | None
type _FiltFiltMethod = L["pad", "gust"]
type _ResidualKind = L["lowpass", "all"]
type _FilterType = L["iir", "fir"]

type _C64_128 = np.complex128 | np.complex64

type _ToArrayMax1D[T, ScalarT: np.generic] = T | ScalarT | onp.ToArray1D[T, ScalarT]
type _ToF32Max1D = onp.ToFloat32 | onp.ToFloat32_1D
type _ToF64Max1D = onp.ToFloat64 | onp.ToFloat64_1D
type _ToC64Max1D = onp.ToComplex64 | onp.ToComplex64_1D
type _ToC128Max1D = onp.ToComplex128 | onp.ToComplex128_1D
type _ToFloatMax1D = onp.ToFloat | onp.ToFloat1D
type _ToComplexMax1D = onp.ToComplex | onp.ToComplex1D
type _ToJustF32Max1D = onp.ToJustFloat32 | onp.ToJustFloat32_1D
type _ToJustC64Max1D = onp.ToJustComplex64 | onp.ToJustComplex64_1D
type _ToJustC128Max1D = onp.ToJustComplex128 | onp.ToJustComplex128_1D
type _ToJustComplexMax1D = onp.ToJustComplex | onp.ToJustComplex1D

# NOTE: mypy accepts any list literal for the recursive `onp.To*ND` aliases
type _ToJustBool123D = onp.ToJustBool1D | onp.ToJustBool2D | onp.ToJustBool3D
type _ToInt123D = onp.ToInt1D | onp.ToInt2D | onp.ToInt3D
type _ToJustI64_123D = onp.ToJustInt64_1D | onp.ToJustInt64_2D | onp.ToJustInt64_3D
type _ToF64_123D = onp.ToFloat64_1D | onp.ToFloat64_2D | onp.ToFloat64_3D
type _ToJustF64_123D = onp.ToJustFloat64_1D | onp.ToJustFloat64_2D | onp.ToJustFloat64_3D
type _ToC128_123D = onp.ToComplex128_1D | onp.ToComplex128_2D | onp.ToComplex128_3D
type _ToJustC128_123D = onp.ToJustComplex128_1D | onp.ToJustComplex128_2D | onp.ToJustComplex128_3D

type _ToWindowOrArray = _ToWindow | onp.ToFloat1D
type _ToWindowOrF32 = _ToWindow | onp.ToFloat32_1D
type _ToResampleWindow = Callable[[onp.Array1D[np.float64]], onp.ToFloat1D] | onp.ToFloat1D | _ToWindow

# workaround for a strange bug in pyright's overlapping overload detection with `numpy<2.1`
type _WorkaroundForPyright = tuple[Any, *tuple[Any, ...]] | tuple[Any, ...]

@type_check_only
class _ConvMeasureDict(TypedDict, closed=True):
    direct: float
    fft: float
    oa: float

###

# undocumented
@overload
def _valfrommode(mode: L["valid"]) -> L[0]: ...
@overload
def _valfrommode(mode: L["same"]) -> L[1]: ...
@overload
def _valfrommode(mode: L["full"]) -> L[2]: ...
@overload
def _valfrommode(mode: str) -> int: ...

# undocumented
@overload
def _bvalfromboundary(boundary: L["fill", "pad"]) -> L[0]: ...
@overload
def _bvalfromboundary(boundary: L["symm", "symmetric"]) -> L[4]: ...
@overload
def _bvalfromboundary(boundary: L["wrap", "circular"]) -> L[8]: ...
@overload
def _bvalfromboundary(boundary: L["reflect"]) -> L[16]: ...
@overload
def _bvalfromboundary(boundary: str) -> int: ...

#
@overload
def choose_conv_method(
    in1: onp.ToComplexND | XPArray, in2: onp.ToComplexND | XPArray, mode: onp.ConvolveMode = "full", measure: onp.ToFalse = False
) -> L["direct", "fft"]: ...
@overload
def choose_conv_method(
    in1: onp.ToComplexND | XPArray, in2: onp.ToComplexND | XPArray, mode: onp.ConvolveMode, measure: onp.ToTrue
) -> tuple[_ConvMethod, _ConvMeasureDict]: ...
@overload
def choose_conv_method(
    in1: onp.ToComplexND | XPArray, in2: onp.ToComplexND | XPArray, mode: onp.ConvolveMode = "full", *, measure: onp.ToTrue
) -> tuple[_ConvMethod, _ConvMeasureDict]: ...

# NOTE: keep in sync with `correlate`
@overload  # array API
def convolve[ArrayT: XPArray](
    in1: ArrayT, in2: XPArray, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> ArrayT: ...
@overload  # ?d, Nd generic  (workaround)
def convolve[ScalarT: npc.number | np.bool](
    in1: onp.ArrayND[ScalarT, _JustAnyShape],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    method: _ToConvMethod = "auto",
) -> onp.ArrayND[ScalarT]: ...
@overload  # Nd, ?d generic  (workaround)
def convolve[ScalarT: npc.number | np.bool](
    in1: op.Just[onp.ArrayND[ScalarT]],
    in2: onp.ArrayND[ScalarT, _JustAnyShape],
    mode: onp.ConvolveMode = "full",
    method: _ToConvMethod = "auto",
) -> onp.ArrayND[ScalarT]: ...
@overload  # generic
def convolve[AnyShapeT: (_1D, _2D, _3D), ScalarT: npc.number | np.bool](
    in1: nptc.CanArray[AnyShapeT, np.dtype[ScalarT]],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    method: _ToConvMethod = "auto",
) -> onp.ArrayND[ScalarT, AnyShapeT]: ...
@overload  # ~float64, +float64
def convolve(
    in1: _ToJustF64_123D, in2: _ToF64_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64
def convolve(
    in1: _ToF64_123D, in2: _ToJustF64_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.float64]: ...
@overload  # ~bool, ~bool
def convolve(
    in1: _ToJustBool123D, in2: _ToJustBool123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.bool]: ...
@overload  # ~int64, +int64
def convolve(
    in1: _ToJustI64_123D, in2: _ToInt123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.int64]: ...
@overload  # +int64, ~int64
def convolve(
    in1: _ToInt123D, in2: _ToJustI64_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.int64]: ...
@overload  # ~complex128, +complex128
def convolve(
    in1: _ToJustC128_123D, in2: _ToC128_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, ~complex128
def convolve(
    in1: _ToC128_123D, in2: _ToJustC128_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.complex128]: ...
@overload  # fallback
def convolve(
    in1: onp.ToComplexND, in2: onp.ToComplexND, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...

# NOTE: keep in sync with `convolve`
@overload  # array API
def correlate[ArrayT: XPArray](
    in1: ArrayT, in2: XPArray, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> ArrayT: ...
@overload  # ?d, Nd generic  (workaround)
def correlate[ScalarT: npc.number | np.bool](
    in1: onp.ArrayND[ScalarT, _JustAnyShape],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    method: _ToConvMethod = "auto",
) -> onp.ArrayND[ScalarT]: ...
@overload  # Nd, ?d generic  (workaround)
def correlate[ScalarT: npc.number | np.bool](
    in1: op.Just[onp.ArrayND[ScalarT]],
    in2: onp.ArrayND[ScalarT, _JustAnyShape],
    mode: onp.ConvolveMode = "full",
    method: _ToConvMethod = "auto",
) -> onp.ArrayND[ScalarT]: ...
@overload  # generic
def correlate[AnyShapeT: (_1D, _2D, _3D), ScalarT: npc.number | np.bool](
    in1: nptc.CanArray[AnyShapeT, np.dtype[ScalarT]],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    method: _ToConvMethod = "auto",
) -> onp.ArrayND[ScalarT, AnyShapeT]: ...
@overload  # ~float64, +float64
def correlate(
    in1: _ToJustF64_123D, in2: _ToF64_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64
def correlate(
    in1: _ToF64_123D, in2: _ToJustF64_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.float64]: ...
@overload  # ~bool, ~bool
def correlate(
    in1: _ToJustBool123D, in2: _ToJustBool123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.bool]: ...
@overload  # ~int64, +int64
def correlate(
    in1: _ToJustI64_123D, in2: _ToInt123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.int64]: ...
@overload  # +int64, ~int64
def correlate(
    in1: _ToInt123D, in2: _ToJustI64_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.int64]: ...
@overload  # ~complex128, +complex128
def correlate(
    in1: _ToJustC128_123D, in2: _ToC128_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, ~complex128
def correlate(
    in1: _ToC128_123D, in2: _ToJustC128_123D, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[np.complex128]: ...
@overload  # fallback
def correlate(
    in1: onp.ToComplexND, in2: onp.ToComplexND, mode: onp.ConvolveMode = "full", method: _ToConvMethod = "auto"
) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...

# NOTE: keep in sync with `correlate2d`
@overload  # array API
def convolve2d[ArrayT: XPArray](
    in1: ArrayT,
    in2: XPArray,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> ArrayT: ...
@overload  # generic
def convolve2d[ScalarT: npc.number | np.bool](
    in1: onp.CanArrayND[ScalarT],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[ScalarT]: ...
@overload  # ~float64, +float64
def convolve2d(
    in1: onp.ToJustFloat64_2D,
    in2: onp.ToFloat64_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.float64]: ...
@overload  # +float64, ~float64
def convolve2d(
    in1: onp.ToFloat64_2D,
    in2: onp.ToJustFloat64_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.float64]: ...
@overload  # ~int64, +int64
def convolve2d(
    in1: onp.ToJustInt64_2D,
    in2: onp.ToInt2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.int64]: ...
@overload  # +int64, ~int64
def convolve2d(
    in1: onp.ToInt2D,
    in2: onp.ToJustInt64_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.int64]: ...
@overload  # ~complex128, +complex128
def convolve2d(
    in1: onp.ToJustComplex128_2D,
    in2: onp.ToComplex128_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[np.complex128]: ...
@overload  # +complex128, ~complex128
def convolve2d(
    in1: onp.ToComplex128_2D,
    in2: onp.ToJustComplex128_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[np.complex128]: ...
@overload  # fallback
def convolve2d(
    in1: onp.ToComplex2D,
    in2: onp.ToComplex2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[Any]: ...

# NOTE: keep in sync with `convolve2d`
@overload  # array API
def correlate2d[ArrayT: XPArray](
    in1: ArrayT,
    in2: XPArray,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> ArrayT: ...
@overload  # generic
def correlate2d[ScalarT: npc.number | np.bool](
    in1: onp.CanArrayND[ScalarT],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[ScalarT]: ...
@overload  # ~float64, +float64
def correlate2d(
    in1: onp.ToJustFloat64_2D,
    in2: onp.ToFloat64_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.float64]: ...
@overload  # +float64, ~float64
def correlate2d(
    in1: onp.ToFloat64_2D,
    in2: onp.ToJustFloat64_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.float64]: ...
@overload  # ~int64, +int64
def correlate2d(
    in1: onp.ToJustInt64_2D,
    in2: onp.ToInt2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.int64]: ...
@overload  # +int64, ~int64
def correlate2d(
    in1: onp.ToInt2D,
    in2: onp.ToJustInt64_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToFloat = 0,
) -> onp.Array2D[np.int64]: ...
@overload  # ~complex128, +complex128
def correlate2d(
    in1: onp.ToJustComplex128_2D,
    in2: onp.ToComplex128_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[np.complex128]: ...
@overload  # +complex128, ~complex128
def correlate2d(
    in1: onp.ToComplex128_2D,
    in2: onp.ToJustComplex128_2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[np.complex128]: ...
@overload  # fallback
def correlate2d(
    in1: onp.ToComplex2D,
    in2: onp.ToComplex2D,
    mode: onp.ConvolveMode = "full",
    boundary: _BoundaryConditions = "fill",
    fillvalue: onp.ToComplex = 0,
) -> onp.Array2D[Any]: ...

# NOTE: keep in sync with `oaconvolve`
@overload  # array API
def fftconvolve[ArrayT: XPArray](
    in1: ArrayT, in2: XPArray, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> ArrayT: ...
@overload  # ?d, Nd float64 | integer | bool, float64 | integer | bool  (workaround)
def fftconvolve(
    in1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    in2: onp.ArrayND[npc.floating64 | npc.integer | np.bool],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d, Nd float32 | float16, float32 | float16  (workaround)
def fftconvolve(
    in1: onp.ArrayND[np.float16 | np.float32, _JustAnyShape],
    in2: onp.ArrayND[np.float16 | np.float32],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float32]: ...
@overload  # ?d, Nd generic dtype  (workaround)
def fftconvolve[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating](
    in1: onp.ArrayND[ScalarT, _JustAnyShape],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[ScalarT]: ...
@overload  # float64 | integer | bool, float64 | integer | bool, generic shape
def fftconvolve[AnyShapeT: (_1D, _2D, _3D)](
    in1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, AnyShapeT],
    in2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, AnyShapeT],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float64, AnyShapeT]: ...
@overload  # float32 | float16, float32 | float16, generic shape
def fftconvolve[AnyShapeT: (_1D, _2D, _3D)](
    in1: onp.ArrayND[np.float16 | np.float32, AnyShapeT],
    in2: onp.ArrayND[np.float16 | np.float32, AnyShapeT],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float32, AnyShapeT]: ...
@overload  # generic dtype, generic, shape
def fftconvolve[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating, AnyShapeT: (_1D, _2D, _3D)](
    in1: onp.ArrayND[ScalarT, AnyShapeT], in2: op.Just[onp.ArrayND[ScalarT]], mode: onp.ConvolveMode = "full", axes: None = None
) -> onp.ArrayND[ScalarT, AnyShapeT]: ...
@overload  # ~float64, +float64
def fftconvolve(
    in1: onp.ToArrayND[float, npc.floating64],
    in2: onp.ToFloat64_ND,
    mode: onp.ConvolveMode = "full",
    axes: AnyShape | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64
def fftconvolve(
    in1: onp.ToFloat64_ND,
    in2: onp.ToArrayND[float, npc.floating64],
    mode: onp.ConvolveMode = "full",
    axes: AnyShape | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ~complex128, +complex128
def fftconvolve(
    in1: onp.ToJustComplex128_ND, in2: onp.ToComplex128_ND, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~complex128, +complex128
def fftconvolve(
    in1: onp.ToComplex128_ND, in2: onp.ToJustComplex128_ND, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd, Nd
def fftconvolve(
    in1: onp.ArrayND[npc.number | np.bool],
    in2: onp.ArrayND[npc.number | np.bool],
    mode: onp.ConvolveMode = "full",
    axes: AnyShape | None = None,
) -> onp.ArrayND[Any]: ...
@overload  # fallback
def fftconvolve(
    in1: onp.ToComplexND, in2: onp.ToComplexND, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...

# NOTE: keep in sync with `fftconvolve`
@overload  # array API
def oaconvolve[ArrayT: XPArray](
    in1: ArrayT, in2: XPArray, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> ArrayT: ...
@overload  # ?d, Nd float64 | integer | bool, float64 | integer | bool  (workaround)
def oaconvolve(
    in1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    in2: onp.ArrayND[npc.floating64 | npc.integer | np.bool],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d, Nd float32 | float16, float32 | float16  (workaround)
def oaconvolve(
    in1: onp.ArrayND[np.float16 | np.float32, _JustAnyShape],
    in2: onp.ArrayND[np.float16 | np.float32],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float32]: ...
@overload  # ?d, Nd generic dtype  (workaround)
def oaconvolve[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating](
    in1: onp.ArrayND[ScalarT, _JustAnyShape],
    in2: op.Just[onp.ArrayND[ScalarT]],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[ScalarT]: ...
@overload  # float64 | integer | bool, float64 | integer | bool, generic shape
def oaconvolve[AnyShapeT: (_1D, _2D, _3D)](
    in1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, AnyShapeT],
    in2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, AnyShapeT],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float64, AnyShapeT]: ...
@overload  # float32 | float16, float32 | float16, generic shape
def oaconvolve[AnyShapeT: (_1D, _2D, _3D)](
    in1: onp.ArrayND[np.float16 | np.float32, AnyShapeT],
    in2: onp.ArrayND[np.float16 | np.float32, AnyShapeT],
    mode: onp.ConvolveMode = "full",
    axes: None = None,
) -> onp.ArrayND[np.float32, AnyShapeT]: ...
@overload  # generic dtype, generic, shape
def oaconvolve[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating, AnyShapeT: (_1D, _2D, _3D)](
    in1: onp.ArrayND[ScalarT, AnyShapeT], in2: op.Just[onp.ArrayND[ScalarT]], mode: onp.ConvolveMode = "full", axes: None = None
) -> onp.ArrayND[ScalarT, AnyShapeT]: ...
@overload  # ~float64, +float64
def oaconvolve(
    in1: onp.ToArrayND[float, npc.floating64],
    in2: onp.ToFloat64_ND,
    mode: onp.ConvolveMode = "full",
    axes: AnyShape | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64
def oaconvolve(
    in1: onp.ToFloat64_ND,
    in2: onp.ToArrayND[float, npc.floating64],
    mode: onp.ConvolveMode = "full",
    axes: AnyShape | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ~complex128, +complex128
def oaconvolve(
    in1: onp.ToJustComplex128_ND, in2: onp.ToComplex128_ND, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~complex128, +complex128
def oaconvolve(
    in1: onp.ToComplex128_ND, in2: onp.ToJustComplex128_ND, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd, Nd
def oaconvolve(
    in1: onp.ArrayND[npc.number | np.bool],
    in2: onp.ArrayND[npc.number | np.bool],
    mode: onp.ConvolveMode = "full",
    axes: AnyShape | None = None,
) -> onp.ArrayND[Any]: ...
@overload  # fallback
def oaconvolve(
    in1: onp.ToComplexND, in2: onp.ToComplexND, mode: onp.ConvolveMode = "full", axes: AnyShape | None = None
) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...

#
@overload  # array API
def deconvolve[ArrayT: XPArray](signal: ArrayT, divisor: XPArray) -> _Tuple2[ArrayT]: ...
@overload  # +float64, +float64
def deconvolve(signal: onp.ToFloat64_1D, divisor: onp.ToFloat64_1D) -> _Tuple2[onp.Array1D[np.float64]]: ...
@overload  # ~longdouble, +floating
def deconvolve(signal: onp.ToJustLongDouble1D, divisor: onp.ToFloat1D) -> _Tuple2[onp.Array1D[np.longdouble]]: ...
@overload  # +floating, ~longdouble
def deconvolve(signal: onp.ToFloat1D, divisor: onp.ToJustLongDouble1D) -> _Tuple2[onp.Array1D[np.longdouble]]: ...
@overload  # ~complex128 | ~complex64, +complex128
def deconvolve(
    signal: onp.ToArray1D[op.JustComplex, _C64_128], divisor: onp.ToComplex128_1D
) -> _Tuple2[onp.Array1D[np.complex128]]: ...
@overload  # +complex128, ~complex128 | ~complex64
def deconvolve(
    signal: onp.ToComplex128_1D, divisor: onp.ToArray1D[op.JustComplex, _C64_128]
) -> _Tuple2[onp.Array1D[np.complex128]]: ...
@overload  # ~clongdouble, +complexfloating
def deconvolve(signal: onp.ToJustCLongDouble1D, divisor: onp.ToComplex1D) -> _Tuple2[onp.Array1D[np.clongdouble]]: ...
@overload  # +complexfloating, ~clongdouble
def deconvolve(signal: onp.ToComplex1D, divisor: onp.ToJustCLongDouble1D) -> _Tuple2[onp.Array1D[np.clongdouble]]: ...
@overload  # fallback
def deconvolve(signal: onp.ToComplex1D, divisor: onp.ToComplex1D) -> _Tuple2[onp.Array1D[Any]]: ...

#
def correlation_lags(in1_len: int, in2_len: int, mode: onp.ConvolveMode = "full") -> onp.Array1D[np.int_]: ...

###

#
@overload  # array API
def lfilter_zi[ArrayT: XPArray](b: ArrayT, a: XPArray | complex) -> ArrayT: ...
@overload  # array API
def lfilter_zi[ArrayT: XPArray](b: complex, a: ArrayT) -> ArrayT: ...
@overload  # ~float64, ~float64
def lfilter_zi(
    b: _ToArrayMax1D[float, npc.floating64 | npc.integer | np.bool],
    a: _ToArrayMax1D[float, npc.floating64 | npc.integer | np.bool],
) -> onp.Array1D[np.float64]: ...
@overload  # +float64, ~float64
def lfilter_zi(b: npc.floating64 | onp.ToJustFloat64_1D, a: _ToF64Max1D) -> onp.Array1D[np.float64]: ...
@overload  # ~float64, +float64
def lfilter_zi(b: _ToF64Max1D, a: npc.floating64 | onp.ToJustFloat64_1D) -> onp.Array1D[np.float64]: ...
@overload  # ~float32, +float32
def lfilter_zi(b: _ToJustF32Max1D, a: op.Just[float] | int | _ToF32Max1D) -> onp.Array1D[np.float32]: ...
@overload  # +float32, ~float32
def lfilter_zi(b: op.Just[float] | int | _ToF32Max1D, a: _ToJustF32Max1D) -> onp.Array1D[np.float32]: ...
@overload  # +complex128, ~complex128
def lfilter_zi(b: npc.complexfloating128 | onp.ToJustComplex128_1D, a: _ToC128Max1D) -> onp.Array1D[np.complex128]: ...
@overload  # ~complex128, +complex128
def lfilter_zi(b: _ToC128Max1D, a: npc.complexfloating128 | onp.ToJustComplex128_1D) -> onp.Array1D[np.complex128]: ...
@overload  # +complex64, ~complex64
def lfilter_zi(b: _ToJustC64Max1D, a: op.JustComplex | op.Just[float] | int | _ToC64Max1D) -> onp.Array1D[np.complex64]: ...
@overload  # ~complex64, +complex64
def lfilter_zi(b: op.JustComplex | op.Just[float] | int | _ToC64Max1D, a: _ToJustC64Max1D) -> onp.Array1D[np.complex64]: ...
@overload  # fallback
def lfilter_zi(b: _ToComplexMax1D, a: _ToComplexMax1D) -> onp.Array1D[Any]: ...

#
@overload  # array API
def lfiltic[ArrayT: XPArray](b: XPArray | complex, a: XPArray | complex, y: ArrayT, x: XPArray | None = None) -> ArrayT: ...
@overload  # ~float64 | integer, +float64, +float64, +float64 | None
def lfiltic(
    b: _ToArrayMax1D[float, np.float64 | npc.integer], a: _ToF64Max1D, y: _ToF64Max1D, x: _ToF64Max1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # +float64, ~float64 | integer, +float64, +float64 | None
def lfiltic(
    b: _ToF64Max1D, a: _ToArrayMax1D[float, np.float64 | npc.integer], y: _ToF64Max1D, x: _ToF64Max1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # +float64, +float64, ~float64 | integer, +float64 | None
def lfiltic(
    b: _ToF64Max1D, a: _ToF64Max1D, y: _ToArrayMax1D[float, np.float64 | npc.integer], x: _ToF64Max1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # ~float32, +float32, +float32, +float32 | None
def lfiltic(b: _ToJustF32Max1D, a: _ToF32Max1D, y: _ToF32Max1D, x: _ToF32Max1D | None = None) -> onp.Array1D[np.float32]: ...
@overload  # +float32, ~float32, +float32, +float32 | None
def lfiltic(b: _ToF32Max1D, a: _ToJustF32Max1D, y: _ToF32Max1D, x: _ToF32Max1D | None = None) -> onp.Array1D[np.float32]: ...
@overload  # +float32, +float32, ~float32, +float32 | None
def lfiltic(b: _ToF32Max1D, a: _ToF32Max1D, y: _ToJustF32Max1D, x: _ToF32Max1D | None = None) -> onp.Array1D[np.float32]: ...
@overload  # ~complex128, +complex128, +complex128, +complex128 | None
def lfiltic(
    b: _ToJustC128Max1D, a: _ToC128Max1D, y: _ToC128Max1D, x: _ToC128Max1D | None = None
) -> onp.Array1D[np.complex128]: ...
@overload  # +complex128, ~complex128, +complex128, +complex128 | None
def lfiltic(
    b: _ToC128Max1D, a: _ToJustC128Max1D, y: _ToC128Max1D, x: _ToC128Max1D | None = None
) -> onp.Array1D[np.complex128]: ...
@overload  # +complex128, +complex128, ~complex128, +complex128 | None
def lfiltic(
    b: _ToC128Max1D, a: _ToC128Max1D, y: _ToJustC128Max1D, x: _ToC128Max1D | None = None
) -> onp.Array1D[np.complex128]: ...
@overload  # ~complex64, +complex64, +complex64, +complex64 | None
def lfiltic(b: _ToJustC64Max1D, a: _ToC64Max1D, y: _ToC64Max1D, x: _ToC64Max1D | None = None) -> onp.Array1D[np.complex64]: ...
@overload  # +complex64, ~complex64, +complex64, +complex64 | None
def lfiltic(b: _ToC64Max1D, a: _ToJustC64Max1D, y: _ToC64Max1D, x: _ToC64Max1D | None = None) -> onp.Array1D[np.complex64]: ...
@overload  # +complex64, +complex64, ~complex64, +complex64 | None
def lfiltic(b: _ToC64Max1D, a: _ToC64Max1D, y: _ToJustC64Max1D, x: _ToC64Max1D | None = None) -> onp.Array1D[np.complex64]: ...
@overload  # fallback
def lfiltic(b: _ToComplexMax1D, a: _ToComplexMax1D, y: _ToComplexMax1D, x: _ToComplexMax1D | None = None) -> onp.Array1D[Any]: ...

#
@overload  # array API
def lfilter[ArrayT: XPArray](
    b: XPArray | complex, a: XPArray | complex, x: ArrayT, axis: int = -1, zi: None = None
) -> ArrayT: ...
@overload  # array API
def lfilter[ArrayT: XPArray](
    b: XPArray | complex, a: XPArray | complex, x: ArrayT, axis: int = -1, *, zi: XPArray
) -> _Tuple2[ArrayT]: ...
@overload  # ~float64 | integer, +float64, +float64, zi: None (default)
def lfilter(
    b: _ToArrayMax1D[float, np.float64 | npc.integer], a: _ToF64Max1D, x: onp.ToFloat64_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # ~float64 | integer, +float64, +float64, *, zi: +float64
def lfilter(
    b: _ToArrayMax1D[float, np.float64 | npc.integer],
    a: _ToF64Max1D,
    x: onp.ToFloat64_ND,
    axis: int = -1,
    *,
    zi: onp.ToFloat64_ND,
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # +float64, ~float64 | integer, +float64, zi: None (default)
def lfilter(
    b: _ToF64Max1D, a: _ToArrayMax1D[float, np.float64 | npc.integer], x: onp.ToFloat64_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64 | integer, +float64, zi: *, zi: +float64
def lfilter(
    b: _ToF64Max1D,
    a: _ToArrayMax1D[float, np.float64 | npc.integer],
    x: onp.ToFloat64_ND,
    axis: int = -1,
    *,
    zi: onp.ToFloat64_ND,
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # +float64, +float64, ~float64 | integer, zi: None (default)
def lfilter(
    b: _ToF64Max1D, a: _ToF64Max1D, x: onp.ToArrayND[float, np.float64 | npc.integer], axis: int = -1, zi: None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, +float64, ~float64 | integer, *, zi: +float64
def lfilter(
    b: _ToF64Max1D, a: _ToF64Max1D, x: onp.ToArrayND[float, np.float64 | npc.integer], axis: int = -1, *, zi: onp.ToFloat64_ND
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # +float32, +float32, +float32, zi: None (default)
def lfilter(b: _ToF32Max1D, a: _ToF32Max1D, x: onp.ToFloat32_ND, axis: int = -1, zi: None = None) -> onp.ArrayND[np.float32]: ...
@overload  # ~float32, +float32, +float32, *, zi: +float32
def lfilter(
    b: _ToJustF32Max1D, a: _ToF32Max1D, x: onp.ToFloat32_ND, axis: int = -1, *, zi: onp.ToFloat32_ND
) -> _Tuple2[onp.ArrayND[np.float32]]: ...
@overload  # +float32, ~float32, +float32, *, zi: +float32
def lfilter(
    b: _ToF32Max1D, a: _ToJustF32Max1D, x: onp.ToFloat32_ND, axis: int = -1, *, zi: onp.ToFloat32_ND
) -> _Tuple2[onp.ArrayND[np.float32]]: ...
@overload  # +float32, +float32, ~float32, *, zi: +float32
def lfilter(
    b: _ToF32Max1D, a: _ToF32Max1D, x: onp.ToJustFloat32_ND, axis: int = -1, *, zi: onp.ToFloat32_ND
) -> _Tuple2[onp.ArrayND[np.float32]]: ...
@overload  # ~complex128, +complex128, +complex128, zi: None (default)
def lfilter(
    b: _ToJustC128Max1D, a: _ToC128Max1D, x: onp.ToComplex128_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~complex128, +complex128, +complex128, *, zi: +complex128
def lfilter(
    b: _ToJustC128Max1D, a: _ToC128Max1D, x: onp.ToComplex128_ND, axis: int = -1, *, zi: onp.ToComplex128_ND
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # +complex128, ~complex128, +complex128, zi: None (default)
def lfilter(
    b: _ToC128Max1D, a: _ToJustC128Max1D, x: onp.ToComplex128_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, ~complex128, +complex128, *, zi: +complex128
def lfilter(
    b: _ToC128Max1D, a: _ToJustC128Max1D, x: onp.ToComplex128_ND, axis: int = -1, *, zi: onp.ToComplex128_ND
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # +complex128, +complex128, ~complex128, zi: None (default)
def lfilter(
    b: _ToC128Max1D, a: _ToC128Max1D, x: onp.ToJustComplex128_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, +complex128, ~complex128, *, zi: +complex128
def lfilter(
    b: _ToC128Max1D, a: _ToC128Max1D, x: onp.ToJustComplex128_ND, axis: int = -1, *, zi: onp.ToComplex128_ND
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # ~complex64, +complex64, +complex64, zi: None (default)
def lfilter(
    b: _ToJustC64Max1D, a: _ToC64Max1D, x: onp.ToComplex64_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex64]: ...
@overload  # ~complex64, +complex64, +complex64, *, zi: +complex64
def lfilter(
    b: _ToJustC64Max1D, a: _ToC64Max1D, x: onp.ToComplex64_ND, axis: int = -1, *, zi: onp.ToComplex64_ND
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # +complex64, ~complex64, +complex64, zi: None (default)
def lfilter(
    b: _ToC64Max1D, a: _ToJustC64Max1D, x: onp.ToComplex64_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex64]: ...
@overload  # +complex64, ~complex64, +complex64, *, zi: +complex64
def lfilter(
    b: _ToC64Max1D, a: _ToJustC64Max1D, x: onp.ToComplex64_ND, axis: int = -1, *, zi: onp.ToComplex64_ND
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # +complex64, +complex64, ~complex64, zi: None (default)
def lfilter(
    b: _ToC64Max1D, a: _ToC64Max1D, x: onp.ToJustComplex64_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex64]: ...
@overload  # +complex64, +complex64, ~complex64, *, zi: +complex64
def lfilter(
    b: _ToC64Max1D, a: _ToC64Max1D, x: onp.ToJustComplex64_ND, axis: int = -1, *, zi: onp.ToComplex64_ND
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # fallback, zi: None (default)
def lfilter(b: _ToComplexMax1D, a: _ToComplexMax1D, x: onp.ToComplexND, axis: int = -1, zi: None = None) -> onp.ArrayND[Any]: ...
@overload  # fallback, *, zi: +complex
def lfilter(
    b: _ToComplexMax1D, a: _ToComplexMax1D, x: onp.ToComplexND, axis: int = -1, *, zi: onp.ToComplexND
) -> _Tuple2[onp.ArrayND[Any]]: ...

#
@overload  # array API
def filtfilt[ArrayT: XPArray](
    b: XPArray | complex,
    a: XPArray | complex,
    x: ArrayT,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> ArrayT: ...
@overload  # ~float64 | integer, +float64, +float64
def filtfilt(
    b: _ToArrayMax1D[float, np.float64 | npc.integer],
    a: _ToF64Max1D,
    x: onp.ToFloat64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64 | integer, +float64
def filtfilt(
    b: _ToF64Max1D,
    a: _ToArrayMax1D[float, np.float64 | npc.integer],
    x: onp.ToFloat64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, +float64, ~float64 | integer
def filtfilt(
    b: _ToF64Max1D,
    a: _ToF64Max1D,
    x: onp.ToArrayND[float, np.float64 | npc.integer],
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ~float32, +float32, +float32
def filtfilt(
    b: _ToJustF32Max1D,
    a: _ToF32Max1D,
    x: onp.ToFloat32_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.float32]: ...
@overload  # +float32, ~float32, +float32
def filtfilt(
    b: _ToF32Max1D,
    a: _ToJustF32Max1D,
    x: onp.ToFloat32_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.float32]: ...
@overload  # +float32, +float32, ~float32
def filtfilt(
    b: _ToF32Max1D,
    a: _ToF32Max1D,
    x: onp.ToJustFloat32_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.float32]: ...
@overload  # ~complex128, +complex128, +complex128
def filtfilt(
    b: _ToJustC128Max1D,
    a: _ToC128Max1D,
    x: onp.ToComplex128_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, ~complex128, +complex128
def filtfilt(
    b: _ToC128Max1D,
    a: _ToJustC128Max1D,
    x: onp.ToComplex128_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, +complex128, ~complex128
def filtfilt(
    b: _ToC128Max1D,
    a: _ToC128Max1D,
    x: onp.ToJustComplex128_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~complex64, +complex64, +complex64
def filtfilt(
    b: _ToJustC64Max1D,
    a: _ToC64Max1D,
    x: onp.ToComplex64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.complex64]: ...
@overload  # +complex64, ~complex64, +complex64
def filtfilt(
    b: _ToC64Max1D,
    a: _ToJustC64Max1D,
    x: onp.ToComplex64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.complex64]: ...
@overload  # +complex64, +complex64, ~complex64
def filtfilt(
    b: _ToC64Max1D,
    a: _ToC64Max1D,
    x: onp.ToJustComplex64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[np.complex64]: ...
@overload  # fallback
def filtfilt(
    b: _ToComplexMax1D,
    a: _ToComplexMax1D,
    x: onp.ToComplexND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
    method: _FiltFiltMethod = "pad",
    irlen: int | None = None,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def sosfilt_zi[ArrayT: XPArray](sos: ArrayT) -> ArrayT: ...
@overload  # T -> T
def sosfilt_zi[InexactT: npc.inexact](sos: onp.ToArray2D[InexactT, InexactT]) -> onp.Array2D[InexactT]: ...
@overload  # +float -> float64
def sosfilt_zi(sos: onp.ToArray2D[float, np.float64 | npc.integer]) -> onp.Array2D[np.float64]: ...
@overload  # ~complex -> complex128
def sosfilt_zi(sos: onp.ToJustComplex128_2D) -> onp.Array2D[np.complex128]: ...
@overload  # fallback
def sosfilt_zi(sos: onp.ToComplex2D) -> onp.Array2D[Any]: ...

#
@overload  # array API
def sosfilt[ArrayT: XPArray](sos: XPArray, x: ArrayT, axis: int = -1, zi: None = None) -> ArrayT: ...
@overload  # array API
def sosfilt[ArrayT: XPArray](sos: XPArray, x: ArrayT, axis: int = -1, *, zi: XPArray) -> _Tuple2[ArrayT]: ...
@overload  # ~float64 | integer, +float64, zi: None (default)
def sosfilt(
    sos: onp.ToArray2D[float, np.float64 | npc.integer], x: onp.ToFloat64_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # ~float64 | integer, +float64, *, zi: +float64
def sosfilt(
    sos: onp.ToArray2D[float, np.float64 | npc.integer], x: onp.ToFloat64_ND, *, axis: int = -1, zi: onp.ToFloat64_ND
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # +float64, ~float64 | integer, zi: None (default)
def sosfilt(
    sos: onp.ToFloat64_2D, x: onp.ToArrayND[float, np.float64 | npc.integer], axis: int = -1, zi: None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64 | integer, *, zi: +float64
def sosfilt(
    sos: onp.ToFloat64_2D, x: onp.ToArrayND[float, np.float64 | npc.integer], *, axis: int = -1, zi: onp.ToFloat64_ND
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # +float32, +float32, zi: None (default)
def sosfilt(sos: onp.ToFloat32_2D, x: onp.ToFloat32_ND, axis: int = -1, zi: None = None) -> onp.ArrayND[np.float32]: ...
@overload  # ~float32, +float32, *, zi: +float32
def sosfilt(
    sos: onp.ToJustFloat32_2D, x: onp.ToFloat32_ND, *, axis: int = -1, zi: onp.ToFloat32_ND
) -> _Tuple2[onp.ArrayND[np.float32]]: ...
@overload  # +float32, ~float32, *, zi: +float32
def sosfilt(
    sos: onp.ToFloat32_2D, x: onp.ToJustFloat32_ND, *, axis: int = -1, zi: onp.ToFloat32_ND
) -> _Tuple2[onp.ArrayND[np.float32]]: ...
@overload  # ~complex128, +complex128, zi: None (default)
def sosfilt(
    sos: onp.ToJustComplex128_2D, x: onp.ToComplex128_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~complex128, +complex128, *, zi: +complex128
def sosfilt(
    sos: onp.ToJustComplex128_2D, x: onp.ToComplex128_ND, *, axis: int = -1, zi: onp.ToComplex128_ND
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # +complex128, ~complex128, zi: None (default)
def sosfilt(
    sos: onp.ToComplex128_2D, x: onp.ToJustComplex128_ND, axis: int = -1, zi: None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, ~complex128, *, zi: +complex128
def sosfilt(
    sos: onp.ToComplex128_2D, x: onp.ToJustComplex128_ND, *, axis: int = -1, zi: onp.ToComplex128_ND
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # ~complex64, +complex64, zi: None (default)
def sosfilt(sos: onp.ToJustComplex64_2D, x: onp.ToComplex64_ND, axis: int = -1, zi: None = None) -> onp.ArrayND[np.complex64]: ...
@overload  # ~complex64, +complex64, *, zi: +complex64
def sosfilt(
    sos: onp.ToJustComplex64_2D, x: onp.ToComplex64_ND, *, axis: int = -1, zi: onp.ToComplex64_ND
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # +complex64, ~complex64, zi: None (default)
def sosfilt(sos: onp.ToComplex64_2D, x: onp.ToJustComplex64_ND, axis: int = -1, zi: None = None) -> onp.ArrayND[np.complex64]: ...
@overload  # +complex64, ~complex64, *, zi: +complex64
def sosfilt(
    sos: onp.ToComplex64_2D, x: onp.ToJustComplex64_ND, *, axis: int = -1, zi: onp.ToComplex64_ND
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # fallback, zi: None (default)
def sosfilt(sos: onp.ToComplex2D, x: onp.ToComplexND, axis: int = -1, zi: None = None) -> onp.ArrayND[Any]: ...
@overload  # fallback, *, zi: +complex
def sosfilt(sos: onp.ToComplex2D, x: onp.ToComplexND, *, axis: int = -1, zi: onp.ToComplexND) -> _Tuple2[onp.ArrayND[Any]]: ...

#
@overload  # array API
def sosfiltfilt[ArrayT: XPArray](
    sos: XPArray, x: ArrayT, axis: int = -1, padtype: _FiltFiltPadType = "odd", padlen: int | None = None
) -> ArrayT: ...
@overload  # ~float64 | integer, +float64
def sosfiltfilt(
    sos: onp.ToArray2D[float, np.float64 | npc.integer],
    x: onp.ToFloat64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # +float64, ~float64 | integer
def sosfiltfilt(
    sos: onp.ToFloat64_2D,
    x: onp.ToArrayND[float, np.float64 | npc.integer],
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ~float32 | ~float16, ~float32 | ~float16
def sosfiltfilt(
    sos: onp.ToJustFloat32_2D | onp.ToJustFloat16_2D,
    x: onp.ToJustFloat32_ND | onp.ToJustFloat16_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
) -> onp.ArrayND[np.float32]: ...
@overload  # ~complex128, +complex128
def sosfiltfilt(
    sos: onp.ToJustComplex128_2D,
    x: onp.ToComplex128_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex128, ~complex128
def sosfiltfilt(
    sos: onp.ToComplex128_2D,
    x: onp.ToJustComplex128_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~complex64, +complex64
def sosfiltfilt(
    sos: onp.ToJustComplex64_2D,
    x: onp.ToComplex64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
) -> onp.ArrayND[np.complex64]: ...
@overload  # +complex64, ~complex64
def sosfiltfilt(
    sos: onp.ToComplex64_2D,
    x: onp.ToJustComplex64_ND,
    axis: int = -1,
    padtype: _FiltFiltPadType = "odd",
    padlen: int | None = None,
) -> onp.ArrayND[np.complex64]: ...
@overload  # fallback
def sosfiltfilt(
    sos: onp.ToComplex2D, x: onp.ToComplexND, axis: int = -1, padtype: _FiltFiltPadType = "odd", padlen: int | None = None
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def order_filter[ArrayT: XPArray](a: ArrayT, domain: XPArray, rank: SupportsIndex) -> ArrayT: ...
@overload
def order_filter[ShapeT: tuple[int, ...], CoFloat64T: np.float64 | np.float32 | npc.integer](
    a: nptc.CanArray[ShapeT, np.dtype[CoFloat64T]], domain: onp.ToFloatND, rank: SupportsIndex
) -> onp.ArrayND[CoFloat64T, ShapeT]: ...
@overload
def order_filter(a: _ToJustF64_123D, domain: onp.ToFloatND, rank: SupportsIndex) -> onp.ArrayND[np.float64]: ...
@overload
def order_filter(a: _ToJustI64_123D, domain: onp.ToFloatND, rank: SupportsIndex) -> onp.ArrayND[np.int_]: ...
@overload
def order_filter(a: onp.ToFloatND, domain: onp.ToFloatND, rank: SupportsIndex) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...

#
@overload  # array API
def medfilt[ArrayT: XPArray](volume: ArrayT, kernel_size: SupportsIndex | onp.ToInt1D | XPArray | None = None) -> ArrayT: ...
@overload
def medfilt[ShapeT: tuple[int, ...], CoFloat64T: np.float64 | np.float32 | npc.integer](
    volume: nptc.CanArray[ShapeT, np.dtype[CoFloat64T]], kernel_size: SupportsIndex | onp.ToInt1D | None = None
) -> onp.ArrayND[CoFloat64T, ShapeT]: ...
@overload
def medfilt(volume: _ToJustF64_123D, kernel_size: SupportsIndex | onp.ToInt1D | None = None) -> onp.ArrayND[np.float64]: ...
@overload
def medfilt(volume: _ToJustI64_123D, kernel_size: SupportsIndex | onp.ToInt1D | None = None) -> onp.ArrayND[np.int_]: ...
@overload
def medfilt(
    volume: onp.ToFloatND, kernel_size: SupportsIndex | onp.ToInt1D | None = None
) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...

#
@overload  # array API
def medfilt2d[ArrayT: XPArray](input: ArrayT, kernel_size: SupportsIndex | onp.ToInt1D | XPArray = 3) -> ArrayT: ...
@overload
def medfilt2d(input: onp.ToJustInt64_2D, kernel_size: SupportsIndex | onp.ToInt1D = 3) -> onp.Array2D[np.int_]: ...
@overload
def medfilt2d(input: onp.ToJustFloat64_2D, kernel_size: SupportsIndex | onp.ToInt1D = 3) -> onp.Array2D[np.float64]: ...
@overload
def medfilt2d[CoFloat64T: np.float64 | np.float32 | npc.integer](
    input: onp.ToArray2D[CoFloat64T, CoFloat64T], kernel_size: SupportsIndex | onp.ToInt1D = 3
) -> onp.Array2D[CoFloat64T]: ...
@overload
def medfilt2d(input: onp.ToFloat2D, kernel_size: SupportsIndex | onp.ToInt1D = 3) -> onp.Array2D[Any]: ...

#
@overload  # array API
def wiener[ArrayT: XPArray](
    im: ArrayT, mysize: SupportsIndex | onp.ToInt1D | XPArray | None = None, noise: float | None = None
) -> ArrayT: ...
@overload  # +float64
def wiener(
    im: onp.ToFloat64_ND, mysize: SupportsIndex | onp.ToInt1D | None = None, noise: float | None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # ~longdouble
def wiener(
    im: onp.ToJustLongDoubleND, mysize: SupportsIndex | onp.ToInt1D | None = None, noise: float | None = None
) -> onp.ArrayND[np.longdouble]: ...
@overload  # ~complex128 | ~complex64
def wiener(
    im: onp.ToArrayND[op.JustComplex, np.complex128 | np.complex64],
    mysize: SupportsIndex | onp.ToInt1D | None = None,
    noise: float | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~clongdouble
def wiener(
    im: onp.ToJustCLongDoubleND, mysize: SupportsIndex | onp.ToInt1D | None = None, noise: float | None = None
) -> onp.ArrayND[np.clongdouble]: ...
@overload  # fallback
def wiener(
    im: onp.ToComplexND, mysize: SupportsIndex | onp.ToInt1D | None = None, noise: float | None = None
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def hilbert[ArrayT: XPArray](x: ArrayT, N: SupportsIndex | None = None, axis: int = -1) -> ArrayT: ...
@overload  # float64 | integer | bool, known shape
def hilbert[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[np.float64 | npc.integer | np.bool]], N: SupportsIndex | None = None, axis: int = -1
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # float32 | float16, known shape
def hilbert[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[np.float32 | np.float16]], N: SupportsIndex | None = None, axis: int = -1
) -> onp.ArrayND[np.complex64, ShapeT]: ...
@overload  # longdouble, known shape
def hilbert[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[npc.floating80]], N: SupportsIndex | None = None, axis: int = -1
) -> onp.ArrayND[np.clongdouble, ShapeT]: ...
@overload  # 1d float64 | integer, unknown shape
def hilbert(
    x: onp.ToArrayStrict1D[float, np.float64 | npc.integer], N: SupportsIndex | None = None, axis: int = -1
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d float64 | integer, unknown shape
def hilbert(
    x: onp.ToArrayStrict2D[float, np.float64 | npc.integer], N: SupportsIndex | None = None, axis: int = -1
) -> onp.Array2D[np.complex128]: ...
@overload  # 3d float64 | integer, unknown shape
def hilbert(
    x: onp.ToArrayStrict3D[float, np.float64 | npc.integer], N: SupportsIndex | None = None, axis: int = -1
) -> onp.Array3D[np.complex128]: ...
@overload  # nd float64 | integer, unknown shape
def hilbert(
    x: onp.ToArrayND[float, np.float64 | npc.integer], N: SupportsIndex | None = None, axis: int = -1
) -> onp.ArrayND[np.complex128, _WorkaroundForPyright]: ...
@overload  # fallback
def hilbert(
    x: onp.ToFloatND, N: SupportsIndex | None = None, axis: int = -1
) -> onp.ArrayND[np.complex128 | Any, _WorkaroundForPyright]: ...

#
# the `| tuple[Any, ...]` in the fallback avoids a false positive overlap in pyright with `numpy<2.1`
@overload  # array API
def hilbert2[ArrayT: XPArray](x: ArrayT, N: int | tuple[int, int] | None = None, axes: tuple[int, int] = (-2, -1)) -> ArrayT: ...
@overload  # float64 | integer | bool, known shape
def hilbert2[Shape2T: tuple[int, int, *tuple[int, ...]]](
    x: nptc.CanArray[Shape2T, np.dtype[np.float64 | npc.integer | np.bool]],
    N: int | tuple[int, int] | None = None,
    axes: tuple[int, int] = (-2, -1),
) -> onp.ArrayND[np.complex128, Shape2T]: ...
@overload  # float32 | float16, known shape
def hilbert2[Shape2T: tuple[int, int, *tuple[int, ...]]](
    x: nptc.CanArray[Shape2T, np.dtype[np.float32 | np.float16]],
    N: int | tuple[int, int] | None = None,
    axes: tuple[int, int] = (-2, -1),
) -> onp.ArrayND[np.complex64, Shape2T]: ...
@overload  # longdouble, known shape
def hilbert2[Shape2T: tuple[int, int, *tuple[int, ...]]](
    x: nptc.CanArray[Shape2T, np.dtype[npc.floating80]], N: int | tuple[int, int] | None = None, axes: tuple[int, int] = (-2, -1)
) -> onp.ArrayND[np.clongdouble, Shape2T]: ...
@overload  # 2d float64 | integer, unknown shape
def hilbert2(
    x: onp.ToArray2D[float, np.float64 | npc.integer], N: int | tuple[int, int] | None = None, axes: tuple[int, int] = (-2, -1)
) -> onp.Array2D[np.complex128]: ...
@overload  # 2d float32 | float16, unknown shape
def hilbert2(
    x: onp.ToJustFloat32_2D | onp.ToJustFloat16_2D, N: int | tuple[int, int] | None = None, axes: tuple[int, int] = (-2, -1)
) -> onp.Array2D[np.complex64]: ...
@overload  # 2d longdouble, unknown shape
def hilbert2(
    x: onp.ToJustLongDoubleStrict1D | onp.ToJustLongDoubleStrict2D,
    N: int | tuple[int, int] | None = None,
    axes: tuple[int, int] = (-2, -1),
) -> onp.Array2D[np.clongdouble]: ...
@overload  # fallback
def hilbert2(
    x: onp.ToFloat1D | onp.ToFloat2D | onp.ToFloat3D | Sequence[onp.ToFloat3D],
    N: int | tuple[int, int] | None = None,
    axes: tuple[int, int] = (-2, -1),
) -> onp.ArrayND[np.complex128 | Any, tuple[int, int, *tuple[Any, ...]] | tuple[Any, ...]]: ...

###

#
@overload  # array API
def detrend[ArrayT: XPArray](
    data: ArrayT, axis: int = -1, type: _TrendType = "linear", bp: int | XPArray = 0, overwrite_data: bool = False
) -> ArrayT: ...
@overload  # +f64
def detrend(
    data: onp.ToIntND | onp.ToJustFloat64_ND | onp.ToJustFloat16_ND,
    axis: int = -1,
    type: _TrendType = "linear",
    bp: int | onp.ToJustIntND = 0,
    overwrite_data: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # f32
def detrend(
    data: onp.ToJustFloat32_ND,
    axis: int = -1,
    type: _TrendType = "linear",
    bp: int | onp.ToJustIntND = 0,
    overwrite_data: bool = False,
) -> onp.ArrayND[np.float32]: ...
@overload  # c64
def detrend(
    data: onp.ToJustComplex64_ND,
    axis: int = -1,
    type: _TrendType = "linear",
    bp: int | onp.ToJustIntND = 0,
    overwrite_data: bool = False,
) -> onp.ArrayND[np.complex64]: ...
@overload  # c128
def detrend(
    data: onp.ToJustComplex128_ND,
    axis: int = -1,
    type: _TrendType = "linear",
    bp: int | onp.ToJustIntND = 0,
    overwrite_data: bool = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # fallback
def detrend(
    data: onp.ToComplexND,
    axis: int = -1,
    type: _TrendType = "linear",
    bp: int | onp.ToJustIntND = 0,
    overwrite_data: bool = False,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def unique_roots[ArrayT: XPArray](p: ArrayT, tol: float = 0.001, rtype: _ResidueType = "min") -> _Tuple2[ArrayT]: ...
@overload  # f64
def unique_roots(
    p: onp.ToJustFloat64_1D, tol: float = 0.001, rtype: _ResidueType = "min"
) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.int_]]: ...
@overload  # i64, rtype: min | max
def unique_roots(
    p: onp.ToJustInt64_1D, tol: float = 0.001, rtype: L["min", "minimum", "max", "maximum"] = "min"
) -> tuple[onp.Array1D[np.int_], onp.Array1D[np.int_]]: ...
@overload  # c128
def unique_roots(
    p: onp.ToJustComplex128_1D, tol: float = 0.001, rtype: _ResidueType = "min"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.int_]]: ...
@overload  # T: inexact
def unique_roots[InexactT: npc.inexact](
    p: onp.ToArray1D[InexactT, InexactT], tol: float = 0.001, rtype: _ResidueType = "min"
) -> tuple[onp.Array1D[InexactT], onp.Array1D[np.int_]]: ...
@overload  # fallback
def unique_roots(
    p: onp.ToComplex1D, tol: float = 0.001, rtype: _ResidueType = "min"
) -> tuple[onp.Array1D[Any], onp.Array1D[np.int_]]: ...

#
@overload  # array API
def residue[ArrayT: XPArray](
    b: XPArray | complex, a: ArrayT, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # real
def residue(
    b: _ToFloatMax1D, a: onp.ToFloat1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64]]: ...
@overload  # complex b
def residue(
    b: _ToJustComplexMax1D, a: onp.ToComplex1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]]: ...
@overload  # complex a
def residue(
    b: _ToComplexMax1D, a: onp.ToJustComplex1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]]: ...
@overload  # fallback
def residue(
    b: _ToComplexMax1D, a: onp.ToComplex1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.complex128 | Any], onp.Array1D[np.float64 | np.complex128]]: ...

#
@overload  # array API
def residuez[ArrayT: XPArray](
    b: XPArray | complex, a: ArrayT, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # real
def residuez(
    b: _ToFloatMax1D, a: onp.ToFloat1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64]]: ...
@overload  # complex b
def residuez(
    b: _ToJustComplexMax1D, a: onp.ToComplex1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]]: ...
@overload  # complex a
def residuez(
    b: _ToComplexMax1D, a: onp.ToJustComplex1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], onp.Array1D[np.float64 | np.complex128]]: ...
@overload  # fallback
def residuez(
    b: _ToComplexMax1D, a: onp.ToComplex1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.complex128 | Any], onp.Array1D[np.float64 | np.complex128]]: ...

#
@overload  # array API
def invres[ArrayT: XPArray](
    r: ArrayT, p: XPArray, k: XPArray | complex, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> _Tuple2[ArrayT]: ...
@overload  # real
def invres(
    r: _ToFloatMax1D, p: _ToFloatMax1D, k: _ToFloatMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
@overload  # complex r
def invres(
    r: _ToJustComplexMax1D, p: _ToFloatMax1D, k: _ToComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]]: ...
@overload  # complex k
def invres(
    r: _ToComplexMax1D, p: _ToFloatMax1D, k: _ToJustComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]]: ...
@overload  # complex p
def invres(
    r: _ToComplexMax1D, p: _ToJustComplexMax1D, k: _ToComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]]: ...
@overload  # fallback
def invres(
    r: _ToComplexMax1D, p: _ToComplexMax1D, k: _ToComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[Any], onp.Array1D[Any]]: ...

#
@overload  # array API
def invresz[ArrayT: XPArray](
    r: ArrayT, p: XPArray, k: XPArray | complex, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> _Tuple2[ArrayT]: ...
@overload  # real
def invresz(
    r: _ToFloatMax1D, p: _ToFloatMax1D, k: _ToFloatMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
@overload  # complex r
def invresz(
    r: _ToJustComplexMax1D, p: _ToFloatMax1D, k: _ToComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]]: ...
@overload  # complex k
def invresz(
    r: _ToComplexMax1D, p: _ToFloatMax1D, k: _ToJustComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.float64]]: ...
@overload  # complex p
def invresz(
    r: _ToComplexMax1D, p: _ToJustComplexMax1D, k: _ToComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128]]: ...
@overload  # fallback
def invresz(
    r: _ToComplexMax1D, p: _ToComplexMax1D, k: _ToComplexMax1D, tol: float = 0.001, rtype: _ResidueType = "avg"
) -> tuple[onp.Array1D[Any], onp.Array1D[Any]]: ...

#
@overload  # array API
def resample[ArrayT: XPArray](
    x: ArrayT,
    num: SupportsIndex,
    t: None = None,
    axis: int = 0,
    window: _ToWindow | Callable[[Any], XPArray] | XPArray | None = None,
    domain: _Domain = "time",
) -> ArrayT: ...
@overload  # array API
def resample[ArrayT: XPArray](
    x: ArrayT,
    num: SupportsIndex,
    t: XPArray,
    axis: int = 0,
    window: _ToWindow | Callable[[Any], XPArray] | XPArray | None = None,
    domain: _Domain = "time",
) -> _Tuple2[ArrayT]: ...
@overload  # ~f64 | ~f80 | ~c128 | ~c160, known shape, t=None (default)
def resample[ShapeT: tuple[int, ...], InexactT: npc.inexact64 | npc.inexact80](
    x: nptc.CanArray[ShapeT, np.dtype[InexactT]],
    num: SupportsIndex,
    t: None = None,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # ~f64 | ~f80 | ~c128 | ~c160, known shape, t=<given>
def resample[ShapeT: tuple[int, ...], InexactT: npc.inexact64 | npc.inexact80](
    x: nptc.CanArray[ShapeT, np.dtype[InexactT]],
    num: SupportsIndex,
    t: onp.ToFloat1D,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> tuple[onp.ArrayND[InexactT, ShapeT], onp.Array1D[np.float64]]: ...
@overload  # ~f32 | ~c64, known shape, num: int, window: +f32 | None, t=None (default)
def resample[ShapeT: tuple[int, ...], InexactT: npc.inexact32](
    x: nptc.CanArray[ShapeT, np.dtype[InexactT]],
    num: int,
    t: None = None,
    axis: int = 0,
    window: onp.ToFloat32_1D | None = None,
    domain: _Domain = "time",
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # ~f32 | ~c64, known shape, num: int, window: +f32 | None, t=<given>
def resample[ShapeT: tuple[int, ...], InexactT: npc.inexact32](
    x: nptc.CanArray[ShapeT, np.dtype[InexactT]],
    num: int,
    t: onp.ToFloat1D,
    axis: int = 0,
    window: onp.ToFloat32_1D | None = None,
    domain: _Domain = "time",
) -> tuple[onp.ArrayND[InexactT, ShapeT], onp.Array1D[np.float64]]: ...
@overload  # +integer, known shape, t=None (default)
def resample[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[npc.integer | np.bool]],
    num: SupportsIndex,
    t: None = None,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # +integer, known shape, t=<given>
def resample[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[npc.integer | np.bool]],
    num: SupportsIndex,
    t: onp.ToFloat1D,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> tuple[onp.ArrayND[np.float64, ShapeT], onp.Array1D[np.float64]]: ...
@overload  # ~f16, known shape, num: int, window: +f32 | None, t=None (default)
def resample[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[np.float16]],
    num: int,
    t: None = None,
    axis: int = 0,
    window: onp.ToFloat32_1D | None = None,
    domain: _Domain = "time",
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload  # ~f16, known shape, num: int, window: +f32 | None, t=<given>
def resample[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[np.float16]],
    num: int,
    t: onp.ToFloat1D,
    axis: int = 0,
    window: onp.ToFloat32_1D | None = None,
    domain: _Domain = "time",
) -> tuple[onp.ArrayND[np.float32, ShapeT], onp.Array1D[np.float64]]: ...
@overload  # +float, unknown shape, t=None (default)
def resample(
    x: onp.ToArrayND[float, np.float64],
    num: SupportsIndex,
    t: None = None,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> onp.ArrayND[np.float64]: ...
@overload  # +float, unknown shape, t=<given>
def resample(
    x: onp.ToArrayND[float, np.float64],
    num: SupportsIndex,
    t: onp.ToFloat1D,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> tuple[onp.ArrayND[np.float64], onp.Array1D[np.float64]]: ...
@overload  # ~complex, unknown shape, t=None (default)
def resample(
    x: onp.ToJustComplex128_ND,
    num: SupportsIndex,
    t: None = None,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> onp.ArrayND[np.complex128]: ...
@overload  # ~complex, unknown shape, t=<given>
def resample(
    x: onp.ToJustComplex128_ND,
    num: SupportsIndex,
    t: onp.ToFloat1D,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> tuple[onp.ArrayND[np.complex128], onp.Array1D[np.float64]]: ...
@overload  # unknown dtype, unknown shape, t=None (default)
def resample(
    x: onp.ToComplexND,
    num: SupportsIndex,
    t: None = None,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...
@overload  # unknown dtype, unknown shape, t=<given>
def resample(
    x: onp.ToComplexND,
    num: SupportsIndex,
    t: onp.ToFloat1D,
    axis: int = 0,
    window: _ToResampleWindow | None = None,
    domain: _Domain = "time",
) -> tuple[onp.ArrayND[Any, _WorkaroundForPyright], onp.Array1D[np.float64]]: ...

# NOTE: This does not support the (useless) `up == down` case, which at runtime can return ANY dtype.
@overload  # array API
def resample_poly[ArrayT: XPArray](
    x: ArrayT,
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindow | XPArray = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> ArrayT: ...
@overload  # ~f64 | ~c128, known shape
def resample_poly[ShapeT: tuple[int, ...], InexactT: npc.inexact64](
    x: nptc.CanArray[ShapeT, np.dtype[InexactT]],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrArray = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # ~f32 | ~c64, known shape, window: +f32
def resample_poly[ShapeT: tuple[int, ...], InexactT: npc.inexact32](
    x: nptc.CanArray[ShapeT, np.dtype[InexactT]],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrF32 = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # ~f32 | ~f16, known shape, window: ~f64
def resample_poly[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[np.float32 | np.float16]],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    *,
    window: onp.ToJustFloat64_1D,
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # +integer, known shape
def resample_poly[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[npc.integer | np.bool]],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrArray = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # ~f16, known shape, window: +f32
def resample_poly[ShapeT: tuple[int, ...]](
    x: nptc.CanArray[ShapeT, np.dtype[np.float16]],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrF32 = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload  # +float, 1d
def resample_poly(
    x: Sequence[float],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrArray = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # +float, unknown shape
def resample_poly(
    x: onp.ToArrayND[float, np.float64],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrArray = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ~complex, 1d
def resample_poly(
    x: Sequence[op.JustComplex | np.complex128],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrArray = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.Array1D[np.complex128]: ...
@overload  # ~complex, unknown shape
def resample_poly(
    x: onp.SequenceND[op.JustComplex | np.complex128],
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindowOrArray = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # unknown dtype, unknown shape
def resample_poly(
    x: onp.ToComplex128_ND,
    up: SupportsIndex,
    down: SupportsIndex,
    axis: int = 0,
    window: _ToWindow | onp.ToComplex1D = ("kaiser", 5.0),
    padtype: _PadType = "constant",
    cval: float | None = None,
) -> onp.ArrayND[Any, _WorkaroundForPyright]: ...

# `float16` is upcast to `float64`, while `float32` (and `float64`) retain their dtype
@overload  # f64
def decimate(
    x: onp.ToArrayND[float, np.float64 | np.float16 | npc.integer | np.bool],
    q: SupportsIndex,
    n: SupportsIndex | None = None,
    ftype: _FilterType = "iir",
    axis: int = -1,
    zero_phase: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # c128
def decimate(
    x: onp.ToJustComplex128_ND,
    q: SupportsIndex,
    n: SupportsIndex | None = None,
    ftype: _FilterType | dlti = "iir",
    axis: int = -1,
    zero_phase: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload  # T: inexact
def decimate[InexactT: npc.inexact](
    x: onp.CanArrayND[InexactT],
    q: SupportsIndex,
    n: SupportsIndex | None = None,
    ftype: _FilterType = "iir",
    axis: int = -1,
    zero_phase: bool = True,
) -> onp.ArrayND[InexactT]: ...
@overload  # fallback
def decimate(
    x: onp.ToComplexND,
    q: SupportsIndex,
    n: SupportsIndex | None = None,
    ftype: _FilterType | dlti = "iir",
    axis: int = -1,
    zero_phase: bool = True,
) -> onp.ArrayND[Any]: ...

# complex periods are always cast to float64, and therefore not supported here
@overload  # array API
def vectorstrength[ArrayT: XPArray](events: ArrayT, period: float | XPArray) -> _Tuple2[ArrayT]: ...
@overload  # 0d ~f64
def vectorstrength(events: _ToFloatMax1D, period: float | npc.integer) -> _Tuple2[np.float64]: ...
@overload  # 1d ~f64
def vectorstrength(
    events: _ToFloatMax1D, period: onp.ToArray1D[float, npc.floating64 | npc.integer | np.bool]
) -> _Tuple2[onp.Array1D[np.float64]]: ...
@overload  # 0d, fallback
def vectorstrength(events: _ToFloatMax1D, period: onp.ToFloat) -> _Tuple2[np.float64 | Any]: ...
@overload  # 1d, fallback
def vectorstrength(events: _ToFloatMax1D, period: onp.ToFloat1D) -> _Tuple2[onp.Array1D[np.float64 | Any]]: ...

#
@overload  # array API
def envelope[ArrayT: XPArray](
    z: ArrayT,
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind | None = "lowpass",
    axis: int = -1,
) -> ArrayT: ...
@overload  # ?d f16  (workaround)
def envelope(
    z: onp.ArrayND[np.float16, _JustAnyShape],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.ArrayND[np.float32]: ...
@overload  # ?d  (workaround)
def envelope[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating](
    z: onp.ArrayND[ScalarT, _JustAnyShape],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.ArrayND[ScalarT]: ...
@overload
def envelope(
    z: onp.Array1D[np.float16],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.Array2D[np.float32]: ...
@overload
def envelope(
    z: onp.Array2D[np.float16],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.Array3D[np.float32]: ...
@overload
def envelope(
    z: onp.ArrayND[np.float16],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.ArrayND[np.float32]: ...
@overload
def envelope[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating](
    z: onp.Array1D[ScalarT],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.Array2D[ScalarT]: ...
@overload
def envelope[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating](
    z: onp.Array2D[ScalarT],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.Array3D[ScalarT]: ...
@overload
def envelope[ScalarT: np.float32 | np.float64 | npc.floating80 | npc.complexfloating](
    z: onp.ArrayND[ScalarT],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.ArrayND[ScalarT]: ...
@overload
def envelope(
    z: onp.ArrayND[npc.integer | np.bool],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: _ResidualKind = "lowpass",
    axis: int = -1,
) -> onp.ArrayND[np.float64]: ...
@overload
def envelope[ShapeT: tuple[int, ...]](
    z: onp.ArrayND[np.float16 | np.complex64, ShapeT],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: None,
    axis: int = -1,
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload
def envelope[FloatT: np.float32 | np.float64 | npc.floating80, ShapeT: tuple[int, ...]](
    z: onp.ArrayND[FloatT, ShapeT],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: None,
    axis: int = -1,
) -> onp.ArrayND[FloatT, ShapeT]: ...
@overload
def envelope[ShapeT: tuple[int, ...]](
    z: onp.ArrayND[npc.complexfloating128 | npc.integer | np.bool, ShapeT],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: None,
    axis: int = -1,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload
def envelope[ShapeT: tuple[int, ...]](
    z: onp.ArrayND[npc.complexfloating160, ShapeT],
    bp_in: tuple[int | None, int | None] = (1, None),
    *,
    n_out: int | None = None,
    squared: bool = False,
    residual: None,
    axis: int = -1,
) -> onp.ArrayND[np.longdouble, ShapeT]: ...
