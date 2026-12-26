from _typeshed import Unused
from collections.abc import Callable, Sequence
from typing import Any, Concatenate, Literal, Protocol, SupportsIndex, TypedDict, Unpack, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import numpy_typing_compat as nptc
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._lib._ccallback import LowLevelCallable
from scipy._typing import XPArray

__all__ = [
    "convolve",
    "convolve1d",
    "correlate",
    "correlate1d",
    "gaussian_filter",
    "gaussian_filter1d",
    "gaussian_gradient_magnitude",
    "gaussian_laplace",
    "generic_filter",
    "generic_filter1d",
    "generic_gradient_magnitude",
    "generic_laplace",
    "laplace",
    "maximum_filter",
    "maximum_filter1d",
    "median_filter",
    "minimum_filter",
    "minimum_filter1d",
    "percentile_filter",
    "prewitt",
    "rank_filter",
    "sobel",
    "uniform_filter",
    "uniform_filter1d",
    "vectorized_filter",
]

type _Mode = Literal["reflect", "constant", "nearest", "mirror", "wrap", "grid-constant", "grid-mirror", "grid-wrap"]
type _Modes = _Mode | Sequence[_Mode]
type _Ints = onp.ToInt | onp.ToInt1D
type _AnyOutput = onp.ArrayND[npc.number | np.bool] | onp.AnyDType
type _AnyDType = np.dtype[Any] | type[Any] | str  # no arrays

# workaround for https://github.com/python/mypy/issues/22723
type _FilterFunc1D = (
    Callable[Concatenate[onp.Array1D[np.float64], onp.Array1D[np.float64], ...], Unused]
    | Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], Unused]
)
# workaround for https://github.com/python/mypy/issues/22723
type _FilterFuncND = (
    Callable[Concatenate[onp.Array1D[np.float64], ...], onp.ToComplex | onp.ToComplexND]
    | Callable[[onp.Array1D[np.float64]], onp.ToComplex | onp.ToComplexND]
)
# workaround for https://github.com/python/mypy/issues/22723
type _Derivative[DTypeT: np.dtype[np.bool | npc.number], _ScalarT: np.bool | npc.number] = (
    Callable[
        # (input, axis, output, mode, cval, *extra_arguments, **extra_keywords)
        Concatenate[np.ndarray[Any, DTypeT], int, onp.Array[Any, _ScalarT] | np.dtype[_ScalarT], _Mode, Any, ...],
        onp.ArrayND[Any] | None,
    ]
    | Callable[[np.ndarray[Any, DTypeT], int, onp.Array[Any, _ScalarT] | np.dtype[_ScalarT], _Mode, Any], onp.ArrayND[Any] | None]
)

_ScalarT = TypeVar("_ScalarT", bound=np.bool | npc.number, default=Any)

@type_check_only
class _VectorizedFunc[InputT: np.bool | npc.signedinteger | npc.inexact, OutputT: np.bool | npc.number](Protocol):
    def __call__(self, input: onp.ArrayND[InputT], /, *, axis: tuple[int, ...]) -> onp.ArrayND[OutputT]: ...

@type_check_only
class _GaussianKwargs(TypedDict, total=False):
    truncate: onp.ToFloat
    radius: _Ints | None

###
# On numpy<2.1, pyright reports 40 false positive incompatible overload errors here.
# pyright: reportOverlappingOverload=false

@overload  # array API
def vectorized_filter[ArrayT: XPArray](
    input: ArrayT,
    function: Callable[..., XPArray],
    *,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode | Literal["valid"] = "reflect",
    cval: onp.ToComplex | None = None,
    origin: onp.ToInt | onp.ToInt1D | None = None,
    axes: SupportsIndex | Sequence[SupportsIndex] | None = None,
    batch_memory: onp.ToFloat = 1_073_741_824,
) -> ArrayT: ...
@overload
def vectorized_filter[InputT: np.bool | npc.signedinteger | npc.inexact, OutputT: np.bool | npc.number](
    input: onp.ArrayND[InputT],
    function: _VectorizedFunc[InputT, OutputT],
    *,
    size: _Ints | None = None,
    footprint: onp.ToComplexND | None = None,
    output: None = None,
    mode: _Mode | Literal["valid"] = "reflect",
    cval: onp.ToComplex | None = None,
    origin: onp.ToInt | onp.ToInt1D | None = None,
    axes: SupportsIndex | Sequence[SupportsIndex] | None = None,
    batch_memory: onp.ToFloat = 1_073_741_824,
) -> onp.ArrayND[OutputT]: ...
@overload
def vectorized_filter(
    input: onp.ToComplexND,
    function: Callable[..., onp.ToComplex | onp.ToComplexND],
    *,
    size: _Ints | None = None,
    footprint: onp.ToComplexND | None = None,
    output: onp.ArrayND[_ScalarT] | np.dtype[_ScalarT] | type[_ScalarT] | None = None,
    mode: _Mode | Literal["valid"] = "reflect",
    cval: onp.ToComplex | None = None,
    origin: onp.ToInt | onp.ToInt1D | None = None,
    axes: SupportsIndex | Sequence[SupportsIndex] | None = None,
    batch_memory: onp.ToFloat = 1_073_741_824,
) -> onp.ArrayND[_ScalarT]: ...

# keep roughly in sync with sobel
@overload  # array API
def correlate1d[ArrayT: XPArray](
    input: ArrayT,
    weights: XPArray,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> ArrayT: ...
@overload
def correlate1d[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def correlate1d(
    input: onp.ToArrayND[op.JustInt, np.intp],
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.intp]: ...
@overload
def correlate1d(
    input: onp.ToJustFloat64_ND,
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.float64]: ...
@overload
def correlate1d(
    input: onp.ToJustComplex128_ND,
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.AnyComplex128DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex128 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.complex128]: ...
@overload
def correlate1d(
    input: onp.ToComplexND,
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def correlate1d(
    input: onp.ToComplexND,
    weights: onp.ToComplex1D,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[Any]: ...

# keep in sync with correlate1d
@overload  # array API
def correlate[ArrayT: XPArray](
    input: ArrayT,
    weights: XPArray,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def correlate[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    weights: onp.ToFloatND,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def correlate(
    input: onp.ToArrayND[op.JustInt, np.intp],
    weights: onp.ToFloatND,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def correlate(
    input: onp.ToJustFloat64_ND,
    weights: onp.ToFloatND,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def correlate(
    input: onp.ToJustComplex128_ND,
    weights: onp.ToFloatND,
    output: onp.AnyComplex128DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex128 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def correlate(
    input: onp.ToComplexND,
    weights: onp.ToFloatND,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def correlate(
    input: onp.ToComplexND,
    weights: onp.ToComplexND,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with correlate1d
@overload  # array API
def convolve1d[ArrayT: XPArray](
    input: ArrayT,
    weights: XPArray,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> ArrayT: ...
@overload
def convolve1d[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def convolve1d(
    input: onp.ToArrayND[op.JustInt, np.intp],
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.intp]: ...
@overload
def convolve1d(
    input: onp.ToJustFloat64_ND,
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.float64]: ...
@overload
def convolve1d(
    input: onp.ToJustComplex128_ND,
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.AnyComplex128DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex128 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.complex128]: ...
@overload
def convolve1d(
    input: onp.ToComplexND,
    weights: onp.ToFloat1D,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def convolve1d(
    input: onp.ToComplexND,
    weights: onp.ToComplex1D,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[Any]: ...

# keep in sync with correlate
@overload  # array API
def convolve[ArrayT: XPArray](
    input: ArrayT,
    weights: XPArray,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def convolve[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    weights: onp.ToFloatND,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def convolve(
    input: onp.ToArrayND[op.JustInt, np.intp],
    weights: onp.ToFloatND,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def convolve(
    input: onp.ToJustFloat64_ND,
    weights: onp.ToFloatND,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def convolve(
    input: onp.ToJustComplex128_ND,
    weights: onp.ToFloatND,
    output: onp.AnyComplex128DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex128 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def convolve(
    input: onp.ToComplexND,
    weights: onp.ToFloatND,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def convolve(
    input: onp.ToComplexND,
    weights: onp.ToComplexND,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with sobel
@overload  # array API
def prewitt[ArrayT: XPArray](
    input: ArrayT,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> ArrayT: ...
@overload
def prewitt[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def prewitt(
    input: onp.ToArrayND[op.JustInt, np.intp],
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
) -> onp.ArrayND[np.intp]: ...
@overload
def prewitt(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
) -> onp.ArrayND[np.float64]: ...
@overload
def prewitt(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: SupportsIndex = -1,
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
) -> onp.ArrayND[np.complex128]: ...
@overload
def prewitt(
    input: onp.ToComplex | onp.ToComplexND,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def prewitt(
    input: onp.ToComplex | onp.ToComplexND,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> onp.ArrayND[Any]: ...

# keep in sync with prewitt
@overload  # array API
def sobel[ArrayT: XPArray](
    input: ArrayT,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> ArrayT: ...
@overload
def sobel[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def sobel(
    input: onp.ToArrayND[op.JustInt, np.intp],
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
) -> onp.ArrayND[np.intp]: ...
@overload
def sobel(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
) -> onp.ArrayND[np.float64]: ...
@overload
def sobel(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: SupportsIndex = -1,
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
) -> onp.ArrayND[np.complex128]: ...
@overload
def sobel(
    input: onp.ToComplex | onp.ToComplexND,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def sobel(
    input: onp.ToComplex | onp.ToComplexND,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def laplace[ArrayT: XPArray](
    input: ArrayT,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def laplace[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def laplace(
    input: onp.ToArrayND[op.JustInt, np.intp],
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def laplace(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def laplace(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def laplace(
    input: onp.ToComplex | onp.ToComplexND,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def laplace(
    input: onp.ToComplex | onp.ToComplexND,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with laplace
@overload  # array API
def gaussian_laplace[ArrayT: XPArray](
    input: ArrayT,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> ArrayT: ...
@overload
def gaussian_laplace[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    sigma: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def gaussian_laplace(
    input: onp.ToArrayND[op.JustInt, np.intp],
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[np.intp]: ...
@overload
def gaussian_laplace(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[np.float64]: ...
@overload
def gaussian_laplace(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[np.complex128]: ...
@overload
def gaussian_laplace(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[_ScalarT]: ...
@overload
def gaussian_laplace(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[Any]: ...

# keep in sync with laplace
@overload  # array API
def generic_laplace[ArrayT: XPArray](
    input: ArrayT,
    derivative2: _Derivative[Any, Any],
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def generic_laplace[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    derivative2: _Derivative[DTypeT, Any],
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def generic_laplace(
    input: onp.ToArrayND[op.JustInt, np.intp],
    derivative2: _Derivative[np.dtype[np.intp], np.intp],
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def generic_laplace(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    derivative2: _Derivative[np.dtype[np.float64], np.float64],
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def generic_laplace(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    derivative2: _Derivative[np.dtype[np.complex128], np.complex128],
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def generic_laplace(
    input: onp.ToComplex | onp.ToComplexND,
    derivative2: _Derivative[Any, _ScalarT],
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def generic_laplace(
    input: onp.ToComplex | onp.ToComplexND,
    derivative2: _Derivative[Any, Any],
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with gaussian_laplace
@overload  # array API
def gaussian_gradient_magnitude[ArrayT: XPArray](
    input: ArrayT,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> ArrayT: ...
@overload
def gaussian_gradient_magnitude[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    sigma: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def gaussian_gradient_magnitude(
    input: onp.ToArrayND[op.JustInt, np.intp],
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[np.intp]: ...
@overload
def gaussian_gradient_magnitude(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[np.float64]: ...
@overload
def gaussian_gradient_magnitude(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[np.complex128]: ...
@overload
def gaussian_gradient_magnitude(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[_ScalarT]: ...
@overload
def gaussian_gradient_magnitude(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat | onp.ToFloatND,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    *,
    axes: _Ints | None = None,
    **kwargs: Unpack[_GaussianKwargs],
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def generic_gradient_magnitude[ArrayT: XPArray](
    input: ArrayT,
    derivative: _Derivative[Any, Any],
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def generic_gradient_magnitude[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    derivative: _Derivative[DTypeT, Any],
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def generic_gradient_magnitude(
    input: onp.ToArrayND[op.JustInt, np.intp],
    derivative: _Derivative[np.dtype[np.intp], np.intp],
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def generic_gradient_magnitude(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    derivative: _Derivative[np.dtype[np.float64], np.float64],
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def generic_gradient_magnitude(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    derivative: _Derivative[np.dtype[np.complex128], np.complex128],
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def generic_gradient_magnitude(
    input: onp.ToComplex | onp.ToComplexND,
    derivative: _Derivative[Any, _ScalarT],
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def generic_gradient_magnitude(
    input: onp.ToComplex | onp.ToComplexND,
    derivative: _Derivative[Any, Any],
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    extra_arguments: Sequence[object] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def gaussian_filter1d[ArrayT: XPArray](
    input: ArrayT,
    sigma: onp.ToFloat,
    axis: SupportsIndex = -1,
    order: onp.ToInt = 0,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: onp.ToInt | None = None,
) -> ArrayT: ...
@overload
def gaussian_filter1d[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    sigma: onp.ToFloat,
    axis: SupportsIndex = -1,
    order: onp.ToInt = 0,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: onp.ToInt | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def gaussian_filter1d(
    input: onp.ToArrayND[op.JustInt, np.intp],
    sigma: onp.ToFloat,
    axis: SupportsIndex = -1,
    order: onp.ToInt = 0,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: onp.ToInt | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def gaussian_filter1d(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    sigma: onp.ToFloat,
    axis: SupportsIndex = -1,
    order: onp.ToInt = 0,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: onp.ToInt | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def gaussian_filter1d(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    sigma: onp.ToFloat,
    axis: SupportsIndex = -1,
    order: onp.ToInt = 0,
    output: onp.AnyComplex128DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex128 = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: onp.ToInt | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def gaussian_filter1d(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat,
    axis: SupportsIndex = -1,
    order: onp.ToInt = 0,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: onp.ToInt | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def gaussian_filter1d(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat,
    axis: SupportsIndex = -1,
    order: onp.ToInt = 0,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: onp.ToInt | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with generic_laplace
@overload  # array API
def gaussian_filter[ArrayT: XPArray](
    input: ArrayT,
    sigma: onp.ToFloat | onp.ToFloatND,
    order: _Ints = 0,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: _Ints | None = None,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def gaussian_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    sigma: onp.ToFloat | onp.ToFloatND,
    order: _Ints = 0,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: _Ints | None = None,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def gaussian_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    sigma: onp.ToFloat | onp.ToFloatND,
    order: _Ints = 0,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: _Ints | None = None,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def gaussian_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    sigma: onp.ToFloat | onp.ToFloatND,
    order: _Ints = 0,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: _Ints | None = None,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def gaussian_filter(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    sigma: onp.ToFloat | onp.ToFloatND,
    order: _Ints = 0,
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: _Ints | None = None,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def gaussian_filter(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat | onp.ToFloatND,
    order: _Ints = 0,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: _Ints | None = None,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def gaussian_filter(
    input: onp.ToComplex | onp.ToComplexND,
    sigma: onp.ToFloat | onp.ToFloatND,
    order: _Ints = 0,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    truncate: onp.ToFloat = 4.0,
    *,
    radius: _Ints | None = None,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def generic_filter1d[ArrayT: XPArray](
    input: ArrayT,
    function: _FilterFunc1D | LowLevelCallable[Any, Any],
    filter_size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> ArrayT: ...
@overload
def generic_filter1d[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    function: _FilterFunc1D | LowLevelCallable[Any, Any],
    filter_size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def generic_filter1d(
    input: onp.ToArrayND[op.JustInt, np.intp],
    function: _FilterFunc1D | LowLevelCallable[Any, Any],
    filter_size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: onp.ToInt = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def generic_filter1d(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    function: _FilterFunc1D | LowLevelCallable[Any, Any],
    filter_size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: onp.ToInt = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def generic_filter1d(
    input: onp.ToFloat | onp.ToFloatND,
    function: _FilterFunc1D | LowLevelCallable[Any, Any],
    filter_size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def generic_filter1d(
    input: onp.ToFloat | onp.ToFloatND,
    function: _FilterFunc1D | LowLevelCallable[Any, Any],
    filter_size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with generic_filter1d
@overload  # array API
def generic_filter[ArrayT: XPArray](
    input: ArrayT,
    function: _FilterFuncND | LowLevelCallable[Any, Any],
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def generic_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    function: _FilterFuncND | LowLevelCallable[Any, Any],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def generic_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    function: _FilterFuncND | LowLevelCallable[Any, Any],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def generic_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    function: _FilterFuncND | LowLevelCallable[Any, Any],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def generic_filter(
    input: onp.ToFloat | onp.ToFloatND,
    function: _FilterFuncND | LowLevelCallable[Any, Any],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def generic_filter(
    input: onp.ToFloat | onp.ToFloatND,
    function: _FilterFuncND | LowLevelCallable[Any, Any],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def uniform_filter1d[ArrayT: XPArray](
    input: ArrayT,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> ArrayT: ...
@overload
def uniform_filter1d[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def uniform_filter1d(
    input: onp.ToArrayND[op.JustInt, np.intp],
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.intp]: ...
@overload
def uniform_filter1d(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.float64]: ...
@overload
def uniform_filter1d(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyComplex128DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex128 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.complex128]: ...
@overload
def uniform_filter1d(
    input: onp.ToComplex | onp.ToComplexND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def uniform_filter1d(
    input: onp.ToComplex | onp.ToComplexND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[Any]: ...

# keep roughly in sync with uniform_filter1d
@overload  # array API
def uniform_filter[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints = 3,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def uniform_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.number]](
    input: nptc.CanArray[ShapeT, DTypeT],
    size: _Ints = 3,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def uniform_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    size: _Ints = 3,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def uniform_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    size: _Ints = 3,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def uniform_filter(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    size: _Ints = 3,
    output: onp.AnyComplex128DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex128 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def uniform_filter(
    input: onp.ToComplex | onp.ToComplexND,
    size: _Ints = 3,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def uniform_filter(
    input: onp.ToComplex | onp.ToComplexND,
    size: _Ints = 3,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToComplex = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with uniform_filter1d (minus complex)
@overload  # array API
def minimum_filter1d[ArrayT: XPArray](
    input: ArrayT,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> ArrayT: ...
@overload
def minimum_filter1d[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def minimum_filter1d(
    input: onp.ToArrayND[op.JustInt, np.intp],
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.intp]: ...
@overload
def minimum_filter1d(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.float64]: ...
@overload
def minimum_filter1d(
    input: onp.ToFloat | onp.ToFloatND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def minimum_filter1d(
    input: onp.ToFloat | onp.ToFloatND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[Any]: ...

# keep in sync with uniform_filter (plus `footprint` and minus complex)
@overload  # array API
def minimum_filter[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def minimum_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def minimum_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def minimum_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def minimum_filter(
    input: onp.ToFloat | onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def minimum_filter(
    input: onp.ToFloat | onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with uniform_filter1d (minus complex)
@overload  # array API
def maximum_filter1d[ArrayT: XPArray](
    input: ArrayT,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: XPArray | _AnyDType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> ArrayT: ...
@overload
def maximum_filter1d[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def maximum_filter1d(
    input: onp.ToArrayND[op.JustInt, np.intp],
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyIntPDType | None = None,
    mode: _Mode = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.intp]: ...
@overload
def maximum_filter1d(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.AnyFloat64DType | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[np.float64]: ...
@overload
def maximum_filter1d(
    input: onp.ToFloat | onp.ToFloatND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def maximum_filter1d(
    input: onp.ToFloat | onp.ToFloatND,
    size: SupportsIndex,
    axis: SupportsIndex = -1,
    output: _AnyOutput | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: onp.ToInt = 0,
) -> onp.ArrayND[Any]: ...

# keep in sync with minimum_filter
@overload  # array API
def maximum_filter[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def maximum_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def maximum_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def maximum_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def maximum_filter(
    input: onp.ToFloat | onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def maximum_filter(
    input: onp.ToFloat | onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with maximum_filter
@overload  # array API
def median_filter[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def median_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def median_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def median_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def median_filter(
    input: onp.ToFloat | onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def median_filter(
    input: onp.ToFloat | onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with median_filter (plus `rank`)
@overload  # array API
def rank_filter[ArrayT: XPArray](
    input: ArrayT,
    rank: SupportsIndex,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def rank_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    rank: SupportsIndex,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def rank_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    rank: SupportsIndex,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def rank_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    rank: SupportsIndex,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def rank_filter(
    input: onp.ToFloat | onp.ToFloatND,
    rank: SupportsIndex,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def rank_filter(
    input: onp.ToFloat | onp.ToFloatND,
    rank: SupportsIndex,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with median_filter (plus `percentile` and minus `rank`)
@overload  # array API
def percentile_filter[ArrayT: XPArray](
    input: ArrayT,
    percentile: onp.ToFloat,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    output: XPArray | _AnyDType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def percentile_filter[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.bool | npc.integer | npc.floating]](
    input: nptc.CanArray[ShapeT, DTypeT],
    percentile: onp.ToFloat,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def percentile_filter(
    input: onp.ToArrayND[op.JustInt, np.intp],
    percentile: onp.ToFloat,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyIntPDType | None = None,
    mode: _Modes = "reflect",
    cval: float | onp.ToInt = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.intp]: ...
@overload
def percentile_filter(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    percentile: onp.ToFloat,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.AnyFloat64DType | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat64 = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def percentile_filter(
    input: onp.ToFloat | onp.ToFloatND,
    percentile: onp.ToFloat,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: onp.ArrayND[_ScalarT] | onp.ToDType[_ScalarT] | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[_ScalarT]: ...
@overload
def percentile_filter(
    input: onp.ToFloat | onp.ToFloatND,
    percentile: onp.ToFloat,
    size: _Ints | None = None,
    footprint: onp.ToFloat | onp.ToFloatND | None = None,
    output: _AnyOutput | None = None,
    mode: _Modes = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Ints = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...
