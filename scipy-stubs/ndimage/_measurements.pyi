from collections.abc import Callable, Sequence
from typing import Any, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from numpy._typing import _ArrayLike, _DTypeLike

from scipy._typing import XPArray

__all__ = [
    "center_of_mass",
    "extrema",
    "find_objects",
    "histogram",
    "label",
    "labeled_comprehension",
    "maximum",
    "maximum_position",
    "mean",
    "median",
    "minimum",
    "minimum_position",
    "standard_deviation",
    "sum",
    "sum_labels",
    "value_indices",
    "variance",
    "watershed_ift",
]

###

type __Func1[T] = Callable[[onp.Array1D[Any]], T]
type __Func2[T] = Callable[[onp.Array1D[Any], onp.Array1D[np.intp]], T]
type _ComprehensionFunc[T] = __Func1[T] | __Func2[T]

type _Idx0D = tuple[np.intp, ...]
type _IdxND = list[_Idx0D]

type _Extrema0D[ScalarT: npc.number | np.bool] = tuple[ScalarT, ScalarT, _Idx0D, _Idx0D]
type _ExtremaND[ScalarT: npc.number | np.bool] = tuple[onp.ArrayND[ScalarT], onp.ArrayND[ScalarT], _IdxND, _IdxND]

type _Coord0D = tuple[np.float64, ...]
type _Coord1D = list[_Coord0D]
type _CoordND = list[tuple[onp.ArrayND[np.float64], ...]]

type _AsComplex128OrND = onp.ToJustComplex128 | onp.ToJustComplex128_ND | onp.ToJustComplex64 | onp.ToJustComplex64_ND
type _AsUInt64OrND = npc.unsignedinteger | onp.ToArrayND[npc.unsignedinteger, npc.unsignedinteger]
type _AsInt64OrND = int | npc.signedinteger | np.bool | onp.ToArrayND[int, npc.signedinteger | np.bool]

###

# Mypy reports false positive `overload-overlap` errors on `numpy<2.5`, so we're forced to disable the error module-wide.
# mypy: disable-error-code="overload-overlap"

# NOTE: On numpy<2.1, pyright reports a false positive incompatible overload error for `label`.
# pyright: reportOverlappingOverload=false

#
@overload  # array API
def label[ArrayT: XPArray](
    input: ArrayT, structure: XPArray | None = None, output: np.dtype[Any] | type[Any] | str | None = None
) -> tuple[ArrayT, int]: ...
@overload  # output=<array>
def label(
    input: onp.ToFloat | onp.ToFloatND,
    structure: onp.ToComplex | onp.ToComplexND | None = None,
    *,
    output: onp.ArrayND[npc.floating64 | npc.floating32 | npc.integer],
) -> int: ...
@overload  # output=<known dtype>
def label[ScalarT: npc.number | np.bool](
    input: onp.ToFloat | onp.ToFloatND,
    structure: onp.ToComplex | onp.ToComplexND | None = None,
    *,
    output: type[ScalarT] | np.dtype[ScalarT],
) -> tuple[onp.ArrayND[ScalarT], int]: ...
@overload  # output: None  (default), known shape
def label[ShapeT: tuple[int, ...]](
    input: onp.ArrayND[npc.floating | npc.integer | np.bool, ShapeT],
    structure: onp.ToComplex | onp.ToComplexND | None = None,
    output: None = None,
) -> tuple[onp.ArrayND[np.int32, ShapeT], int]: ...
@overload  # output: None  (default)
def label(
    input: onp.ToFloat | onp.ToFloatND, structure: onp.ToComplex | onp.ToComplexND | None = None, output: None = None
) -> tuple[onp.ArrayND[np.int32], int]: ...
@overload  # output=<unknown dtype>
def label(
    input: onp.ToFloat | onp.ToFloatND, structure: onp.ToComplex | onp.ToComplexND | None = None, *, output: type[complex] | str
) -> tuple[onp.ArrayND[Any], int]: ...

#
@overload
def find_objects(input: onp.ToInt, max_label: onp.ToInt = 0) -> list[tuple[()] | None]: ...
@overload
def find_objects(input: onp.ToIntND | XPArray, max_label: onp.ToInt = 0) -> list[tuple[slice[int, int, None], ...] | None]: ...

#
@overload  # array API
def value_indices[ArrayT: XPArray](arr: ArrayT, *, ignore_value: onp.ToInt | None = None) -> dict[int, tuple[ArrayT, ...]]: ...
@overload
def value_indices(
    arr: onp.ToInt | onp.ToIntND, *, ignore_value: onp.ToInt | None = None
) -> dict[int | Any, tuple[onp.ArrayND[np.intp], ...]]: ...

#
@overload
def labeled_comprehension[T](
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND | None,
    index: None,
    func: _ComprehensionFunc[T],
    out_dtype: object,
    default: object,
    pass_positions: bool = False,
) -> T: ...
@overload
def labeled_comprehension[ScalarT: npc.number | np.bool](
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToInt,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: _DTypeLike[ScalarT],
    default: onp.ToFloat | None,
    pass_positions: bool = False,
) -> ScalarT: ...
@overload
def labeled_comprehension[ScalarT: npc.number | np.bool](
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToIntND,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: _DTypeLike[ScalarT],
    default: onp.ToFloat | None,
    pass_positions: bool = False,
) -> onp.ArrayND[ScalarT]: ...
@overload
def labeled_comprehension(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToInt,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: onp.AnyIntPDType,
    default: onp.ToInt,
    pass_positions: bool = False,
) -> np.intp: ...
@overload
def labeled_comprehension(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToIntND,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: onp.AnyIntPDType,
    default: onp.ToInt,
    pass_positions: bool = False,
) -> onp.ArrayND[np.intp]: ...
@overload
def labeled_comprehension(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToInt,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: onp.AnyFloat64DType | None,
    default: onp.ToFloat | None,
    pass_positions: bool = False,
) -> np.float64: ...
@overload
def labeled_comprehension(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToIntND,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: onp.AnyFloat64DType | None,
    default: onp.ToFloat | None,
    pass_positions: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload
def labeled_comprehension(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToInt,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: onp.AnyComplex128DType,
    default: onp.ToComplex | None,
    pass_positions: bool = False,
) -> np.complex128: ...
@overload
def labeled_comprehension(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToIntND,
    func: _ComprehensionFunc[onp.ToComplex | onp.ToComplexND],
    out_dtype: onp.AnyComplex128DType,
    default: onp.ToComplex | None,
    pass_positions: bool = False,
) -> onp.ArrayND[np.complex128]: ...
@overload
def labeled_comprehension(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToComplex | onp.ToComplexND,
    index: onp.ToInt | onp.ToIntND,
    func: _ComprehensionFunc[object],
    out_dtype: onp.AnyObjectDType | type[bool] | str,
    default: object,
    pass_positions: bool = False,
) -> onp.ArrayND[Any] | Any: ...

#
@overload  # array API
def sum_labels[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | XPArray | None = None
) -> ArrayT: ...
@overload
def sum_labels[ScalarT: npc.inexact](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> ScalarT: ...
@overload
def sum_labels[ScalarT: npc.inexact](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> ScalarT: ...
@overload
def sum_labels(input: _AsUInt64OrND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None) -> np.uint64: ...
@overload
def sum_labels(input: _AsUInt64OrND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None) -> np.uint64: ...
@overload
def sum_labels(input: _AsInt64OrND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None) -> np.int64: ...
@overload
def sum_labels(input: _AsInt64OrND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None) -> np.int64: ...
@overload
def sum_labels(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def sum_labels(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.float64: ...
@overload
def sum_labels(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.float64: ...
@overload
def sum_labels(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.complex128: ...
@overload
def sum_labels(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.complex128: ...
@overload
def sum_labels(
    input: onp.ToComplex | onp.ToComplexND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> Any: ...
@overload
def sum_labels(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> Any: ...

sum = sum_labels

#
@overload  # array API
def median[ArrayT: XPArray](input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | XPArray | None = None) -> ArrayT: ...
@overload
def median[ScalarT: npc.inexact](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> ScalarT: ...
@overload
def median[ScalarT: npc.inexact](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> ScalarT: ...
@overload
def median[ScalarT: npc.inexact](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[ScalarT]: ...
@overload
def median(input: onp.ToInt | onp.ToIntND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None) -> np.float64: ...
@overload
def median(input: onp.ToInt | onp.ToIntND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None) -> np.float64: ...
@overload
def median(
    input: onp.ToInt | onp.ToIntND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def median(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.float64: ...
@overload
def median(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.float64: ...
@overload
def median(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def median(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.complex128: ...
@overload
def median(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.complex128: ...
@overload
def median(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.complex128]: ...
@overload
def median(input: onp.ToComplex | onp.ToComplexND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None) -> Any: ...
@overload
def median(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> Any: ...
@overload
def median(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[Any]: ...

# keep in sync with `variance` and `standard_deviation`
@overload  # array API
def mean[ArrayT: XPArray](input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | XPArray | None = None) -> ArrayT: ...
@overload
def mean[ScalarT: npc.inexact80](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> ScalarT: ...
@overload
def mean[ScalarT: npc.inexact80](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> ScalarT: ...
@overload
def mean(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.float64: ...
@overload
def mean(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.float64: ...
@overload
def mean(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def mean(input: _AsComplex128OrND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None) -> np.complex128: ...
@overload
def mean(input: _AsComplex128OrND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None) -> np.complex128: ...
@overload
def mean(input: onp.ToComplex | onp.ToComplexND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None) -> Any: ...
@overload
def mean(input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None) -> Any: ...

# keep in sync with `mean` and `standard_deviation`
@overload  # array API
def variance[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | XPArray | None = None
) -> ArrayT: ...
@overload
def variance[ScalarT: npc.inexact80](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> ScalarT: ...
@overload
def variance[ScalarT: npc.inexact80](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> ScalarT: ...
@overload
def variance(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.float64: ...
@overload
def variance(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.float64: ...
@overload
def variance(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def variance(input: _AsComplex128OrND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None) -> np.complex128: ...
@overload
def variance(input: _AsComplex128OrND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None) -> np.complex128: ...
@overload
def variance(
    input: onp.ToComplex | onp.ToComplexND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> Any: ...
@overload
def variance(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> Any: ...

# keep in sync with `mean` and `variance`
@overload  # array API
def standard_deviation[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | XPArray | None = None
) -> ArrayT: ...
@overload
def standard_deviation[ScalarT: npc.inexact80](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> ScalarT: ...
@overload
def standard_deviation[ScalarT: npc.inexact80](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> ScalarT: ...
@overload
def standard_deviation(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.float64: ...
@overload
def standard_deviation(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.float64: ...
@overload
def standard_deviation(
    input: onp.ToFloat64 | onp.ToFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def standard_deviation(
    input: _AsComplex128OrND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> np.complex128: ...
@overload
def standard_deviation(
    input: _AsComplex128OrND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> np.complex128: ...
@overload
def standard_deviation(
    input: onp.ToComplex | onp.ToComplexND, labels: None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> Any: ...
@overload
def standard_deviation(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToInt | None = None
) -> Any: ...

# keep in sync with `maximum`
@overload  # array API
def minimum[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | XPArray | None = None
) -> ArrayT: ...
@overload
def minimum[ScalarT: npc.number | np.bool](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> ScalarT: ...
@overload
def minimum[ScalarT: npc.number | np.bool](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[ScalarT]: ...
@overload
def minimum(
    input: onp.ToJustInt64 | onp.ToJustInt64_ND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> np.int64: ...
@overload
def minimum(
    input: onp.ToJustInt64 | onp.ToJustInt64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.int64]: ...
@overload
def minimum(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | None = None,
) -> np.float64: ...
@overload
def minimum(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def minimum(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | None = None,
) -> np.complex128: ...
@overload
def minimum(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.complex128]: ...
@overload
def minimum(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> Any: ...
@overload
def minimum(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[Any]: ...
@overload
def minimum(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | onp.ToIntND | None = None,
) -> Any: ...

# keep in sync with `minimum`
@overload  # array API
def maximum[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | XPArray | None = None
) -> ArrayT: ...
@overload
def maximum[ScalarT: npc.number | np.bool](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> ScalarT: ...
@overload
def maximum[ScalarT: npc.number | np.bool](
    input: onp.ToArrayND[ScalarT, ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[ScalarT]: ...
@overload
def maximum(
    input: onp.ToJustInt64 | onp.ToJustInt64_ND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> np.int64: ...
@overload
def maximum(
    input: onp.ToJustInt64 | onp.ToJustInt64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.int64]: ...
@overload
def maximum(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | None = None,
) -> np.float64: ...
@overload
def maximum(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.float64]: ...
@overload
def maximum(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | None = None,
) -> np.complex128: ...
@overload
def maximum(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[np.complex128]: ...
@overload
def maximum(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> Any: ...
@overload
def maximum(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> onp.ArrayND[Any]: ...
@overload
def maximum(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | onp.ToIntND | None = None,
) -> Any: ...

#
@overload  # array API
def extrema[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | None = None
) -> tuple[ArrayT, ArrayT, tuple[ArrayT, ...], tuple[ArrayT, ...]]: ...
@overload  # array API
def extrema[ArrayT: XPArray](
    input: ArrayT, labels: XPArray, index: XPArray
) -> tuple[ArrayT, ArrayT, list[tuple[ArrayT, ...]], list[tuple[ArrayT, ...]]]: ...
@overload
def extrema(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | None = None,
) -> _Extrema0D[np.float64]: ...
@overload
def extrema(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | None = None,
) -> _Extrema0D[np.complex128]: ...
@overload
def extrema[ScalarT: npc.number | np.bool](
    input: _ArrayLike[ScalarT], labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> _Extrema0D[ScalarT]: ...
@overload
def extrema(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> _Extrema0D[Any]: ...
@overload
def extrema(
    input: onp.ToJustFloat64 | onp.ToJustFloat64_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> _ExtremaND[np.float64]: ...
@overload
def extrema(
    input: onp.ToJustComplex128 | onp.ToJustComplex128_ND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> _ExtremaND[np.complex128]: ...
@overload
def extrema[ScalarT: npc.number | np.bool](
    input: _ArrayLike[ScalarT], labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> _ExtremaND[ScalarT]: ...
@overload
def extrema(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> _ExtremaND[Any]: ...
@overload
def extrema[ScalarT: npc.number | np.bool](
    input: _ArrayLike[ScalarT], labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | onp.ToIntND | None = None
) -> _Extrema0D[ScalarT] | _ExtremaND[ScalarT]: ...
@overload
def extrema(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | onp.ToIntND | None = None,
) -> _Extrema0D[Any] | _ExtremaND[Any]: ...

# keep in sync with `maximum_position`
@overload  # array API
def minimum_position[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | None = None
) -> tuple[ArrayT, ...]: ...
@overload  # array API
def minimum_position[ArrayT: XPArray](input: ArrayT, labels: XPArray, index: XPArray) -> list[tuple[ArrayT, ...]]: ...
@overload
def minimum_position(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> _Idx0D: ...
@overload
def minimum_position(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> _IdxND: ...
@overload
def minimum_position(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | onp.ToIntND | None = None,
) -> _Idx0D | _IdxND: ...

# keep in sync with `minimum_position`
@overload  # array API
def maximum_position[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | None = None
) -> tuple[ArrayT, ...]: ...
@overload  # array API
def maximum_position[ArrayT: XPArray](input: ArrayT, labels: XPArray, index: XPArray) -> list[tuple[ArrayT, ...]]: ...
@overload
def maximum_position(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> _Idx0D: ...
@overload
def maximum_position(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND, index: onp.ToIntND
) -> _IdxND: ...
@overload
def maximum_position(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | onp.ToIntND | None = None,
) -> _Idx0D | _IdxND: ...

#
@overload  # array API
def center_of_mass[ArrayT: XPArray](
    input: ArrayT, labels: XPArray | None = None, index: onp.ToInt | None = None
) -> tuple[ArrayT, ...]: ...
@overload  # array API
def center_of_mass[ArrayT: XPArray](input: ArrayT, labels: XPArray, index: XPArray) -> list[tuple[ArrayT, ...]]: ...
@overload
def center_of_mass(
    input: onp.ToComplex | onp.ToComplexND, labels: onp.ToFloat | onp.ToFloatND | None = None, index: onp.ToInt | None = None
) -> _Coord0D: ...
@overload
def center_of_mass(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND,
    index: Sequence[onp.ToInt] | onp.CanArray1D[npc.integer],
) -> _Coord1D: ...
@overload
def center_of_mass(input: onp.ToComplex | onp.ToComplexND, labels: None = None, *, index: onp.ToIntND) -> _Coord0D: ...
@overload
def center_of_mass(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND,
    index: Sequence[Sequence[onp.ToInt | onp.ToIntND]],
) -> _CoordND: ...
@overload
def center_of_mass(
    input: onp.ToComplex | onp.ToComplexND,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | onp.ToIntND | None = None,
) -> _Coord0D | _Coord1D | _CoordND: ...

#
@overload  # array API
def histogram[ArrayT: XPArray](
    input: ArrayT,
    min: onp.ToFloat,
    max: onp.ToFloat,
    bins: onp.ToInt,
    labels: XPArray | None = None,
    index: onp.ToInt | None = None,
) -> ArrayT: ...
@overload
def histogram(
    input: onp.ToComplex | onp.ToComplexND,
    min: onp.ToFloat,
    max: onp.ToFloat,
    bins: onp.ToInt,
    labels: onp.ToFloat | onp.ToFloatND | None = None,
    index: onp.ToInt | None = None,
) -> onp.Array1D[np.intp]: ...
@overload
def histogram(
    input: onp.ToComplex | onp.ToComplexND,
    min: onp.ToFloat,
    max: onp.ToFloat,
    bins: onp.ToInt,
    labels: onp.ToFloat | onp.ToFloatND,
    index: onp.ToIntND,
) -> onp.ArrayND[np.object_]: ...
@overload
def histogram(
    input: onp.ToComplex | onp.ToComplexND,
    min: onp.ToFloat,
    max: onp.ToFloat,
    bins: onp.ToInt,
    labels: onp.ToFloat | onp.ToFloatND | None,
    index: onp.ToInt | onp.ToIntND | None,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def watershed_ift[ArrayT: XPArray](
    input: ArrayT, markers: XPArray, structure: XPArray | None = None, output: XPArray | None = None
) -> ArrayT: ...
@overload  # T
def watershed_ift[IntT: npc.signedinteger](
    input: _ArrayLike[np.uint8 | np.uint16],
    markers: _ArrayLike[IntT],
    structure: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
) -> onp.ArrayND[IntT]: ...
@overload  # ~int
def watershed_ift(
    input: _ArrayLike[np.uint8 | np.uint16],
    markers: onp.SequenceND[int],
    structure: onp.ToFloat | onp.ToFloatND | None = None,
    output: None = None,
) -> onp.ArrayND[np.int_]: ...
@overload  # output: <given>
def watershed_ift[ArrayT: onp.ArrayND[npc.signedinteger]](
    input: _ArrayLike[np.uint8 | np.uint16],
    markers: _ArrayLike[npc.signedinteger] | onp.SequenceND[int],
    structure: onp.ToFloat | onp.ToFloatND | None = None,
    *,
    output: ArrayT,
) -> ArrayT: ...
