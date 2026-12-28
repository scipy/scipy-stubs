from collections.abc import Callable
from typing import Any, Concatenate, Literal, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._lib._ccallback import LowLevelCallable
from scipy._typing import XPArray

__all__ = [
    "affine_transform",
    "geometric_transform",
    "map_coordinates",
    "rotate",
    "shift",
    "spline_filter",
    "spline_filter1d",
    "zoom",
]

###

type _Mode = Literal["reflect", "grid-mirror", "constant", "grid-constant", "nearest", "mirror", "wrap", "grid-wrap"]
type _MappingFunc = (
    Callable[Concatenate[tuple[Any, ...], ...], tuple[onp.ToFloat, ...]]
    | Callable[[tuple[Any, ...]], tuple[onp.ToFloat, ...]]  # workaround for https://github.com/python/mypy/issues/22723
    | LowLevelCallable[Any, Any]
)
type _ArrayOrDType[ScalarT: np.generic] = onp.ArrayND[ScalarT] | type[ScalarT] | np.dtype[ScalarT]
type _AnyDType = np.dtype[Any] | type[Any] | str  # no arrays

# NOTE: On numpy<2.1, pyright reports a false positive incompatible overload error for `affine_transform`.
# pyright: reportOverlappingOverload=false

#
@overload  # array API
def spline_filter1d[ArrayT: XPArray](
    input: ArrayT,
    order: onp.ToInt = 3,
    axis: onp.ToInt = -1,
    output: XPArray | _AnyDType = np.float64,  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
    mode: _Mode = "mirror",
) -> ArrayT: ...
@overload
def spline_filter1d(
    input: onp.ToComplexND, order: onp.ToInt = 3, axis: onp.ToInt = -1, *, output: type[int] | str, mode: _Mode = "mirror"
) -> onp.ArrayND[Any]: ...
@overload
def spline_filter1d(
    input: onp.ToFloatND,
    order: onp.ToInt = 3,
    axis: onp.ToInt = -1,
    output: type[float | np.float64] = np.float64,  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
    mode: _Mode = "mirror",
) -> onp.ArrayND[np.float64]: ...
@overload
def spline_filter1d(
    input: onp.ToComplexND, order: onp.ToInt = 3, axis: onp.ToInt = -1, *, output: type[op.JustComplex], mode: _Mode = "mirror"
) -> onp.ArrayND[np.complex128]: ...
@overload
def spline_filter1d[ScalarT: np.generic](
    input: onp.ToComplexND, order: onp.ToInt, axis: onp.ToInt, output: _ArrayOrDType[ScalarT], mode: _Mode = "mirror"
) -> onp.ArrayND[ScalarT]: ...
@overload
def spline_filter1d[ScalarT: np.generic](
    input: onp.ToComplexND, order: onp.ToInt = 3, axis: onp.ToInt = -1, *, output: _ArrayOrDType[ScalarT], mode: _Mode = "mirror"
) -> onp.ArrayND[ScalarT]: ...

#
@overload  # array API
def spline_filter[ArrayT: XPArray](
    input: ArrayT,
    order: onp.ToInt = 3,
    output: XPArray | _AnyDType = np.float64,  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
    mode: _Mode = "mirror",
) -> ArrayT: ...
@overload
def spline_filter(
    input: onp.ToComplexND, order: onp.ToInt = 3, *, output: type[int] | str, mode: _Mode = "mirror"
) -> onp.ArrayND[Any]: ...
@overload
def spline_filter(
    input: onp.ToFloatND,
    order: onp.ToInt = 3,
    output: type[float | np.float64] = np.float64,  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
    mode: _Mode = "mirror",
) -> onp.ArrayND[np.float64]: ...
@overload
def spline_filter(
    input: onp.ToComplexND, order: onp.ToInt = 3, *, output: type[op.JustComplex], mode: _Mode = "mirror"
) -> onp.ArrayND[np.complex128]: ...
@overload
def spline_filter[ScalarT: np.generic](
    input: onp.ToComplexND, order: onp.ToInt, output: _ArrayOrDType[ScalarT], mode: _Mode = "mirror"
) -> onp.ArrayND[ScalarT]: ...
@overload
def spline_filter[ScalarT: np.generic](
    input: onp.ToComplexND, order: onp.ToInt = 3, *, output: _ArrayOrDType[ScalarT], mode: _Mode = "mirror"
) -> onp.ArrayND[ScalarT]: ...

#
@overload  # array API
def geometric_transform[ArrayT: XPArray](
    input: ArrayT,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    output: XPArray | _AnyDType | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> ArrayT: ...
@overload
def geometric_transform[ArrayT: onp.ArrayND[np.bool | npc.integer | npc.inexact32 | npc.inexact64]](
    input: ArrayT,
    mapping: _MappingFunc,
    output_shape: None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> ArrayT: ...
@overload
def geometric_transform[ScalarT: np.bool | npc.integer | npc.inexact32 | npc.inexact64](
    input: onp.ArrayND[ScalarT],
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[ScalarT]: ...
@overload
def geometric_transform(
    input: onp.SequenceND[int],
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def geometric_transform(
    input: onp.SequenceND[list[float]] | list[float],
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def geometric_transform(
    input: onp.SequenceND[list[complex]] | list[complex],
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def geometric_transform(
    input: onp.ToComplexND,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    output: str | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[Any]: ...
@overload
def geometric_transform[ScalarT: np.generic](
    input: onp.ToComplexND,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None,
    output: _ArrayOrDType[ScalarT],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[ScalarT]: ...
@overload
def geometric_transform[ScalarT: np.generic](
    input: onp.ToComplexND,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: _ArrayOrDType[ScalarT],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[ScalarT]: ...
@overload
def geometric_transform(
    input: onp.ToComplexND,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[bool],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def geometric_transform(
    input: onp.ToComplexND,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[op.JustInt],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def geometric_transform(
    input: onp.ToComplexND,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[op.Just[float]],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def geometric_transform(
    input: onp.ToComplexND,
    mapping: _MappingFunc,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[op.JustComplex],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    extra_arguments: tuple[object, ...] = (),
    extra_keywords: dict[str, Any] | None = None,
) -> onp.ArrayND[np.complex128]: ...

#
@overload  # array API
def map_coordinates[ArrayT: XPArray](
    input: ArrayT,
    coordinates: XPArray,
    output: XPArray | _AnyDType | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> ArrayT: ...
@overload
def map_coordinates[ScalarT: npc.number | np.bool](
    input: onp.ArrayND[ScalarT],
    coordinates: onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload
def map_coordinates(
    input: onp.SequenceND[int],
    coordinates: onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def map_coordinates(
    input: onp.SequenceND[list[float]] | list[float],
    coordinates: onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def map_coordinates(
    input: onp.SequenceND[list[complex]] | list[complex],
    coordinates: onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload
def map_coordinates(
    input: onp.ToComplexND,
    coordinates: onp.ToFloatND,
    output: str | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[Any]: ...
@overload
def map_coordinates[ScalarT: np.generic](
    input: onp.ToComplexND,
    coordinates: onp.ToFloatND,
    output: _ArrayOrDType[ScalarT],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload
def map_coordinates(
    input: onp.ToComplexND,
    coordinates: onp.ToFloatND,
    output: type[bool],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.bool]: ...
@overload
def map_coordinates(
    input: onp.ToComplexND,
    coordinates: onp.ToFloatND,
    output: type[op.JustInt],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def map_coordinates(
    input: onp.ToComplexND,
    coordinates: onp.ToFloatND,
    output: type[op.Just[float]],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def map_coordinates(
    input: onp.ToComplexND,
    coordinates: onp.ToFloatND,
    output: type[op.JustComplex],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...

#
@overload  # array API
def affine_transform[ArrayT: XPArray](
    input: ArrayT,
    matrix: XPArray,
    offset: onp.ToFloat | onp.ToFloat1D | XPArray = 0.0,
    output_shape: onp.ToInt1D | None = None,
    output: XPArray | _AnyDType | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> ArrayT: ...
@overload
def affine_transform[ScalarT: npc.number | np.bool, ShapeT: tuple[int, ...]](
    input: onp.ArrayND[ScalarT, ShapeT],
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload
def affine_transform[ScalarT: npc.number | np.bool](
    input: onp.ArrayND[ScalarT],
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload
def affine_transform(
    input: onp.SequenceND[int],
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def affine_transform(
    input: onp.SequenceND[list[float]] | list[float],
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def affine_transform(
    input: onp.SequenceND[list[complex]] | list[complex],
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload
def affine_transform(
    input: onp.ToComplexND,
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    output: str | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[Any]: ...
@overload
def affine_transform[ScalarT: np.generic](
    input: onp.ToComplexND,
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: _ArrayOrDType[ScalarT],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload
def affine_transform(
    input: onp.ToComplexND,
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[bool],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.bool]: ...
@overload
def affine_transform(
    input: onp.ToComplexND,
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[op.JustInt],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def affine_transform(
    input: onp.ToComplexND,
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[op.Just[float]],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def affine_transform(
    input: onp.ToComplexND,
    matrix: onp.ToFloat1D | onp.ToFloat2D,
    offset: onp.ToFloat | onp.ToFloat1D = 0.0,
    output_shape: onp.ToInt1D | None = None,
    *,
    output: type[op.JustComplex],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...

#
@overload  # array API
def shift[ArrayT: XPArray](
    input: ArrayT,
    shift: onp.ToFloat | onp.ToFloatND | XPArray,
    output: XPArray | _AnyDType | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> ArrayT: ...
@overload
def shift[ArrayT: onp.ArrayND[np.bool | npc.integer | npc.inexact32 | npc.inexact64]](
    input: ArrayT,
    shift: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> ArrayT: ...
@overload
def shift(
    input: onp.SequenceND[int],
    shift: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def shift(
    input: onp.SequenceND[list[float]] | list[float],
    shift: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def shift(
    input: onp.SequenceND[list[complex]] | list[complex],
    shift: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload
def shift(
    input: onp.ToComplexND,
    shift: onp.ToFloat | onp.ToFloatND,
    output: str | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[Any]: ...
@overload
def shift[ScalarT: np.generic](
    input: onp.ToComplexND,
    shift: onp.ToFloat | onp.ToFloatND,
    output: _ArrayOrDType[ScalarT],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload
def shift(
    input: onp.ToComplexND,
    shift: onp.ToFloat | onp.ToFloatND,
    output: type[bool],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.bool]: ...
@overload
def shift(
    input: onp.ToComplexND,
    shift: onp.ToFloat | onp.ToFloatND,
    output: type[op.JustInt],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def shift(
    input: onp.ToComplexND,
    shift: onp.ToFloat | onp.ToFloatND,
    output: type[op.Just[float]],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def shift(
    input: onp.ToComplexND,
    shift: onp.ToFloat | onp.ToFloatND,
    output: type[op.JustComplex],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...

#
@overload  # array API
def zoom[ArrayT: XPArray](
    input: ArrayT,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: XPArray | _AnyDType | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> ArrayT: ...
@overload
def zoom[ArrayT: onp.ArrayND[np.bool | npc.integer | npc.inexact32 | npc.inexact64]](
    input: ArrayT,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> ArrayT: ...
@overload
def zoom(
    input: onp.SequenceND[int],
    zoom: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[np.int_]: ...
@overload
def zoom(
    input: onp.SequenceND[list[float]] | list[float],
    zoom: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload
def zoom(
    input: onp.SequenceND[list[complex]] | list[complex],
    zoom: onp.ToFloat | onp.ToFloatND,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[np.complex128]: ...
@overload
def zoom(
    input: onp.ToComplexND,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: str | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[Any]: ...
@overload
def zoom[ScalarT: np.generic](
    input: onp.ToComplexND,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: _ArrayOrDType[ScalarT],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[ScalarT]: ...
@overload
def zoom(
    input: onp.ToComplexND,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: type[bool],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[np.bool]: ...
@overload
def zoom(
    input: onp.ToComplexND,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: type[op.JustInt],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[np.int_]: ...
@overload
def zoom(
    input: onp.ToComplexND,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: type[op.Just[float]],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload
def zoom(
    input: onp.ToComplexND,
    zoom: onp.ToFloat | onp.ToFloatND,
    output: type[op.JustComplex],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
    *,
    grid_mode: bool = False,
) -> onp.ArrayND[np.complex128]: ...

#
@overload  # array API
def rotate[ArrayT: XPArray](
    input: ArrayT,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    output: XPArray | _AnyDType | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> ArrayT: ...
@overload
def rotate[ArrayT: onp.ArrayND[np.bool | npc.integer | npc.inexact32 | npc.inexact64]](
    input: ArrayT,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> ArrayT: ...
@overload
def rotate(
    input: onp.SequenceND[int],
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def rotate(
    input: onp.SequenceND[list[float]] | list[float],
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def rotate(
    input: onp.SequenceND[list[complex]] | list[complex],
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    output: None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToFloat = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload
def rotate(
    input: onp.ToComplexND,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    output: str | None = None,
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[Any]: ...
@overload
def rotate[ScalarT: np.generic](
    input: onp.ToComplexND,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    *,
    output: _ArrayOrDType[ScalarT],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload
def rotate(
    input: onp.ToComplexND,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    *,
    output: type[bool],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.bool]: ...
@overload
def rotate(
    input: onp.ToComplexND,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    *,
    output: type[op.JustInt],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.int_]: ...
@overload
def rotate(
    input: onp.ToComplexND,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    *,
    output: type[op.Just[float]],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload
def rotate(
    input: onp.ToComplexND,
    angle: onp.ToFloat,
    axes: tuple[onp.ToInt, onp.ToInt] = (1, 0),
    reshape: bool = True,
    *,
    output: type[op.JustComplex],
    order: onp.ToInt = 3,
    mode: _Mode = "constant",
    cval: onp.ToComplex = 0.0,
    prefilter: bool = True,
) -> onp.ArrayND[np.complex128]: ...
