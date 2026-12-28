from collections.abc import Iterable
from typing import Any, Literal, SupportsIndex, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

__all__ = [
    "binary_closing",
    "binary_dilation",
    "binary_erosion",
    "binary_fill_holes",
    "binary_hit_or_miss",
    "binary_opening",
    "binary_propagation",
    "black_tophat",
    "distance_transform_bf",
    "distance_transform_cdt",
    "distance_transform_edt",
    "generate_binary_structure",
    "grey_closing",
    "grey_dilation",
    "grey_erosion",
    "grey_opening",
    "iterate_structure",
    "morphological_gradient",
    "morphological_laplace",
    "white_tophat",
]

###

type _Mode = Literal["reflect", "constant", "nearest", "mirror", "wrap"]
type _Metric1 = Literal["euclidean"]
type _Metric2 = Literal["taxicab", "cityblock", "manhattan"]
type _Metric3 = Literal["chessboard"]

type _Ints = onp.ToInt | onp.ToInt1D
type _Origin = onp.ToInt | onp.ToInt1D

_ShapeT = TypeVar("_ShapeT", bound=tuple[int, ...], default=tuple[Any, ...])
_OriginScalarT = TypeVar("_OriginScalarT", bound=int | npc.integer, default=int)

###

# NOTE: On numpy<2.1, pyright reports 2 false positive incompatible overload errors here.
# pyright: reportOverlappingOverload=false

# `iterations` 0 or 1 returns a copy of `structure` (dtype kept); a plain `int` is assumed to be > 1.
@overload  # array API
def iterate_structure[ArrayT: XPArray](structure: ArrayT, iterations: onp.ToInt, origin: None = None) -> ArrayT: ...
@overload  # array API
def iterate_structure[ArrayT: XPArray, OriginT: int | npc.integer](
    structure: ArrayT, iterations: onp.ToInt, origin: OriginT | Iterable[OriginT]
) -> tuple[ArrayT, list[OriginT]]: ...
@overload  # known shape, iterations=0|1
def iterate_structure[ScalarT: np.bool | npc.integer | npc.floating, ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap]
    structure: onp.ArrayND[ScalarT, ShapeT], iterations: Literal[0, 1], origin: _Origin | None = None
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # unknown shape, iterations=0|1
def iterate_structure(  # type: ignore[overload-overlap]
    structure: onp.ToFloatND, iterations: Literal[0, 1], origin: _Origin | None = None
) -> onp.ArrayND[Any]: ...
@overload  # known shape
def iterate_structure(
    structure: onp.ArrayND[np.bool | npc.integer | npc.floating, _ShapeT], iterations: onp.ToInt, origin: None = None
) -> onp.ArrayND[np.bool, _ShapeT]: ...
@overload  # known shape, origin=<given>
def iterate_structure(
    structure: onp.ArrayND[np.bool | npc.integer | npc.floating, _ShapeT],
    iterations: int | _OriginScalarT,
    origin: _OriginScalarT | Iterable[_OriginScalarT],
) -> tuple[onp.ArrayND[np.bool, _ShapeT], list[_OriginScalarT]]: ...
@overload  # unknown shape
def iterate_structure(structure: onp.ToFloatND, iterations: onp.ToInt, origin: None = None) -> onp.ArrayND[np.bool]: ...
@overload  # unknown shape, origin=<given>
def iterate_structure(
    structure: onp.ToFloatND, iterations: int | _OriginScalarT, origin: _OriginScalarT | Iterable[_OriginScalarT]
) -> tuple[onp.ArrayND[np.bool], list[_OriginScalarT]]: ...

#
@overload
def generate_binary_structure(rank: Literal[0, -1, -2, -3], connectivity: onp.ToInt) -> onp.Array0D[np.bool]: ...
@overload
def generate_binary_structure(rank: Literal[1], connectivity: onp.ToInt) -> onp.Array1D[np.bool]: ...
@overload
def generate_binary_structure(rank: Literal[2], connectivity: onp.ToInt) -> onp.Array2D[np.bool]: ...
@overload
def generate_binary_structure(rank: Literal[3], connectivity: onp.ToInt) -> onp.Array3D[np.bool]: ...
@overload
def generate_binary_structure(rank: onp.ToInt, connectivity: onp.ToInt) -> onp.ArrayND[np.bool]: ...

#
@overload  # array API
def binary_erosion[ArrayT: XPArray](
    input: ArrayT,
    structure: XPArray | None = None,
    iterations: SupportsIndex = 1,
    mask: XPArray | None = None,
    output: XPArray | None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def binary_erosion[ShapeT: tuple[int, ...]](
    input: onp.ArrayND[npc.floating | npc.integer | np.bool, ShapeT],
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    mask: onp.ToFloatND | None = None,
    output: None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool, ShapeT]: ...
@overload
def binary_erosion(
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    mask: onp.ToFloatND | None = None,
    output: None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def binary_erosion[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    mask: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    axes: _Ints | None = None,
) -> OutputArrayT: ...

# keep in sync with `binary_erosion`
@overload  # array API
def binary_dilation[ArrayT: XPArray](
    input: ArrayT,
    structure: XPArray | None = None,
    iterations: SupportsIndex = 1,
    mask: XPArray | None = None,
    output: XPArray | None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def binary_dilation[ShapeT: tuple[int, ...]](
    input: onp.ArrayND[npc.floating | npc.integer | np.bool, ShapeT],
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    mask: onp.ToFloatND | None = None,
    output: None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool, ShapeT]: ...
@overload
def binary_dilation(
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    mask: onp.ToFloatND | None = None,
    output: None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def binary_dilation[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    mask: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    brute_force: bool = False,
    axes: _Ints | None = None,
) -> OutputArrayT: ...

# keep roughly in sync with `binary_erosion` (but with shuffled `mask`, `output` and `origin`)
@overload  # array API
def binary_opening[ArrayT: XPArray](
    input: ArrayT,
    structure: XPArray | None = None,
    iterations: SupportsIndex = 1,
    output: XPArray | None = None,
    origin: _Origin = 0,
    mask: XPArray | None = None,
    border_value: SupportsIndex = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def binary_opening(
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    output: None = None,
    origin: _Origin = 0,
    mask: onp.ToFloatND | None = None,
    border_value: SupportsIndex = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def binary_opening[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    *,
    output: OutputArrayT,
    origin: _Origin = 0,
    mask: onp.ToFloatND | None = None,
    border_value: SupportsIndex = 0,
    brute_force: bool = False,
    axes: _Ints | None = None,
) -> OutputArrayT: ...

# keep roughly in sync with `binary_erosion`
@overload  # array API
def binary_closing[ArrayT: XPArray](
    input: ArrayT,
    structure: XPArray | None = None,
    iterations: SupportsIndex = 1,
    output: XPArray | None = None,
    origin: _Origin = 0,
    mask: XPArray | None = None,
    border_value: SupportsIndex = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def binary_closing(
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    output: None = None,
    origin: _Origin = 0,
    mask: onp.ToFloatND | None = None,
    border_value: SupportsIndex = 0,
    brute_force: bool = False,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def binary_closing[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    iterations: SupportsIndex = 1,
    *,
    output: OutputArrayT,
    origin: _Origin = 0,
    mask: onp.ToFloatND | None = None,
    border_value: SupportsIndex = 0,
    brute_force: bool = False,
    axes: _Ints | None = None,
) -> OutputArrayT: ...

# keep roughly in sync with `binary_erosion`
@overload  # array API
def binary_hit_or_miss[ArrayT: XPArray](
    input: ArrayT,
    structure1: XPArray | None = None,
    structure2: XPArray | None = None,
    output: XPArray | None = None,
    origin1: _Origin = 0,
    origin2: _Origin | None = None,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def binary_hit_or_miss(
    input: onp.ToFloatND,
    structure1: onp.ToFloatND | None = None,
    structure2: onp.ToFloatND | None = None,
    output: None = None,
    origin1: _Origin = 0,
    origin2: _Origin | None = None,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def binary_hit_or_miss(
    input: onp.ToFloatND,
    structure1: onp.ToFloatND | None = None,
    structure2: onp.ToFloatND | None = None,
    *,
    output: onp.ArrayND[np.bool | npc.integer | npc.floating],
    origin1: _Origin = 0,
    origin2: _Origin | None = None,
    axes: _Ints | None = None,
) -> None: ...

# keep roughly in sync with `binary_erosion`
@overload  # array API
def binary_propagation[ArrayT: XPArray](
    input: ArrayT,
    structure: XPArray | None = None,
    mask: XPArray | None = None,
    output: XPArray | None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def binary_propagation(
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    mask: onp.ToFloatND | None = None,
    output: None = None,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def binary_propagation[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    mask: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    border_value: SupportsIndex = 0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...

# keep roughly in sync with `binary_erosion`
@overload  # array API
def binary_fill_holes[ArrayT: XPArray](
    input: ArrayT,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def binary_fill_holes[ShapeT: tuple[int, ...]](
    input: onp.ArrayND[npc.floating | npc.integer | np.bool, ShapeT],
    structure: onp.ToFloatND | None = None,
    output: None = None,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool, ShapeT]: ...
@overload
def binary_fill_holes(
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def binary_fill_holes(
    input: onp.ToFloatND,
    structure: onp.ToFloatND | None = None,
    *,
    output: onp.ArrayND[np.bool | npc.integer | npc.floating],
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> None: ...

#
@overload  # array API
def grey_erosion[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def grey_erosion[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_erosion[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_erosion(
    input: onp.SequenceND[bool],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def grey_erosion(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def grey_erosion(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def grey_erosion(
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with `grey_erosion`
@overload  # array API
def grey_dilation[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def grey_dilation[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_dilation[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_dilation(
    input: onp.SequenceND[bool],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def grey_dilation(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def grey_dilation(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def grey_dilation(
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with `grey_erosion`
@overload  # array API
def grey_opening[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def grey_opening[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_opening[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_opening(
    input: onp.SequenceND[bool],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def grey_opening(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def grey_opening(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def grey_opening(
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with `grey_erosion`
@overload  # array API
def grey_closing[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def grey_closing[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_closing[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def grey_closing(
    input: onp.SequenceND[bool],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def grey_closing(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def grey_closing(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def grey_closing(
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep roughly in sync with `grey_erosion`
@overload  # array API
def morphological_gradient[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def morphological_gradient[OutputArrayT: onp.ArrayND[npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def morphological_gradient[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def morphological_gradient(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def morphological_gradient(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def morphological_gradient(
    input: onp.ToArrayND[op.Just[float] | op.JustInt, npc.floating | npc.integer],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep roughly in sync with `grey_erosion`
@overload  # array API
def morphological_laplace[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def morphological_laplace[OutputArrayT: onp.ArrayND[npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def morphological_laplace[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def morphological_laplace(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def morphological_laplace(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def morphological_laplace(
    input: onp.ToArrayND[op.Just[float] | op.JustInt, npc.floating | npc.integer],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with `grey_erosion`
@overload  # array API
def white_tophat[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def white_tophat[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def white_tophat[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def white_tophat(
    input: onp.SequenceND[bool],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def white_tophat(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def white_tophat(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def white_tophat(
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

# keep in sync with `grey_erosion`
@overload  # array API
def black_tophat[ArrayT: XPArray](
    input: ArrayT,
    size: _Ints | None = None,
    footprint: XPArray | None = None,
    structure: XPArray | None = None,
    output: XPArray | None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> ArrayT: ...
@overload
def black_tophat[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: OutputArrayT,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def black_tophat[OutputArrayT: onp.ArrayND[np.bool | npc.integer | npc.floating]](
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    *,
    output: OutputArrayT,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    axes: _Ints | None = None,
) -> OutputArrayT: ...
@overload
def black_tophat(
    input: onp.SequenceND[bool],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.bool]: ...
@overload
def black_tophat(
    input: onp.SequenceND[list[int]] | list[int],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.int_]: ...
@overload
def black_tophat(
    input: onp.SequenceND[list[float]] | list[float],
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def black_tophat(
    input: onp.ToFloatND,
    size: _Ints | None = None,
    footprint: onp.ToFloatND | None = None,
    structure: onp.ToFloatND | None = None,
    output: None = None,
    mode: _Mode = "reflect",
    cval: onp.ToFloat = 0.0,
    origin: _Origin = 0,
    *,
    axes: _Ints | None = None,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def distance_transform_bf[ArrayT: XPArray](
    input: ArrayT,
    metric: _Metric1 | _Metric2 | _Metric3 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | XPArray | None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: None = None,
    indices: None = None,
) -> ArrayT: ...
@overload  # array API
def distance_transform_bf[ArrayT: XPArray](
    input: ArrayT,
    metric: _Metric1 | _Metric2 | _Metric3 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | XPArray | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: XPArray | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API
def distance_transform_bf[ArrayT: XPArray](
    input: ArrayT,
    metric: _Metric1 | _Metric2 | _Metric3 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | XPArray | None = None,
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: XPArray | None = None,
) -> ArrayT: ...
@overload  # return_distances=False, return_indices=True
def distance_transform_bf(
    input: onp.ToFloatND,
    metric: _Metric1 | _Metric2 | _Metric3 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # metric == "euclidean" (default), distances=<given>, return_indices=False (default)
def distance_transform_bf(
    input: onp.ToFloatND,
    metric: _Metric1 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    *,
    distances: onp.ArrayND[np.float64],
    indices: None = None,
) -> None: ...
@overload  # metric == "euclidean" (default), distances=<given>, return_indices=True
def distance_transform_bf(
    input: onp.ToFloatND,
    metric: _Metric1 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: onp.ArrayND[np.float64],
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # metric == "euclidean" (default), return_distances=True (default), return_indices=False (default)
def distance_transform_bf(
    input: onp.ToFloatND,
    metric: _Metric1 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # metric == "euclidean" (default), return_distances=True (default), return_indices=True
def distance_transform_bf(
    input: onp.ToFloatND,
    metric: _Metric1 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: None = None,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.int32]]: ...
@overload  # metric != "euclidean", distances=<given>, return_indices=False (default)
def distance_transform_bf(
    input: onp.ToComplex | onp.ToComplexND,
    metric: _Metric2 | _Metric3,
    sampling: None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    *,
    distances: onp.ArrayND[np.uint32],
    indices: None = None,
) -> None: ...
@overload  # metric != "euclidean", distances=<given>, return_indices=True
def distance_transform_bf(
    input: onp.ToComplex | onp.ToComplexND,
    metric: _Metric2 | _Metric3,
    sampling: None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: onp.ArrayND[np.uint32],
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # metric != "euclidean", return_distances=True (default), return_indices=False (default)
def distance_transform_bf(
    input: onp.ToComplex | onp.ToComplexND,
    metric: _Metric2 | _Metric3,
    sampling: None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.uint32]: ...
@overload  # metric != "euclidean", return_distances=True (default), return_indices=True
def distance_transform_bf(
    input: onp.ToComplex | onp.ToComplexND,
    metric: _Metric2 | _Metric3,
    sampling: None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: None = None,
) -> tuple[onp.ArrayND[np.uint32], onp.ArrayND[np.int32]]: ...
@overload  # metric == "euclidean" (default), return_indices=True, indices=<given>
def distance_transform_bf(
    input: onp.ToFloatND,
    metric: _Metric1 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: onp.ArrayND[np.int32],
) -> onp.ArrayND[np.float64]: ...
@overload  # metric != "euclidean", return_indices=True, indices=<given>
def distance_transform_bf(
    input: onp.ToComplex | onp.ToComplexND,
    metric: _Metric2 | _Metric3,
    sampling: None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: onp.ArrayND[np.int32],
) -> onp.ArrayND[np.uint32]: ...
@overload  # distances=<given>, return_indices=True, indices=<given>
def distance_transform_bf(
    input: onp.ToComplex | onp.ToComplexND,
    metric: _Metric1 | _Metric2 | _Metric3 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: onp.ArrayND[np.float64] | onp.ArrayND[np.uint32],
    indices: onp.ArrayND[np.int32],
) -> None: ...
@overload  # return_distances=False, return_indices=True, indices=<given>
def distance_transform_bf(
    input: onp.ToComplex | onp.ToComplexND,
    metric: _Metric1 | _Metric2 | _Metric3 = "euclidean",
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: onp.ArrayND[np.int32],
) -> None: ...

#
@overload  # array API
def distance_transform_cdt[ArrayT: XPArray](
    input: ArrayT,
    metric: _Metric2 | _Metric3 | onp.ToFloatND | XPArray = "chessboard",
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: XPArray | None = None,
    indices: None = None,
) -> ArrayT: ...
@overload  # array API
def distance_transform_cdt[ArrayT: XPArray](
    input: ArrayT,
    metric: _Metric2 | _Metric3 | onp.ToFloatND | XPArray = "chessboard",
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: XPArray | None = None,
    indices: XPArray | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API
def distance_transform_cdt[ArrayT: XPArray](
    input: ArrayT,
    metric: _Metric2 | _Metric3 | onp.ToFloatND | XPArray = "chessboard",
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: XPArray | None = None,
) -> ArrayT: ...
@overload  # return_distances=False, return_indices=True
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # distances=<given>, return_indices=False (default)
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    *,
    distances: onp.ArrayND[np.int32],
    indices: None = None,
) -> None: ...
@overload  # distances=<given>, return_indices=True
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: onp.ArrayND[np.int32],
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # known shape, return_distances=True (default), return_indices=False (default)
def distance_transform_cdt[ShapeT: onp.AtLeast1D](
    input: onp.ArrayND[npc.floating | npc.integer | np.bool, ShapeT],
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.int32, ShapeT]: ...
@overload  # return_distances=True (default), return_indices=False (default)
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # return_distances=True (default), return_indices=True
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: None = None,
) -> tuple[onp.ArrayND[np.int32], onp.ArrayND[np.int32]]: ...
@overload  # return_indices=True, indices=<given>
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: onp.ArrayND[np.int32],
) -> onp.ArrayND[np.int32]: ...
@overload  # distances=<given>, return_indices=True, indices=<given>
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: onp.ArrayND[np.int32],
    indices: onp.ArrayND[np.int32],
) -> None: ...
@overload  # return_distances=False, return_indices=True, indices=<given>
def distance_transform_cdt(
    input: onp.ToFloatND,
    metric: _Metric2 | _Metric3 | onp.ToFloatND = "chessboard",
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: onp.ArrayND[np.int32],
) -> None: ...

#
@overload  # array API
def distance_transform_edt[ArrayT: XPArray](
    input: ArrayT,
    sampling: onp.ToFloat | onp.ToFloat1D | XPArray | None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: XPArray | None = None,
    indices: None = None,
) -> ArrayT: ...
@overload  # array API
def distance_transform_edt[ArrayT: XPArray](
    input: ArrayT,
    sampling: onp.ToFloat | onp.ToFloat1D | XPArray | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: XPArray | None = None,
    indices: XPArray | None = None,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API
def distance_transform_edt[ArrayT: XPArray](
    input: ArrayT,
    sampling: onp.ToFloat | onp.ToFloat1D | XPArray | None = None,
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: XPArray | None = None,
) -> ArrayT: ...
@overload  # return_distances=False, return_indices=True
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # distances=<given>, return_indices=False (default)
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    *,
    distances: onp.ArrayND[np.float64],
    indices: None = None,
) -> None: ...
@overload  # distances=<given>, return_indices=True
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: onp.ArrayND[np.float64],
    indices: None = None,
) -> onp.ArrayND[np.int32]: ...
@overload  # known shape, return_distances=True (default), return_indices=False (default)
def distance_transform_edt[ShapeT: onp.AtLeast1D](
    input: onp.ArrayND[npc.floating | npc.integer | np.bool, ShapeT],
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # return_distances=True (default), return_indices=False (default)
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    return_indices: onp.ToFalse = False,
    distances: None = None,
    indices: None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # return_distances=True (default), return_indices=True
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: None = None,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.int32]]: ...
@overload  # return_indices=True, indices=<given>
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: onp.ArrayND[np.int32],
) -> onp.ArrayND[np.float64]: ...
@overload  # distances=<given>, return_indices=True, indices=<given>
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    return_distances: onp.ToTrue = True,
    *,
    return_indices: onp.ToTrue,
    distances: onp.ArrayND[np.float64],
    indices: onp.ArrayND[np.int32],
) -> None: ...
@overload  # return_distances=False, return_indices=True, indices=<given>
def distance_transform_edt(
    input: onp.ToFloatND,
    sampling: onp.ToFloat | onp.ToFloat1D | None = None,
    *,
    return_distances: onp.ToFalse,
    return_indices: onp.ToTrue,
    distances: None = None,
    indices: onp.ArrayND[np.int32],
) -> None: ...
