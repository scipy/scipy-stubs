from collections.abc import Buffer
from types import EllipsisType
from typing import (
    Any,
    Generic,
    Never,
    Protocol,
    Self,
    SupportsComplex,
    SupportsFloat,
    SupportsIndex,
    SupportsInt,
    final,
    overload,
    type_check_only,
)
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _spbase, sparray
from ._coo import coo_array
from ._matrix import spmatrix

###

type _Scalar = npc.number | np.bool
type _ToNumber = SupportsIndex | SupportsInt | SupportsFloat | SupportsComplex | str | Buffer
type _AsInt = int | npc.integer

type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _JustAnyShape = tuple[Never, Never, Never]

# 1d simple index
type _ToIndex1 = _AsInt | tuple[_AsInt]
# 2d simple index
type _ToIndex2 = tuple[_AsInt, _AsInt]
# 1d multi-index of a 2d array
type _ToIndex1Of2 = _ToIndex1 | tuple[_AsInt, _ToSlice | onp.ToInt1D] | tuple[_ToSlice | onp.ToInt1D, _AsInt]
# 2d multi-index of a 2d array
type _ToIndex2Of2 = tuple[onp.ToIntStrict1D, onp.ToIntStrict1D] | _spbase[np.bool, _2D] | onp.Array2D[np.bool]

# single slice-like index (maintains axis)
type _ToSlice = slice[SupportsIndex | None, SupportsIndex | None, SupportsIndex | None] | EllipsisType
# axis-wise slice (maintains 1d or 2d shape)
type _ToSlice1 = (
    _ToSlice
    | onp.ToJustInt1D
    | onp.ToJustBoolStrict1D
    | _spbase[np.bool, _1D]
    | tuple[int, None]
    | tuple[None, int]
    | tuple[_ToSlice, onp.ToInt1D | _spbase[np.bool, _1D]]
    | tuple[onp.ToInt1D | _spbase[np.bool, _1D], _ToSlice]
    | tuple[_ToSlice, _ToSlice]
    | tuple[onp.Array2D[npc.integer], onp.ToInt1D]
    | tuple[onp.ToInt1D, onp.Array2D[npc.integer]]
)

_ScalarT_co = TypeVar("_ScalarT_co", bound=_Scalar, default=Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, *tuple[int, ...]], default=tuple[Any, ...], covariant=True)

@final
@type_check_only
class _CanInnerIndex[OutT, ShapeT](Protocol):
    @property
    def shape(self, /) -> ShapeT: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> OutT: ...

###

INT_TYPES: tuple[type[int], type[npc.integer]] = ...

class IndexMixin(Generic[_ScalarT_co, _ShapeT_co]):
    @overload  # ?d  (workaround)
    def __getitem__[ST: _Scalar](self: IndexMixin[ST, _JustAnyShape], ix: _ToIndex1, /) -> coo_array[ST, tuple[int]] | Any: ...  # type: ignore[overload-overlap]
    @overload
    def __getitem__[ST: _Scalar](self: IndexMixin[ST, _1D], ix: _ToIndex1, /) -> ST: ...  # type: ignore[overload-overlap]
    @overload
    def __getitem__[ST: _Scalar](self: IndexMixin[ST, _1D], ix: None, /) -> coo_array[ST, tuple[int, int]]: ...
    @overload
    def __getitem__[ST: _Scalar](self: IndexMixin[ST, _2D], ix: _ToIndex2, /) -> ST: ...  # type: ignore[overload-overlap]
    @overload
    def __getitem__[SelfMatrixT: spmatrix](self: SelfMatrixT, ixs: _ToIndex1Of2, /) -> SelfMatrixT: ...  # type: ignore[misc]
    @overload
    def __getitem__[ST: _Scalar](self: sparray[ST], ixs: _ToIndex1Of2, /) -> coo_array[ST, tuple[int]]: ...  # type: ignore[misc]
    @overload
    def __getitem__(self, ixs: tuple[()], /) -> Self: ...
    @overload  # tuple[int, ...] | (?d, 1d)  (workaround)
    def __getitem__(
        self,
        ixs: (
            tuple[_AsInt, ...]
            | tuple[onp.ArrayND[npc.integer, _JustAnyShape], onp.ToIntStrict1D]
            | tuple[onp.ToIntStrict1D, onp.ArrayND[npc.integer, _JustAnyShape]]
        ),
        /,
    ) -> Any: ...
    @overload
    def __getitem__(self, ixs: _ToSlice1, /) -> Self: ...
    @overload
    def __getitem__[OutT](self: _CanInnerIndex[OutT, _2D], ixs: _ToIndex2Of2, /) -> OutT: ...
    @overload
    def __getitem__(
        self, ixs: tuple[_AsInt | _ToSlice | onp.ToInt1D | onp.ToJustInt2D | None, ...] | onp.ArrayND[np.bool], /
    ) -> Any: ...

    #
    @overload
    def __setitem__(
        self: IndexMixin[Any, _1D],
        ix: _ToIndex1 | _ToSlice | onp.ToInt1D | _spbase[np.bool, _1D],
        x: _ToNumber | onp.ToComplexND | _spbase,
        /,
    ) -> None: ...
    @overload
    def __setitem__(
        self: IndexMixin[Any, _2D],
        ix: (
            _ToIndex1Of2
            | _ToIndex2Of2
            | _ToSlice1
            | tuple[onp.ToJustInt2D, _AsInt | onp.ToInt1D | onp.ToJustInt2D]
            | tuple[_AsInt | onp.ToInt1D, onp.ToJustInt2D]
        ),
        x: onp.ToComplex | onp.ToComplexND | _spbase,
        /,
    ) -> None: ...
