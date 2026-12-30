from collections.abc import Sequence
from typing import Any, Generic, Literal, Never, Protocol, Self, SupportsIndex, final, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _CanAsFloat64, _CanDTypeAsAny, _spbase, sparray
from ._coo import coo_array, coo_matrix
from ._matrix import spmatrix
from ._sputils import _ScalarLike
from scipy._typing import to_number

__all__: list[str] = []

type _AtLeast3D = tuple[int, int, int, *tuple[int, ...]]

_ScalarT_co = TypeVar("_ScalarT_co", bound=to_number, default=Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, *tuple[int, ...]], default=tuple[Any, ...], covariant=True)

@final
@type_check_only
class _CanAsFloat32[ST: np.generic, OutT](Protocol):
    @property
    def dtype(self, /) -> np.dtype[ST]: ...
    @type_check_only
    def __assoc_as_float32__(self, /) -> OutT: ...

@final
@type_check_only
class _CanInexact[OutT](Protocol):
    @type_check_only
    def __assoc_inexact__(self, /) -> OutT: ...

###

class _data_matrix(_spbase[_ScalarT_co, _ShapeT_co], Generic[_ScalarT_co, _ShapeT_co]):
    # NOTE: These three methods do not exist at runtime.
    @type_check_only
    def __assoc_as_float32__(self, /) -> _data_matrix[np.float32, _ShapeT_co]: ...
    @type_check_only
    def __assoc_as_float64__(self, /) -> _data_matrix[np.float64, _ShapeT_co]: ...
    @type_check_only
    @overload  # ? | ~integer  (workaround)
    def __assoc_inexact__[OutT](self: _CanDTypeAsAny[np.integer[Never], OutT], /) -> OutT: ...
    @overload  # ~i16
    def __assoc_inexact__[OutT](self: _CanAsFloat32[npc.integer16, OutT], /) -> OutT: ...
    @overload  # ~i32 | ~i64
    def __assoc_inexact__[OutT](self: _CanAsFloat64[npc.integer64 | npc.integer32, OutT], /) -> OutT: ...
    @overload  # fallback
    def __assoc_inexact__(self, /) -> Self: ...

    #
    @property
    @override
    def format(self, /) -> Literal["bsr", "coo", "csc", "csr", "dia"]: ...

    #
    @property
    def dtype(self, /) -> np.dtype[_ScalarT_co]: ...

    #
    @overload
    def __init__(
        self, /, arg1: _spbase[_ScalarT_co, _ShapeT_co] | onp.CanArrayND[_ScalarT_co, _ShapeT_co], *, maxprint: int | None = None
    ) -> None: ...
    @overload
    def __init__[ST: to_number](
        self: _data_matrix[ST, tuple[int]], /, arg1: Sequence[ST], *, maxprint: int | None = None
    ) -> None: ...
    @overload
    def __init__[ST: to_number](
        self: _data_matrix[ST, tuple[int, int]],
        /,
        arg1: Sequence[onp.CanArrayND[ST] | Sequence[ST]],
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: _data_matrix[np.float64, tuple[int]], /, arg1: tuple[SupportsIndex], *, maxprint: int | None = None
    ) -> None: ...
    @overload
    def __init__(
        self: _data_matrix[np.float64, tuple[int, int]],
        /,
        arg1: tuple[SupportsIndex, SupportsIndex],
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload
    def __init__(self, /, arg1: onp.CanArrayND[_ScalarT_co], *, maxprint: int | None = None) -> None: ...

    #
    @override
    def __itruediv__(self, rhs: _ScalarLike, /) -> Self: ...  # type: ignore[override]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]

    # NOTE: The following methods do not convert the scalar type
    def sign(self, /) -> Self: ...
    def ceil(self, /) -> Self: ...
    def floor(self, /) -> Self: ...
    def trunc(self, /) -> Self: ...

    #
    def rint[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def sqrt[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def expm1[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def log1p[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def sin[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def arcsin[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def sinh[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def arcsinh[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def tan[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def arctan[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def tanh[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def arctanh[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def deg2rad[OutT](self: _CanInexact[OutT], /) -> OutT: ...
    def rad2deg[OutT](self: _CanInexact[OutT], /) -> OutT: ...

class _minmax_mixin(Generic[_ScalarT_co, _ShapeT_co]):
    # NOTE: The following 4 methods have identical signatures
    @overload  # axis: None = ..., out: None = ...
    def max(self, /, axis: None = None, out: None = None, *, explicit: bool = False) -> _ScalarT_co: ...
    @overload  # ?d|>2d sparray, axis: int | tuple, out: None = ...  (workaround)
    def max[ST: to_number](  # type: ignore[misc]
        self: sparray[ST, _AtLeast3D],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt | tuple[SupportsIndex, ...],
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST] | Any: ...
    @overload  # 1-d, axis: int, out: None = ...
    def max[ST: to_number](
        self: _minmax_mixin[ST, tuple[int]], /, axis: onp.ToInt | None = None, out: None = None, *, explicit: bool = False
    ) -> ST: ...
    @overload  # sparray, axis: int, out: None = ...
    def max[ST: to_number](  # type: ignore[misc]
        self: sparray[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST, tuple[int]]: ...
    @overload  # spmatrix, axis: int, out: None = ...
    def max[ST: to_number](  # type: ignore[misc]
        self: spmatrix[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_matrix[ST]: ...
    #
    @overload  # axis: None = ..., out: None = ...
    def nanmax(self, /, axis: None = None, out: None = None, *, explicit: bool = False) -> _ScalarT_co: ...
    @overload  # ?d|>2d sparray, axis: int | tuple, out: None = ...  (workaround)
    def nanmax[ST: to_number](  # type: ignore[misc]
        self: sparray[ST, _AtLeast3D],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt | tuple[SupportsIndex, ...],
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST] | Any: ...
    @overload  # 1-d, axis: int, out: None = ...
    def nanmax[ST: to_number](
        self: _minmax_mixin[ST, tuple[int]], /, axis: onp.ToInt | None = None, out: None = None, *, explicit: bool = False
    ) -> ST: ...
    @overload  # sparray, axis: int, out: None = ...
    def nanmax[ST: to_number](  # type: ignore[misc]
        self: sparray[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST, tuple[int]]: ...
    @overload  # spmatrix, axis: int, out: None = ...
    def nanmax[ST: to_number](  # type: ignore[misc]
        self: spmatrix[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_matrix[ST]: ...
    #
    @overload  # axis: None = ..., out: None = ...
    def min(self, /, axis: None = None, out: None = None, *, explicit: bool = False) -> _ScalarT_co: ...
    @overload  # ?d|>2d sparray, axis: int | tuple, out: None = ...  (workaround)
    def min[ST: to_number](  # type: ignore[misc]
        self: sparray[ST, _AtLeast3D],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt | tuple[SupportsIndex, ...],
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST] | Any: ...
    @overload  # 1-d, axis: int, out: None = ...
    def min[ST: to_number](
        self: _minmax_mixin[ST, tuple[int]], /, axis: onp.ToInt | None = None, out: None = None, *, explicit: bool = False
    ) -> ST: ...
    @overload  # sparray, axis: int, out: None = ...
    def min[ST: to_number](  # type: ignore[misc]
        self: sparray[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST, tuple[int]]: ...
    @overload  # spmatrix, axis: int, out: None = ...
    def min[ST: to_number](  # type: ignore[misc]
        self: spmatrix[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_matrix[ST]: ...
    #
    @overload  # axis: None = ..., out: None = ...
    def nanmin(self, /, axis: None = None, out: None = None, *, explicit: bool = False) -> _ScalarT_co: ...
    @overload  # ?d|>2d sparray, axis: int | tuple, out: None = ...  (workaround)
    def nanmin[ST: to_number](  # type: ignore[misc]
        self: sparray[ST, _AtLeast3D],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt | tuple[SupportsIndex, ...],
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST] | Any: ...
    @overload  # 1-d, axis: int, out: None = ...
    def nanmin[ST: to_number](
        self: _minmax_mixin[ST, tuple[int]], /, axis: onp.ToInt | None = None, out: None = None, *, explicit: bool = False
    ) -> ST: ...
    @overload  # sparray, axis: int, out: None = ...
    def nanmin[ST: to_number](  # type: ignore[misc]
        self: sparray[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_array[ST, tuple[int]]: ...
    @overload  # spmatrix, axis: int, out: None = ...
    def nanmin[ST: to_number](  # type: ignore[misc]
        self: spmatrix[ST],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt,
        out: None = None,
        *,
        explicit: bool = False,
    ) -> coo_matrix[ST]: ...

    # NOTE: The following 2 methods have identical signatures
    @overload  # axis: None = ..., out: None = ...
    def argmax(self, /, axis: None = None, out: None = None, *, explicit: bool = False) -> int: ...
    @overload  # ?d|>2d sparray, axis: int | tuple, out: None = ...  (workaround)
    def argmax(  # type: ignore[misc]
        self: sparray[Any, _AtLeast3D],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt | tuple[SupportsIndex, ...],
        out: None = None,
        *,
        explicit: bool = False,
    ) -> onp.ArrayND[np.intp] | Any: ...
    @overload  # 1-d, axis: int, out: None = ...
    def argmax(
        self: _minmax_mixin[Any, tuple[int]], /, axis: onp.ToInt | None = None, out: None = None, *, explicit: bool = False
    ) -> int: ...
    @overload  # sparray, axis: int, out: None = ...
    def argmax(self: sparray, /, axis: onp.ToInt, out: None = None, *, explicit: bool = False) -> onp.Array1D[np.intp]: ...  # type: ignore[misc]
    @overload  # spmatrix, axis: int, out: None = ...
    def argmax(self: spmatrix, /, axis: onp.ToInt, out: None = None, *, explicit: bool = False) -> onp.Matrix[np.intp]: ...  # type: ignore[misc]

    #
    @overload  # axis: None = ..., out: None = ...
    def argmin(self, /, axis: None = None, out: None = None, *, explicit: bool = False) -> int: ...
    @overload  # ?d|>2d sparray, axis: int | tuple, out: None = ...  (workaround)
    def argmin(  # type: ignore[misc]
        self: sparray[Any, _AtLeast3D],  # zuban: ignore[misc]
        /,
        axis: onp.ToInt | tuple[SupportsIndex, ...],
        out: None = None,
        *,
        explicit: bool = False,
    ) -> onp.ArrayND[np.intp] | Any: ...
    @overload  # 1-d, axis: int, out: None = ...
    def argmin(
        self: _minmax_mixin[Any, tuple[int]], /, axis: onp.ToInt | None = None, out: None = None, *, explicit: bool = False
    ) -> int: ...
    @overload  # sparray, axis: int, out: None = ...
    def argmin(self: sparray, /, axis: onp.ToInt, out: None = None, *, explicit: bool = False) -> onp.Array1D[np.intp]: ...  # type: ignore[misc]
    @overload  # spmatrix, axis: int, out: None = ...
    def argmin(self: spmatrix, /, axis: onp.ToInt, out: None = None, *, explicit: bool = False) -> onp.Matrix[np.intp]: ...  # type: ignore[misc]
