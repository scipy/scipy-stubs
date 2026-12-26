import types
from collections.abc import Iterable, Mapping
from typing import Any, Generic, Literal, overload, override
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._ndbspline import _SolverFunc
from scipy._typing import XPArray

__all__ = ["RegularGridInterpolator", "interpn"]

###

_CT_co = TypeVar("_CT_co", bound=npc.inexact, default=np.float64, covariant=True)

type _MethodReal = Literal["linear", "nearest", "slinear", "cubic", "quintic", "slinear_legacy", "cubic_legacy", "quintic_legacy"]
type _Method = Literal[_MethodReal, "pchip"]
type _MethodN = Literal[_Method, "splinef2d"]

type _ToPoints = Iterable[onp.ToFloat1D]

###

class RegularGridInterpolator(Generic[_CT_co]):
    _grid: tuple[onp.ArrayND[_CT_co], ...]
    _values: onp.ArrayND[_CT_co]
    method: _Method
    fill_value: float | Any | None
    bounds_error: bool

    @property
    def grid(self, /) -> tuple[onp.ArrayND[np.float64], ...]: ...
    @property
    def values(self, /) -> onp.ArrayND[_CT_co]: ...

    #
    @classmethod
    def __class_getitem__(cls, arg: type | object, /) -> types.GenericAlias: ...

    #
    @overload
    def __init__[InexactT: npc.inexact](
        self: RegularGridInterpolator[InexactT],
        /,
        points: _ToPoints,
        values: onp.ToArrayND[InexactT, InexactT],
        method: Literal["nearest"],
        bounds_error: bool = True,
        fill_value: onp.ToComplex | None = ...,  # np.nan
        *,
        solver: _SolverFunc[npc.number] | None = None,
        solver_args: Mapping[str, object] | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: RegularGridInterpolator[np.float64],
        /,
        points: _ToPoints,
        values: onp.ToFloatND,
        method: _Method = "linear",
        bounds_error: bool = True,
        fill_value: onp.ToFloat | None = ...,  # np.nan
        *,
        solver: _SolverFunc[npc.number] | None = None,
        solver_args: Mapping[str, object] | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: RegularGridInterpolator[np.complex128],
        /,
        points: _ToPoints,
        values: onp.ToJustComplexND,
        method: _MethodReal = "linear",
        bounds_error: bool = True,
        fill_value: onp.ToComplex | None = ...,  # np.nan
        *,
        solver: _SolverFunc[npc.number] | None = None,
        solver_args: Mapping[str, object] | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: RegularGridInterpolator[Any],
        /,
        points: _ToPoints,
        values: onp.ToComplexND,
        method: _MethodReal = "linear",
        bounds_error: bool = True,
        fill_value: onp.ToComplex | None = ...,  # np.nan
        *,
        solver: _SolverFunc[npc.number] | None = None,
        solver_args: Mapping[str, object] | None = None,
    ) -> None: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    @overload
    def __call__(
        self: RegularGridInterpolator[npc.inexact80 | npc.inexact32 | np.float16],
        /,
        xi: onp.ToFloatND,
        method: _Method | None,
        *,
        nu: onp.ToJustInt1D | None = None,
    ) -> onp.ArrayND[Any]: ...
    @overload
    def __call__(
        self, /, xi: onp.ToFloatND, method: _Method | None = None, *, nu: onp.ToJustInt1D | None = None
    ) -> onp.ArrayND[_CT_co]: ...

@overload  # array API
def interpn[ArrayT: XPArray](
    points: Iterable[ArrayT],
    values: XPArray,
    xi: onp.ToFloatND | XPArray | tuple[onp.ToFloat | XPArray, ...],
    method: _Method = "linear",
    bounds_error: bool = True,
    fill_value: onp.ToComplex | None = ...,  # np.nan
) -> ArrayT: ...
@overload
def interpn[InexactT: npc.inexact](  # type: ignore[overload-overlap,unused-ignore]  # mypy with numpy<2.5
    points: _ToPoints,
    values: onp.ToArrayND[InexactT, InexactT],
    xi: onp.ToFloatND,
    method: Literal["nearest"],
    bounds_error: bool = True,
    fill_value: onp.ToComplex | None = ...,  # np.nan
) -> onp.ArrayND[InexactT]: ...
@overload
def interpn(
    points: _ToPoints,
    values: onp.ToFloatND,
    xi: onp.ToFloatND,
    method: _MethodN = "linear",
    bounds_error: bool = True,
    fill_value: onp.ToFloat | None = ...,  # np.nan
) -> onp.ArrayND[np.float64]: ...
@overload
def interpn(
    points: _ToPoints,
    values: onp.ToJustComplexND,
    xi: onp.ToFloatND,
    method: _MethodReal = "linear",
    bounds_error: bool = True,
    fill_value: onp.ToComplex | None = ...,  # np.nan
) -> onp.ArrayND[np.complex128]: ...
@overload
def interpn(
    points: _ToPoints,
    values: onp.ToComplexND,
    xi: onp.ToFloatND,
    method: _MethodN = "linear",
    bounds_error: bool = True,
    fill_value: onp.ToComplex | None = ...,  # np.nan
) -> onp.ArrayND[Any]: ...
