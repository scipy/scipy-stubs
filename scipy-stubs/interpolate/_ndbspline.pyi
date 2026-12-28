import types
from collections.abc import Callable, Sequence
from typing import Any, Concatenate, Generic, Self, SupportsIndex, overload, override
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse import csr_array

__all__ = ["NdBSpline", "make_lsq_ndbspline"]

###

_CT_co = TypeVar("_CT_co", bound=npc.inexact64, default=np.float64, covariant=True)

type _ToKnots = tuple[onp.ToFloat1D, ...]
type _ToDegrees = SupportsIndex | Sequence[SupportsIndex] | onp.ToJustInt1D

type _DesignMatrix = csr_array[np.float64, tuple[int, int]]
type _SolverFunc[ScalarT: np.generic] = Callable[
    Concatenate[_DesignMatrix, onp.ArrayND[Any], ...], onp.ArrayND[ScalarT] | tuple[onp.ArrayND[ScalarT], onp.ToInt]
]
type _LSQSolverFunc = Callable[
    Concatenate[_DesignMatrix, onp.Array1D[Any], ...], tuple[onp.ArrayND[npc.number], onp.ToInt, *tuple[Any, ...]]
]

###

class NdBSpline(Generic[_CT_co]):
    extrapolate: bool

    @property
    def k(self, /) -> tuple[np.int64, ...]: ...
    @property
    def t(self, /) -> tuple[onp.Array1D[np.float64], ...]: ...
    @property
    def c(self, /) -> onp.ArrayND[_CT_co]: ...

    #
    @classmethod
    def __class_getitem__(cls, arg: type | object, /) -> types.GenericAlias: ...
    @classmethod
    def design_matrix(cls, xvals: onp.ToFloat2D, t: _ToKnots, k: _ToDegrees, extrapolate: bool = True) -> _DesignMatrix: ...

    #
    @overload
    def __init__(
        self: NdBSpline[np.float64], /, t: _ToKnots, c: onp.ToFloatND, k: _ToDegrees, *, extrapolate: bool | None = None
    ) -> None: ...
    @overload
    def __init__(
        self: NdBSpline[np.complex128], /, t: _ToKnots, c: onp.ToJustComplexND, k: _ToDegrees, *, extrapolate: bool | None = None
    ) -> None: ...
    @overload
    def __init__(
        self: NdBSpline[Any], /, t: _ToKnots, c: onp.ToComplexND, k: _ToDegrees, *, extrapolate: bool | None = None
    ) -> None: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    def __call__(
        self, /, xi: onp.ToFloatND, *, nu: onp.ToFloat1D | None = None, extrapolate: bool | None = None
    ) -> onp.ArrayND[_CT_co]: ...

    #
    def derivative(self, /, nu: onp.ToInt1D) -> Self: ...

#
@overload
def make_lsq_ndbspline(
    x: onp.ToFloat2D,
    y: onp.ToFloatND,
    t: _ToKnots,
    k: SupportsIndex | onp.ToInt1D = 3,
    *,
    w: onp.ToFloatND | None = None,
    grid: bool = False,
    solver: _LSQSolverFunc | None = None,
    **solver_args: object,
) -> NdBSpline[np.float64]: ...
@overload
def make_lsq_ndbspline(
    x: onp.ToFloat2D,
    y: onp.ToJustComplexND,
    t: _ToKnots,
    k: SupportsIndex | onp.ToInt1D = 3,
    *,
    w: onp.ToFloatND | None = None,
    grid: bool = False,
    solver: _LSQSolverFunc | None = None,
    **solver_args: object,
) -> NdBSpline[np.complex128]: ...
@overload
def make_lsq_ndbspline(
    x: onp.ToFloat2D,
    y: onp.ToComplexND,
    t: _ToKnots,
    k: SupportsIndex | onp.ToInt1D = 3,
    *,
    w: onp.ToFloatND | None = None,
    grid: bool = False,
    solver: _LSQSolverFunc | None = None,
    **solver_args: object,
) -> NdBSpline[Any]: ...

#
@overload
def make_ndbspl(
    points: _ToKnots,
    values: onp.ToFloatND,
    k: _ToDegrees = 3,
    *,
    solver: _SolverFunc[npc.number] | None = None,
    **solver_args: object,
) -> NdBSpline[np.float64]: ...
@overload
def make_ndbspl(
    points: _ToKnots,
    values: onp.ToJustComplexND,
    k: _ToDegrees = 3,
    *,
    solver: _SolverFunc[npc.number] | None = None,
    **solver_args: object,
) -> NdBSpline[np.complex128]: ...
@overload
def make_ndbspl(
    points: _ToKnots,
    values: onp.ToComplexND,
    k: _ToDegrees = 3,
    *,
    solver: _SolverFunc[npc.number] | None = None,
    **solver_args: object,
) -> NdBSpline[Any]: ...
