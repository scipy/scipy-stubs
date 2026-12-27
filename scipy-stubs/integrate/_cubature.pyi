__all__ = ["cubature"]

import dataclasses
from collections.abc import Callable, Iterable, Sequence
from types import ModuleType
from typing import Any, Concatenate, Generic, Literal, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp

from scipy._typing import XPArray

###

type _Rule = Literal["gk21", "gk15", "gauss-kronrod", "genz-malik"]
type _Status = Literal["converged", "not_converged"]

_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, *tuple[int, ...]], default=tuple[Any, ...], covariant=True)

###

@dataclasses.dataclass
class CubatureRegion(Generic[_ShapeT_co]):
    estimate: onp.ArrayND[np.float64, _ShapeT_co] | Any
    error: onp.ArrayND[np.float64, _ShapeT_co] | Any
    a: onp.Array1D[np.float64]
    b: onp.Array1D[np.float64]
    _xp: ModuleType

    def __lt__(self, other: CubatureRegion, /) -> bool: ...

@dataclasses.dataclass
class CubatureResult(Generic[_ShapeT_co]):
    estimate: onp.ArrayND[np.float64, _ShapeT_co] | Any
    error: onp.ArrayND[np.float64, _ShapeT_co] | Any
    status: _Status
    regions: list[CubatureRegion[_ShapeT_co]]
    subdivisions: int
    atol: float
    rtol: float

@type_check_only
@dataclasses.dataclass
class _CubatureRegionXP[ArrayT: XPArray]:
    estimate: ArrayT
    error: ArrayT
    a: ArrayT
    b: ArrayT
    _xp: ModuleType

    def __lt__(self, other: _CubatureRegionXP[Any], /) -> bool: ...

@type_check_only
@dataclasses.dataclass
class _CubatureResultXP[ArrayT: XPArray]:
    estimate: ArrayT
    error: ArrayT
    status: _Status
    regions: list[_CubatureRegionXP[ArrayT]]
    subdivisions: int
    atol: float
    rtol: float

@overload  # array API
def cubature[ArrayT: XPArray, VT, RT](
    f: Callable[Concatenate[Any, ...], XPArray] | Callable[[Any], XPArray],
    a: ArrayT,
    b: XPArray,
    *,
    rule: _Rule = "gk21",
    rtol: float = 1e-8,
    atol: float = 0,
    max_subdivisions: int | None = 10_000,
    args: tuple[object, ...] = (),
    workers: int | Callable[[Callable[[VT], RT], Iterable[VT]], Iterable[RT]] = 1,
    points: Sequence[onp.ToFloat1D | XPArray] | None = None,
) -> _CubatureResultXP[ArrayT]: ...
@overload
def cubature[VT, RT](
    f: (
        # workaround for https://github.com/python/mypy/issues/22723
        Callable[Concatenate[onp.Array2D[np.float64], ...], onp.ToFloat | onp.ToFloatND]
        | Callable[[onp.Array2D[np.float64]], onp.ToFloat | onp.ToFloatND]
    ),
    a: onp.ToFloat1D,
    b: onp.ToFloat1D,
    *,
    rule: _Rule = "gk21",
    rtol: float = 1e-8,
    atol: float = 0,
    max_subdivisions: int | None = 10_000,
    args: tuple[object, ...] = (),
    workers: int | Callable[[Callable[[VT], RT], Iterable[VT]], Iterable[RT]] = 1,
    points: Sequence[onp.ToFloat1D] | None = None,
) -> CubatureResult: ...
