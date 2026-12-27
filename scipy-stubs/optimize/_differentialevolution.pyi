from _typeshed import Unused
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Concatenate, Generic, Literal, Protocol, overload, type_check_only
from typing_extensions import TypeVar, deprecated

import numpy as np
import optype.numpy as onp

from ._constraints import Bounds, LinearConstraint, NonlinearConstraint
from ._optimize import OptimizeResult as _OptimizeResult

__all__ = ["differential_evolution"]

###

_JacT_co = TypeVar("_JacT_co", default=onp.Array1D[np.float64] | list[onp.Array2D[np.float64]] | None, covariant=True)

###

type _StrategyName = Literal[
    "best1bin",
    "best1exp",
    "best2exp",
    "best2bin",
    "rand1bin",
    "rand1exp",
    "rand2bin",
    "rand2exp",
    "randtobest1bin",
    "randtobest1exp",
    "currenttobest1bin",
    "currenttobest1exp",
]

# workaround for https://github.com/python/mypy/issues/22723
type _Fun = (
    Callable[Concatenate[onp.ArrayND[np.float64], ...], onp.ToFloat | onp.ToFloat1D]
    | Callable[[onp.ArrayND[np.float64]], onp.ToFloat | onp.ToFloat1D]
)
type _Callback = (
    _CallbackResult
    | Callable[[OptimizeResult], Unused]
    | Callable[[onp.Array1D[np.float64], float], Unused]
    | Callable[[onp.Array1D[np.float64], np.float64], Unused]
)
type _Strategy = (
    _StrategyFun[np.random.Generator]
    | _StrategyFun[np.random.RandomState]
    | Callable[[int, onp.Array2D[np.float64], np.random.Generator], onp.ToFloat1D]
)

@type_check_only
class _CallbackResult(Protocol):
    def __call__(self, /, *, intermediate_result: OptimizeResult) -> Unused: ...

@type_check_only
class _StrategyFun[RNGT: np.random.Generator | np.random.RandomState](Protocol):
    def __call__(self, candidate: int, population: onp.Array2D[np.float64], /, *, rng: RNGT) -> onp.ToFloat1D: ...

@type_check_only
class _DoesMap(Protocol):
    def __call__[VT, RT](self, func: Callable[[VT], RT], iterable: Iterable[VT], /) -> Iterable[RT]: ...

###

class OptimizeResult(_OptimizeResult, Generic[_JacT_co]):
    x: onp.Array1D[np.float64]
    fun: float | np.float64
    population: onp.Array2D[np.float64]
    population_energies: onp.Array1D[np.float64]
    jac: _JacT_co  # only set when the polish step improved the result

    success: bool
    message: str
    nit: int
    nfev: int

    # requires `constraints`
    constr: list[onp.Array1D[np.float64]]
    constr_violation: np.float64
    maxcv: np.float64

@overload  # constraints=() (default)
def differential_evolution(
    func: _Fun,
    bounds: onp.ToFloat2D | Bounds,
    args: tuple[object, ...] = (),
    strategy: _StrategyName | _Strategy = "best1bin",
    maxiter: onp.ToJustInt = 1000,
    popsize: onp.ToJustInt = 15,
    tol: onp.ToFloat = 0.01,
    mutation: onp.ToFloat | tuple[onp.ToFloat, onp.ToFloat] = (0.5, 1),
    recombination: onp.ToFloat = 0.7,
    rng: onp.random.ToRNG | None = None,
    callback: _Callback | None = None,
    disp: bool = False,
    polish: bool | Callable[..., _OptimizeResult] = True,
    init: onp.ToFloat2D | Literal["sobol", "halton", "random", "latinhypercube"] = "latinhypercube",
    atol: onp.ToFloat = 0,
    updating: Literal["immediate", "deferred"] = "immediate",
    workers: int | _DoesMap = 1,
    constraints: tuple[()] = (),
    x0: onp.ToFloat1D | None = None,
    *,
    integrality: onp.ToBool | onp.ToInt1D | None = None,
    vectorized: bool = False,
) -> OptimizeResult[onp.Array1D[np.float64] | None]: ...
@overload  # constraints=<given>
def differential_evolution(
    func: _Fun,
    bounds: onp.ToFloat2D | Bounds,
    args: tuple[object, ...] = (),
    strategy: _StrategyName | _Strategy = "best1bin",
    maxiter: onp.ToJustInt = 1000,
    popsize: onp.ToJustInt = 15,
    tol: onp.ToFloat = 0.01,
    mutation: onp.ToFloat | tuple[onp.ToFloat, onp.ToFloat] = (0.5, 1),
    recombination: onp.ToFloat = 0.7,
    rng: onp.random.ToRNG | None = None,
    callback: _Callback | None = None,
    disp: bool = False,
    polish: bool | Callable[..., _OptimizeResult] = True,
    init: onp.ToFloat2D | Literal["sobol", "halton", "random", "latinhypercube"] = "latinhypercube",
    atol: onp.ToFloat = 0,
    updating: Literal["immediate", "deferred"] = "immediate",
    workers: int | _DoesMap = 1,
    *,
    constraints: NonlinearConstraint | LinearConstraint | Bounds,
    x0: onp.ToFloat1D | None = None,
    integrality: onp.ToBool | onp.ToInt1D | None = None,
    vectorized: bool = False,
) -> OptimizeResult[list[onp.Array2D[np.float64]] | None]: ...
@overload  # constraints=[...]
def differential_evolution(
    func: _Fun,
    bounds: onp.ToFloat2D | Bounds,
    args: tuple[object, ...] = (),
    strategy: _StrategyName | _Strategy = "best1bin",
    maxiter: onp.ToJustInt = 1000,
    popsize: onp.ToJustInt = 15,
    tol: onp.ToFloat = 0.01,
    mutation: onp.ToFloat | tuple[onp.ToFloat, onp.ToFloat] = (0.5, 1),
    recombination: onp.ToFloat = 0.7,
    rng: onp.random.ToRNG | None = None,
    callback: _Callback | None = None,
    disp: bool = False,
    polish: bool | Callable[..., _OptimizeResult] = True,
    init: onp.ToFloat2D | Literal["sobol", "halton", "random", "latinhypercube"] = "latinhypercube",
    atol: onp.ToFloat = 0,
    updating: Literal["immediate", "deferred"] = "immediate",
    workers: int | _DoesMap = 1,
    *,
    constraints: Sequence[NonlinearConstraint | LinearConstraint | Bounds],
    x0: onp.ToFloat1D | None = None,
    integrality: onp.ToBool | onp.ToInt1D | None = None,
    vectorized: bool = False,
) -> OptimizeResult: ...
@overload  # seed=<given>
@deprecated("The `seed` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def differential_evolution(
    func: _Fun,
    bounds: onp.ToFloat2D | Bounds,
    args: tuple[object, ...] = (),
    strategy: _StrategyName | _Strategy = "best1bin",
    maxiter: onp.ToJustInt = 1000,
    popsize: onp.ToJustInt = 15,
    tol: onp.ToFloat = 0.01,
    mutation: onp.ToFloat | tuple[onp.ToFloat, onp.ToFloat] = (0.5, 1),
    recombination: onp.ToFloat = 0.7,
    *,
    seed: onp.random.ToRNG | None,
    callback: _Callback | None = None,
    disp: bool = False,
    polish: bool | Callable[..., _OptimizeResult] = True,
    init: onp.ToFloat2D | Literal["sobol", "halton", "random", "latinhypercube"] = "latinhypercube",
    atol: onp.ToFloat = 0,
    updating: Literal["immediate", "deferred"] = "immediate",
    workers: int | _DoesMap = 1,
    constraints: NonlinearConstraint | LinearConstraint | Bounds | Sequence[NonlinearConstraint | LinearConstraint | Bounds] = (),
    x0: onp.ToFloat1D | None = None,
    integrality: onp.ToBool | onp.ToInt1D | None = None,
    vectorized: bool = False,
) -> OptimizeResult[Any]: ...
