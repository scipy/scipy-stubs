from _typeshed import Unused
from collections.abc import Callable
from typing import Any, Concatenate, Generic, Literal, overload
from typing_extensions import TypeVar, deprecated

import numpy as np
import optype.numpy as onp

from ._constraints import Bounds
from ._typing import MinimizerKwargs, MinimizerKwargsJac
from scipy.optimize import OptimizeResult as _OptimizeResult

__all__ = ["dual_annealing"]

###

_FunT_co = TypeVar("_FunT_co", bound=onp.ToFloat, default=float, covariant=True)

# workaround for https://github.com/python/mypy/issues/22723
type _Fun1D[RT] = Callable[Concatenate[onp.Array1D[np.float64], ...], RT] | Callable[[onp.Array1D[np.float64]], RT]
type _ToBounds = Bounds | tuple[onp.ToFloat1D, onp.ToFloat1D] | onp.ToFloat2D
type _CallbackFun[FloatT: float | np.float64] = Callable[[onp.Array1D[np.float64], FloatT, Literal[0, 1, 2]], Unused]

###

class OptimizeResult(_OptimizeResult, Generic[_FunT_co]):
    success: bool
    status: int
    x: onp.Array1D[np.float64]
    fun: _FunT_co
    nit: int
    nfev: int
    njev: int
    nhev: int
    message: list[str]

@overload
def dual_annealing[FunT: onp.ToFloat](
    func: _Fun1D[FunT],
    bounds: _ToBounds,
    args: tuple[object, ...] = (),
    maxiter: onp.ToJustInt = 1_000,
    minimizer_kwargs: MinimizerKwargs | dict[str, Any] | None = None,
    initial_temp: onp.ToFloat = 5_230.0,
    restart_temp_ratio: onp.ToFloat = 2e-5,
    visit: onp.ToFloat = 2.62,
    accept: onp.ToFloat = -5.0,
    maxfun: onp.ToFloat = 10_000_000.0,
    rng: onp.random.ToRNG | None = None,
    no_local_search: bool = False,
    callback: _CallbackFun[float] | _CallbackFun[np.float64] | None = None,
    x0: onp.ToFloat1D | None = None,
) -> OptimizeResult[FunT]: ...
@overload  # minimizer_kwargs={"jac": True, ...}
def dual_annealing[FunT: onp.ToFloat](
    func: _Fun1D[tuple[FunT, onp.ToFloat1D]],
    bounds: _ToBounds,
    args: tuple[object, ...] = (),
    maxiter: onp.ToJustInt = 1_000,
    *,
    minimizer_kwargs: MinimizerKwargsJac | dict[str, Any],
    initial_temp: onp.ToFloat = 5_230.0,
    restart_temp_ratio: onp.ToFloat = 2e-5,
    visit: onp.ToFloat = 2.62,
    accept: onp.ToFloat = -5.0,
    maxfun: onp.ToFloat = 10_000_000.0,
    rng: onp.random.ToRNG | None = None,
    no_local_search: bool = False,
    callback: _CallbackFun[float] | _CallbackFun[np.float64] | None = None,
    x0: onp.ToFloat1D | None = None,
) -> OptimizeResult[FunT]: ...
@overload  # seed=<given>
@deprecated("The `seed` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def dual_annealing[FunT: onp.ToFloat](
    func: _Fun1D[FunT | tuple[FunT, onp.ToFloat1D]],
    bounds: _ToBounds,
    args: tuple[object, ...] = (),
    maxiter: onp.ToJustInt = 1_000,
    minimizer_kwargs: MinimizerKwargs | MinimizerKwargsJac | dict[str, Any] | None = None,
    initial_temp: onp.ToFloat = 5_230.0,
    restart_temp_ratio: onp.ToFloat = 2e-5,
    visit: onp.ToFloat = 2.62,
    accept: onp.ToFloat = -5.0,
    maxfun: onp.ToFloat = 10_000_000.0,
    *,
    seed: onp.random.ToRNG | None,
    no_local_search: bool = False,
    callback: _CallbackFun[float] | _CallbackFun[np.float64] | None = None,
    x0: onp.ToFloat1D | None = None,
) -> OptimizeResult[FunT]: ...
