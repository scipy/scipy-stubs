from _typeshed import Unused
from collections.abc import Callable
from typing import Any, Concatenate, Literal, Protocol, TypeVar, overload, type_check_only
from typing_extensions import deprecated

import numpy as np
import optype.numpy as onp

from ._minimize import OptimizeResult as _MinimizeResult
from ._optimize import OptimizeResult as _OptimizeResult
from ._typing import MinimizerKwargs, MinimizerKwargsJac

__all__ = ["basinhopping"]

###

type _Float = float | np.float64
type _Float1D = onp.Array1D[np.float64]

# workaround for https://github.com/python/mypy/issues/22723
type _Fun1D[RT] = Callable[Concatenate[_Float1D, ...], RT] | Callable[[_Float1D], RT]
type _CallbackFun[FloatT: onp.ToFloat | onp.ToFloatND] = Callable[[_Float1D, FloatT, bool], Unused]

_FT_contra = TypeVar("_FT_contra", bound=onp.ToFloat | onp.ToFloatND, contravariant=True)

@type_check_only
class _AcceptTestFun(Protocol[_FT_contra]):
    def __call__(
        self, /, *, f_new: _FT_contra, x_new: _Float1D, f_old: _FT_contra, x_old: _Float1D
    ) -> onp.ToBool | Literal["force accept"]: ...

@type_check_only
class _BasinhoppingResult(_OptimizeResult):
    minimization_failures: int
    lowest_optimization_result: _MinimizeResult

    x: _Float1D
    fun: _Float

    message: list[str]
    nit: int
    success: bool

    nfev: int  # might not exist
    njev: int  # might not exist
    nhev: int  # might not exist

###

@overload
def basinhopping(
    func: _Fun1D[onp.ToFloat | onp.ToFloat1D],
    x0: onp.ToFloat | onp.ToFloat1D,
    niter: onp.ToJustInt = 100,
    T: onp.ToFloat = 1.0,
    stepsize: onp.ToFloat = 0.5,
    minimizer_kwargs: MinimizerKwargs | dict[str, Any] | None = None,
    take_step: Callable[[_Float1D], onp.ToFloat | onp.ToFloat1D] | None = None,
    accept_test: _AcceptTestFun[float] | _AcceptTestFun[np.float64] | None = None,
    callback: _CallbackFun[float] | _CallbackFun[np.float64] | None = None,
    interval: onp.ToJustInt = 50,
    disp: bool = False,
    niter_success: onp.ToJustInt | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    target_accept_rate: onp.ToFloat = 0.5,
    stepwise_factor: onp.ToFloat = 0.9,
) -> _BasinhoppingResult: ...
@overload  # minimizer_kwargs={"jac": True, ...}
def basinhopping(
    func: _Fun1D[tuple[onp.ToFloat | onp.ToFloat1D, onp.ToFloat1D]],
    x0: onp.ToFloat | onp.ToFloat1D,
    niter: onp.ToJustInt = 100,
    T: onp.ToFloat = 1.0,
    stepsize: onp.ToFloat = 0.5,
    *,
    minimizer_kwargs: MinimizerKwargsJac | dict[str, Any],
    take_step: Callable[[_Float1D], onp.ToFloat | onp.ToFloat1D] | None = None,
    accept_test: _AcceptTestFun[float] | _AcceptTestFun[np.float64] | None = None,
    callback: _CallbackFun[float] | _CallbackFun[np.float64] | None = None,
    interval: onp.ToJustInt = 50,
    disp: bool = False,
    niter_success: onp.ToJustInt | None = None,
    rng: onp.random.ToRNG | None = None,
    target_accept_rate: onp.ToFloat = 0.5,
    stepwise_factor: onp.ToFloat = 0.9,
) -> _BasinhoppingResult: ...
@overload  # seed=<given>
@deprecated("The `seed` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def basinhopping(
    func: _Fun1D[onp.ToFloat | onp.ToFloat1D | tuple[onp.ToFloat | onp.ToFloat1D, onp.ToFloat1D]],
    x0: onp.ToFloat | onp.ToFloat1D,
    niter: onp.ToJustInt = 100,
    T: onp.ToFloat = 1.0,
    stepsize: onp.ToFloat = 0.5,
    minimizer_kwargs: MinimizerKwargs | MinimizerKwargsJac | dict[str, Any] | None = None,
    take_step: Callable[[_Float1D], onp.ToFloat | onp.ToFloat1D] | None = None,
    accept_test: _AcceptTestFun[float] | _AcceptTestFun[np.float64] | None = None,
    callback: _CallbackFun[float] | _CallbackFun[np.float64] | None = None,
    interval: onp.ToJustInt = 50,
    disp: bool = False,
    niter_success: onp.ToJustInt | None = None,
    *,
    seed: onp.random.ToRNG | None,
    target_accept_rate: onp.ToFloat = 0.5,
    stepwise_factor: onp.ToFloat = 0.9,
) -> _BasinhoppingResult: ...
