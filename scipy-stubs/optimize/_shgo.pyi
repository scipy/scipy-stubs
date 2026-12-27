from _typeshed import Unused
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Concatenate, Literal, NotRequired, Protocol, Required, TypedDict, overload, type_check_only

import numpy as np
import optype.numpy as onp

from ._constraints import Bounds
from ._optimize import OptimizeResult as _OptimizeResult
from ._typing import Constraints, MinimizerKwargsJacSHGO, MinimizerKwargsSHGO

__all__ = ["shgo"]

###

# workaround for https://github.com/python/mypy/issues/22723
type _Fun1D[RT] = Callable[Concatenate[onp.Array1D[np.float64], ...], RT] | Callable[[onp.Array1D[np.float64]], RT]

type _ToBounds = Sequence[tuple[onp.ToFloat | None, onp.ToFloat | None]] | onp.ToFloat2D | Bounds
type _SamplingMethod = Callable[[int, int], onp.ToFloat2D] | Literal["simplicial", "halton", "sobol"]

@type_check_only
class _SHGOOptionsBase(TypedDict, total=False):
    f_min: float
    f_tol: float
    maxiter: int
    maxfev: int
    maxev: int
    maxtime: float
    minhgrd: int
    symmetry: Sequence[int] | bool
    hess: _Fun1D[onp.ToFloat | onp.ToFloat2D]
    hessp: (
        Callable[Concatenate[onp.Array1D[np.float64], onp.Array1D[np.float64], ...], onp.ToFloat1D]
        # workaround for https://github.com/python/mypy/issues/22723
        | Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], onp.ToFloat1D]
    )
    minimize_every_iter: bool
    local_iter: int
    infty_constraints: bool
    disp: bool

@type_check_only
class _SHGOOptions(_SHGOOptionsBase):
    jac: NotRequired[_Fun1D[onp.ToFloat | onp.ToFloat1D] | bool]  # gradient

@type_check_only
class _SHGOOptionsJac(_SHGOOptionsBase):
    jac: Required[Literal[True]]

@type_check_only
class _DoesMap(Protocol):
    def __call__[VT, RT](self, func: Callable[[VT], RT], iterable: Iterable[VT], /) -> Iterable[RT]: ...

###

class OptimizeResult(_OptimizeResult):
    x: onp.Array1D[np.float64]
    xl: onp.Array2D[np.float64]
    fun: np.float64
    funl: onp.Array1D[np.float64]
    success: bool
    message: str
    nfev: int
    nlfev: int
    nljev: int  # undocumented
    nlhev: int  # undocumented
    nit: int

@overload
def shgo(
    func: _Fun1D[onp.ToFloat | onp.ToFloat1D],
    bounds: _ToBounds,
    args: tuple[object, ...] = (),
    constraints: Constraints | None = None,
    n: onp.ToJustInt | None = 100,
    iters: onp.ToJustInt | None = 1,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
    minimizer_kwargs: MinimizerKwargsSHGO | dict[str, Any] | None = None,
    options: _SHGOOptions | dict[str, Any] | None = None,
    sampling_method: _SamplingMethod = "simplicial",
    *,
    workers: int | _DoesMap = 1,
) -> OptimizeResult: ...
@overload  # minimizer_kwargs={"jac": True, ...}
def shgo(
    func: _Fun1D[tuple[onp.ToFloat | onp.ToFloat1D, onp.ToFloat1D]],
    bounds: _ToBounds,
    args: tuple[object, ...] = (),
    constraints: Constraints | None = None,
    n: onp.ToJustInt | None = 100,
    iters: onp.ToJustInt | None = 1,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
    *,
    minimizer_kwargs: MinimizerKwargsJacSHGO | dict[str, Any],
    options: _SHGOOptions | dict[str, Any] | None = None,
    sampling_method: _SamplingMethod = "simplicial",
    workers: int | _DoesMap = 1,
) -> OptimizeResult: ...
@overload  # options={"jac": True, ...}
def shgo(
    func: _Fun1D[tuple[onp.ToFloat | onp.ToFloat1D, onp.ToFloat1D]],
    bounds: _ToBounds,
    args: tuple[object, ...] = (),
    constraints: Constraints | None = None,
    n: onp.ToJustInt | None = 100,
    iters: onp.ToJustInt | None = 1,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
    minimizer_kwargs: MinimizerKwargsSHGO | dict[str, Any] | None = None,
    *,
    options: _SHGOOptionsJac | dict[str, Any],
    sampling_method: _SamplingMethod = "simplicial",
    workers: int | _DoesMap = 1,
) -> OptimizeResult: ...
