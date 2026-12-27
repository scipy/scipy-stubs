from _typeshed import Unused
from collections.abc import Callable
from typing import Any, Concatenate, Final, Literal, Self, overload, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp

from ._minimize import _ToBounds
from scipy.sparse.linalg import LinearOperator

__all__ = ["LbfgsInvHessProduct", "fmin_l_bfgs_b"]

# workaround for https://github.com/python/mypy/issues/22723
type _Fn[T] = Callable[Concatenate[onp.Array1D[np.float64], ...], T] | Callable[[onp.Array1D[np.float64]], T]

type _FMinResult = tuple[onp.Array1D[np.float64], float, _InfoDict]

type _ToFloatOr1D = onp.ToFloat | onp.ToFloat1D
type _ToFloatAnd1D = tuple[_ToFloatOr1D, onp.ToFloat1D]

@type_check_only
class _InfoDict(TypedDict, closed=True):
    grad: onp.Array1D[np.float64]
    task: str  # undocumented
    funcalls: int
    nit: int
    warnflag: Literal[0, 1, 2]

###

status_messages: Final[dict[int, str]] = ...
task_messages: Final[dict[int, str]] = ...

class LbfgsInvHessProduct(LinearOperator[np.float64, tuple[int, int]]):
    sk: Final[onp.Array2D[np.float64]]
    yk: Final[onp.Array2D[np.float64]]
    n_corrs: Final[int]
    rho: Final[onp.Array1D[np.float64]]

    def __new__(cls, /, sk: onp.ToFloat2D, yk: onp.ToFloat2D) -> Self: ...
    def __init__(self, /, sk: onp.ToFloat2D, yk: onp.ToFloat2D) -> None: ...

    #
    def todense(self, /) -> onp.Array2D[np.float64]: ...

@overload  # no fprime, no approx_grad
def fmin_l_bfgs_b(
    func: _Fn[_ToFloatAnd1D],
    x0: _ToFloatOr1D,
    fprime: None = None,
    args: tuple[object, ...] | list[Any] = (),
    approx_grad: onp.ToFalse = 0,
    bounds: _ToBounds | None = None,
    m: int = 10,
    factr: float = 1e7,
    pgtol: float = 1e-5,
    epsilon: float = 1e-8,
    # *,
    maxfun: int = 15_000,
    maxiter: int = 15_000,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
    maxls: int = 20,
) -> _FMinResult: ...
@overload  # fprime, no approx_grad
def fmin_l_bfgs_b(
    func: _Fn[_ToFloatOr1D],
    x0: _ToFloatOr1D,
    fprime: _Fn[onp.ToFloat1D],
    args: tuple[object, ...] | list[Any] = (),
    approx_grad: onp.ToFalse = 0,
    bounds: _ToBounds | None = None,
    m: int = 10,
    factr: float = 1e7,
    pgtol: float = 1e-5,
    epsilon: float = 1e-8,
    # *,
    maxfun: int = 15_000,
    maxiter: int = 15_000,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
    maxls: int = 20,
) -> _FMinResult: ...
@overload  # no fprime, approx_grad (keyword)
def fmin_l_bfgs_b(
    func: _Fn[_ToFloatOr1D] | _Fn[_ToFloatAnd1D],
    x0: _ToFloatOr1D,
    fprime: None = None,
    args: tuple[object, ...] | list[Any] = (),
    *,
    approx_grad: onp.ToBool,
    bounds: _ToBounds | None = None,
    m: int = 10,
    factr: float = 1e7,
    pgtol: float = 1e-5,
    epsilon: float = 1e-8,
    maxfun: int = 15_000,
    maxiter: int = 15_000,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
    maxls: int = 20,
) -> _FMinResult: ...
