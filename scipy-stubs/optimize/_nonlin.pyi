import types
from _typeshed import Unused
from collections.abc import Callable
from typing import Any, Final, Generic, Literal, Protocol, TypedDict, Unpack, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = [
    "BroydenFirst",
    "InverseJacobian",
    "KrylovJacobian",
    "NoConvergence",
    "anderson",
    "broyden1",
    "broyden2",
    "diagbroyden",
    "excitingmixing",
    "linearmixing",
    "newton_krylov",
]

###

type _Floating = np.float32 | np.float64
type _Inexact = _Floating | np.complex64 | np.complex128
type _Inexact1D = onp.Array1D[_Inexact]
type _InexactND = onp.ArrayND[_Inexact]

type _JacobianMethod = Literal["anderson", "krylov", "broyden1", "broyden2", "diagbroyden", "excitingmixing", "linearmixing"]
type _KrylovSolver = Callable[..., tuple[_InexactND, int]]
type _KrylovMethod = Literal["lgmres", "gmres", "bicgstab", "cgs", "minres", "tfqmr"] | _KrylovSolver
type _ReductionMethod = Literal["restart", "simple", "svd"] | tuple[Literal["svd"], int]
type _LineSearch = Literal["armijo", "wolfe"]

type _ToFloat0D = onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]
type _TolNorm = (
    Callable[[onp.Array1D[np.float64]], _ToFloat0D]
    | Callable[[onp.Array1D[np.float32]], _ToFloat0D]
    | Callable[[onp.Array1D[np.complex128]], _ToFloat0D]
    | Callable[[onp.Array1D[np.complex64]], _ToFloat0D]
)  # fmt: skip

type _Callback = (
    Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], Unused]
    | Callable[[onp.Array1D[np.float32], onp.Array1D[np.float32]], Unused]
    | Callable[[onp.Array1D[np.complex128], onp.Array1D[np.complex128]], Unused]
    | Callable[[onp.Array1D[np.complex64], onp.Array1D[np.complex64]], Unused]
)  # fmt: skip
type _ResidFunc = (
    Callable[[onp.ArrayND[np.float64, Any]], onp.ToComplex | onp.ToComplexND]
    | Callable[[onp.ArrayND[np.float32, Any]], onp.ToComplex | onp.ToComplexND]
    | Callable[[onp.ArrayND[np.complex128, Any]], onp.ToComplex | onp.ToComplexND]
    | Callable[[onp.ArrayND[np.complex64, Any]], onp.ToComplex | onp.ToComplexND]
)  # fmt: skip

_InexactT_co = TypeVar("_InexactT_co", bound=_Inexact, default=_Inexact, covariant=True)

type _Preconditioner = LinearOperator | InverseJacobian | onp.Array2D[npc.number] | _spbase
type _ArrayOrSparse[ST: _Inexact] = onp.ArrayND[ST] | _spbase[ST]
type _JacobianLike[ST: _Inexact] = (
    Jacobian[ST]
    | type[Jacobian[ST]]
    | _SupportsJacobian[ST]
    | _ArrayOrSparse[ST]
    | Callable[[onp.Array1D[np.float64]], _ArrayOrSparse[ST]]
    | Callable[[onp.Array1D[np.complex128]], _ArrayOrSparse[ST]]
)

@type_check_only
class _SupportsJacobian(Protocol[_InexactT_co]):
    @property
    def shape(self, /) -> tuple[int, int]: ...
    @property
    def dtype(self, /) -> np.dtype[_InexactT_co]: ...
    def solve(self, v: _InexactND, /, tol: float = 0) -> onp.ToComplex2D: ...

@type_check_only
class _JacobianKwargs(TypedDict, Generic[_InexactT_co], total=False):
    solve: Callable[[_InexactND], onp.Array2D[_InexactT_co]] | Callable[[_InexactND, onp.ToFloat], onp.Array2D[_InexactT_co]]
    rsolve: Callable[[_InexactND], onp.Array2D[_InexactT_co]] | Callable[[_InexactND, onp.ToFloat], onp.Array2D[_InexactT_co]]
    matvec: Callable[[_InexactND], onp.Array1D[_InexactT_co]] | Callable[[_InexactND, onp.ToFloat], onp.Array2D[_InexactT_co]]
    rmatvec: Callable[[_InexactND], onp.Array1D[_InexactT_co]] | Callable[[_InexactND, onp.ToFloat], onp.Array1D[_InexactT_co]]
    matmat: Callable[[_InexactND], onp.Array2D[_InexactT_co]]
    update: Callable[[_InexactND, onp.ArrayND[_InexactT_co]], None]
    todense: Callable[[], onp.Array2D[_InexactT_co]]
    shape: tuple[int, int]
    dtype: np.dtype[_InexactT_co]

#
@type_check_only
class _NonlinInfoDict(TypedDict):
    fun: float | np.float64
    nit: int
    status: int
    success: bool
    message: str

###

class NoConvergence(Exception): ...

class TerminationCondition:
    x_tol: Final[float]
    x_rtol: Final[float]
    f_tol: Final[float]
    f_rtol: Final[float]
    iter: Final[int | None]
    norm: Final[Callable[[_InexactND], float | np.float64]]

    f0_norm: float | None
    iteration: int

    def __init__(
        self,
        /,
        f_tol: float | None = None,
        f_rtol: float | None = None,
        x_tol: float | None = None,
        x_rtol: float | None = None,
        iter: int | None = None,
        norm: Callable[[_InexactND], float | np.float64] = ...,
    ) -> None: ...
    def check(self, /, f: _InexactND, x: _InexactND, dx: _InexactND) -> int: ...

class Jacobian(Generic[_InexactT_co]):  # undocumented
    shape: Final[tuple[int, int]]
    dtype: np.dtype[_InexactT_co]
    func: Final[_ResidFunc]

    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...
    def __init__(self, /, **kw: Unpack[_JacobianKwargs[_InexactT_co]]) -> None: ...
    #
    def solve(self, v: _InexactND, /, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    # `x` and `F` are 1-d
    def setup[ST: _Inexact](self: Jacobian[ST], x: _InexactND, F: onp.ArrayND[ST], func: _ResidFunc, /) -> None: ...
    def update[ST: _Inexact](self: Jacobian[ST], x: _InexactND, F: onp.ArrayND[ST], /) -> None: ...  # does nothing
    def aspreconditioner(self, /) -> InverseJacobian: ...

class InverseJacobian(Generic[_InexactT_co]):
    jacobian: Jacobian[_InexactT_co]

    matvec: Callable[[_InexactND], onp.Array1D[_InexactT_co]] | Callable[[_InexactND, onp.ToFloat], onp.Array1D[_InexactT_co]]
    update: Callable[[_InexactND, onp.ArrayND[_InexactT_co]], None]
    setup: Callable[[_InexactND, onp.ArrayND[_InexactT_co], _ResidFunc], None]
    rmatvec: Callable[[_InexactND], onp.Array1D[_InexactT_co]] | Callable[[_InexactND, onp.ToFloat], onp.Array1D[_InexactT_co]]

    @property
    def shape(self, /) -> tuple[int, int]: ...
    @property
    def dtype(self, /) -> np.dtype[_InexactT_co]: ...

    #
    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...
    def __init__(self, /, jacobian: Jacobian[_InexactT_co]) -> None: ...

class GenericBroyden(Jacobian[_InexactT_co], Generic[_InexactT_co]):
    alpha: Final[float | None]
    last_x: _Inexact1D
    last_f: float

    @override
    def setup(self, x0: _InexactND, f0: _InexactND, func: _ResidFunc, /) -> None: ...
    @override
    def update(self, /, x: _InexactND, f: _InexactND) -> None: ...

class LowRankMatrix(Generic[_InexactT_co]):
    dtype: np.dtype[_InexactT_co]
    alpha: Final[float]
    n: Final[int]
    cs: Final[list[_InexactND]]
    ds: Final[list[_InexactND]]
    collapsed: _InexactND | None

    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...
    def __init__(self, /, alpha: float, n: int, dtype: np.dtype[_InexactT_co]) -> None: ...
    def __array__(self, /, dtype: None = None, copy: None = None) -> onp.Array2D[_InexactT_co]: ...
    def solve(self, /, v: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def rsolve(self, /, v: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def matvec(self, /, v: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def rmatvec(self, /, v: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def append(self, /, c: _InexactND, d: _InexactND) -> None: ...
    def collapse(self, /) -> None: ...
    def restart_reduce(self, /, rank: int) -> None: ...
    def simple_reduce(self, /, rank: int) -> None: ...
    def svd_reduce(self, /, max_rank: int, to_retain: int | None = None) -> None: ...

class BroydenFirst(GenericBroyden[_InexactT_co], Generic[_InexactT_co]):
    max_rank: Final[float]
    Gm: LowRankMatrix[_InexactT_co] | None

    def __init__(
        self, /, alpha: float | None = None, reduction_method: _ReductionMethod = "restart", max_rank: int | None = None
    ) -> None: ...
    @override
    def setup(self, /, x: _InexactND, F: _InexactND, func: _ResidFunc) -> None: ...
    @override
    def solve(self, /, f: _InexactND, tol: float = 0) -> onp.ArrayND[_InexactT_co]: ...
    def rsolve(self, /, f: _InexactND, tol: float = 0) -> onp.ArrayND[_InexactT_co]: ...
    def matvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def rmatvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def todense(self, /) -> onp.Array2D[_InexactT_co]: ...

class BroydenSecond(BroydenFirst[_InexactT_co], Generic[_InexactT_co]): ...

class Anderson(GenericBroyden[_InexactT_co], Generic[_InexactT_co]):
    w0: Final[float]
    M: Final[float]
    dx: list[onp.Array1D[_InexactT_co]]
    df: list[onp.Array1D[_InexactT_co]]
    gamma: onp.ArrayND[_InexactT_co] | None

    def __init__(self, /, alpha: float | None = None, w0: float = 0.01, M: float = 5) -> None: ...
    @override
    def solve(self, /, f: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def matvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...

class DiagBroyden(GenericBroyden[_InexactT_co], Generic[_InexactT_co]):
    d: onp.Array1D[_InexactT_co]

    def __init__(self, /, alpha: float | None = None) -> None: ...
    @override
    def setup(self, /, x: _InexactND, F: _InexactND, func: _ResidFunc) -> None: ...
    @override
    def solve(self, /, f: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def rsolve(self, /, f: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def matvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def rmatvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def todense(self, /) -> onp.Array2D[_InexactT_co]: ...

class LinearMixing(GenericBroyden[_InexactT_co], Generic[_InexactT_co]):
    def __init__(self, /, alpha: float | None = None) -> None: ...
    @override
    def solve(self, /, f: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def rsolve(self, /, f: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def matvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def rmatvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def todense(self, /) -> onp.Array2D[_InexactT_co]: ...

class ExcitingMixing(GenericBroyden[_InexactT_co], Generic[_InexactT_co]):
    alphamax: Final[float]
    beta: onp.Array1D[_InexactT_co] | None

    def __init__(self, /, alpha: float | None = None, alphamax: float = 1.0) -> None: ...
    @override
    def setup(self, /, x: _InexactND, F: _InexactND, func: _ResidFunc) -> None: ...
    @override
    def solve(self, /, f: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def rsolve(self, /, f: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    def matvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def rmatvec(self, /, f: _InexactND) -> onp.Array1D[_InexactT_co]: ...
    def todense(self, /) -> onp.Array2D[_InexactT_co]: ...

class KrylovJacobian(Jacobian[_InexactT_co], Generic[_InexactT_co]):
    rdiff: Final[float]
    method: Final[_KrylovSolver]
    method_kw: Final[dict[str, object]]
    preconditioner: LinearOperator | InverseJacobian | Any | None
    x0: _Inexact1D
    f0: _Inexact1D
    op: LinearOperator

    def __init__(
        self,
        /,
        rdiff: float | None = None,
        method: _KrylovMethod = "lgmres",
        inner_maxiter: int = 20,
        inner_M: _Preconditioner | None = None,
        outer_k: int = 10,
        **kw: object,
    ) -> None: ...
    def matvec(self, /, v: _InexactND) -> onp.Array2D[_InexactT_co]: ...
    @override
    def solve(self, /, rhs: _InexactND, tol: float = 0) -> onp.Array2D[_InexactT_co]: ...
    @override
    def update(self, /, x: _InexactND, f: _InexactND) -> None: ...
    @override
    def setup(self, /, x: _InexactND, f: _InexactND, func: _ResidFunc) -> None: ...

# undocumented
@overload
def asjacobian[ST: _Inexact](J: _JacobianLike[ST]) -> Jacobian[ST]: ...
@overload
def asjacobian(J: _JacobianMethod) -> Jacobian: ...

#
def maxnorm(x: onp.ToComplexND) -> float | np.float64: ...  # undocumented

#
@overload
def nonlin_solve(
    F: _ResidFunc,
    x0: onp.ToComplexND,
    jacobian: _JacobianMethod | _JacobianLike[_Inexact] = "krylov",
    iter: onp.ToInt | None = None,
    verbose: bool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch = "armijo",
    callback: _Callback | None = None,
    full_output: Literal[False] = False,
    raise_exception: bool = True,
) -> _InexactND: ...
@overload
def nonlin_solve(
    F: _ResidFunc,
    x0: onp.ToComplexND,
    jacobian: _JacobianMethod | _JacobianLike[_Inexact] = "krylov",
    iter: onp.ToInt | None = None,
    verbose: bool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch = "armijo",
    callback: _Callback | None = None,
    *,
    full_output: Literal[True],
    raise_exception: bool = True,
) -> tuple[_InexactND, _NonlinInfoDict]: ...

#
def broyden1(
    F: _ResidFunc,
    xin: onp.ToComplex | onp.ToComplexND,
    iter: onp.ToInt | None = None,
    alpha: onp.ToFloat | None = None,
    reduction_method: _ReductionMethod = "restart",
    max_rank: onp.ToInt | None = None,
    verbose: onp.ToBool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch | None = "armijo",
    callback: _Callback | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
def broyden2(
    F: _ResidFunc,
    xin: onp.ToComplex | onp.ToComplexND,
    iter: onp.ToInt | None = None,
    alpha: onp.ToFloat | None = None,
    reduction_method: _ReductionMethod = "restart",
    max_rank: onp.ToInt | None = None,
    verbose: onp.ToBool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch | None = "armijo",
    callback: _Callback | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
def anderson(
    F: _ResidFunc,
    xin: onp.ToComplex | onp.ToComplexND,
    iter: onp.ToInt | None = None,
    alpha: onp.ToFloat | None = None,
    w0: onp.ToFloat = 0.01,
    M: onp.ToInt = 5,
    verbose: onp.ToBool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch | None = "armijo",
    callback: _Callback | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
def linearmixing(
    F: _ResidFunc,
    xin: onp.ToComplex | onp.ToComplexND,
    iter: onp.ToInt | None = None,
    alpha: onp.ToFloat | None = None,
    verbose: onp.ToBool = False,
    maxiter: onp.ToJustInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch | None = "armijo",
    callback: _Callback | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
def diagbroyden(
    F: _ResidFunc,
    xin: onp.ToComplex | onp.ToComplexND,
    iter: onp.ToInt | None = None,
    alpha: onp.ToFloat | None = None,
    verbose: onp.ToBool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch | None = "armijo",
    callback: _Callback | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
def excitingmixing(
    F: _ResidFunc,
    xin: onp.ToComplex | onp.ToComplexND,
    iter: onp.ToInt | None = None,
    alpha: onp.ToFloat | None = None,
    alphamax: onp.ToFloat = 1.0,
    verbose: onp.ToBool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch | None = "armijo",
    callback: _Callback | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
def newton_krylov(
    F: _ResidFunc,
    xin: onp.ToComplex | onp.ToComplexND,
    iter: onp.ToInt | None = None,
    rdiff: onp.ToFloat | None = None,
    method: _KrylovMethod = "lgmres",
    inner_maxiter: onp.ToInt = 20,
    inner_M: _Preconditioner | None = None,
    outer_k: onp.ToInt = 10,
    verbose: onp.ToBool = False,
    maxiter: onp.ToInt | None = None,
    f_tol: onp.ToFloat | None = None,
    f_rtol: onp.ToFloat | None = None,
    x_tol: onp.ToFloat | None = None,
    x_rtol: onp.ToFloat | None = None,
    tol_norm: _TolNorm | None = None,
    line_search: _LineSearch | None = "armijo",
    callback: _Callback | None = None,
    **kw: object,
) -> onp.ArrayND[np.float64 | Any]: ...
