import builtins
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Concatenate, Final, Generic, Literal, LiteralString, Never, Protocol, TypedDict, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from numpy_typing_compat import ABCPolyBase

from ._constraints import Bounds, standardize_bounds as standardize_bounds
from ._hessian_update_strategy import HessianUpdateStrategy
from ._optimize import OptimizeResult as _OptimizeResult, _DoesMap
from ._typing import Constraint, Constraints, MethodMimimize, MethodMinimizeScalar
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["minimize", "minimize_scalar"]

###

type _Floating = float | npc.floating
type _Float1D = onp.Array1D[np.float64]
type _Float2D = onp.Array2D[np.float64]

# NOTE: `ABCPolyBase` is required to work around https://github.com/scipy/scipy-stubs/issues/465
type _Fun0D[RT] = Callable[Concatenate[float, ...], RT] | Callable[Concatenate[np.float64, ...], RT] | ABCPolyBase
# workaround for https://github.com/python/mypy/issues/22723
type _Fun1D[RT] = Callable[Concatenate[_Float1D, ...], RT] | Callable[[_Float1D], RT]
# workaround for https://github.com/python/mypy/issues/22723
type _Fun1Dp[RT] = Callable[Concatenate[_Float1D, _Float1D, ...], RT] | Callable[[_Float1D, _Float1D], RT]

type _ToFloatOrArray = onp.ToFloat | onp.ArrayND[npc.floating | npc.integer]
type _ToJac[T] = tuple[T | _ArrayOf[T], *tuple[onp.ToFloat | onp.ToFloat1D, ...]]
type _ToFloat0D = onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]

type _RealND = onp.CanArrayND[npc.floating | npc.integer | np.bool]
type _ToBounds = Iterable[Iterable[onp.ToFloat | None] | _RealND] | _RealND | Bounds
type _FDMethod = Literal["2-point", "3-point", "cs"]
type _ToHess = (
    _Fun1D[onp.ToFloat | onp.ToFloat2D | _spbase[Any, tuple[int, int]] | LinearOperator[Any, tuple[int, int]]]
    | _FDMethod
    | HessianUpdateStrategy
)

type _MethodCobyla = Literal["COBYLA", "cobyla"]
type _MethodF64 = Literal["Nelder-Mead", "nelder-mead", "COBYQA", "cobyqa"]

type _Ignored = object

_MinimizeScalarResultT_co = TypeVar("_MinimizeScalarResultT_co", bound=_OptimizeResult[Any], covariant=True)
_FunT_co = TypeVar("_FunT_co", bound=onp.ToFloat, default=float, covariant=True)

@type_check_only
class _HasType[T](Protocol):
    @property
    def type(self, /) -> builtins.type[T]: ...

@type_check_only
class _ArrayOf[T](Protocol):
    def __len__(self, /) -> int: ...
    @property
    def dtype(self, /) -> _HasType[T]: ...

@type_check_only
class _CallbackResult(Protocol):
    def __call__(self, /, *, intermediate_result: OptimizeResult[Any]) -> object: ...

@type_check_only
class _CallbackVector(Protocol):
    def __call__(self, xk: _Float1D, /) -> object: ...

@type_check_only
class _CallbackVectorState(Protocol):
    def __call__(self, xk: _Float1D, state: OptimizeResult[Any], /) -> object: ...

@type_check_only
class _MinimizeMethodFun[ResultT: _OptimizeResult[Any]](Protocol):
    def __call__(
        self, fun: Callable[Concatenate[_Float1D, ...], float], x0: _Float1D, /, *, args: tuple[Any, ...]
    ) -> ResultT: ...

@type_check_only
class _MinimizeScalarMethodFun(Protocol[_MinimizeScalarResultT_co]):
    def __call__(
        self, fun: Callable[Concatenate[float, ...], float], /, *, args: tuple[Any, ...], bracket: Any, bounds: Any
    ) -> _MinimizeScalarResultT_co: ...

@type_check_only
class _MinimizeOptions(TypedDict, total=False):
    # Nelder-Mead, Powell, CG, BFGS, Newton-CG
    return_all: bool
    # Nelder-Mead, Powell, CG, BFGS, L-BFGS-B, Newton-CG, TNC, COBYLA, COBYQA, SLSQP, trust-constr
    disp: bool | Literal[0, 1, 2, 3]
    # Nelder-Mead, Powell, CG, BFGS, L-BFGS-B, Newton-CG, COBYLA, SLSQP, trust-constr
    maxiter: int | None
    # Nelder-Mead, Powell, COBYQA
    maxfev: int | None
    # TNC
    maxCGit: int
    offset: _Floating | _Float1D | None
    stepmx: _Floating
    accuracy: _Floating
    minfev: _Floating
    rescale: _Floating
    # L-BFGS-B, TNC
    maxfun: int | None
    # L-BFGS-B
    maxcor: int
    iprint: int
    maxls: int
    # Nelder-Mead
    initial_simplex: onp.ToFloatND | None
    adaptive: bool
    xatol: _Floating
    fatol: _Floating
    # CG, BFGS, L-BFGS-B, dogleg, trust-ncg, trust-exact, TNC, trust-constr
    gtol: _Floating
    # Powell, Newton-CG, TNC, trust-constr
    xtol: _Floating
    # Powell, L-BFGS-B, TNC, SLSQP
    ftol: _Floating
    # BFGS
    xrtol: _Floating
    hess_inv0: onp.ArrayND[npc.floating] | None
    # COBYLA
    tol: _Floating
    catol: _Floating
    rhobeg: _Floating
    f_target: _Floating
    # COBYQA
    feasibility_tol: _Floating
    final_tr_radius: _Floating
    # Powell
    direc: onp.ArrayND[npc.floating] | None
    # CG, BFGS, Newton-CG, L-BFGS-B, TNC, SLSQP
    eps: _Floating | onp.ArrayND[npc.floating]
    # CG, BFGS, Newton-CG
    c1: _Floating
    c2: _Floating
    # CG, BFGS
    norm: _Floating
    # CG, BFGS, L-BFGS-B, TNC, SLSQP, trust-constr
    finite_diff_rel_step: onp.ToFloat | onp.ToFloatND | None
    # CG, BFGS, Newton-CG, L-BFGS-B, TNC, SLSQP, trust-constr
    workers: int | _DoesMap | None
    # dogleg, trust-ncg, trust-exact
    initial_trust_radius: _Floating
    max_trust_radius: _Floating
    # COBYQA, trust-constr
    initial_tr_radius: _Floating
    # trust-constr
    barrier_tol: _Floating
    sparse_jacobian: bool | None
    initial_constr_penalty: _Floating
    initial_barrier_parameter: _Floating
    initial_barrier_tolerance: _Floating
    factorization_method: Literal["NormalEquation", "AugmentedSystem", "QRFactorization", "SVDFactorization"] | None
    verbose: Literal[0, 1, 2, 3]
    # dogleg, trust-ncg, trust-exact, TNC
    eta: _Floating
    # trust-krylov
    inexact: bool
    # TNC (1d array), COBYQA (bool)
    scale: Sequence[_Floating] | _Float1D | bool | None
    # trust-exact
    subproblem_maxiter: float

@type_check_only
class _MinimizeScalarOptionsCommon(TypedDict, total=False):
    maxiter: int
    disp: bool | Literal[0, 1, 2, 3]

@type_check_only
class _MinimizeScalarOptionsBracketed(_MinimizeScalarOptionsCommon, TypedDict, total=False):
    xtol: _Floating

@type_check_only
class _MinimizeScalarOptionsBounded(_MinimizeScalarOptionsCommon, TypedDict, total=False):
    xatol: _Floating

@type_check_only
class _MinimizeScalarResultBase[T](_OptimizeResult):
    # `T` is the size-1 array type that the objective function returns, or `Never` if it returns a scalar
    x: np.float64 | T
    fun: np.float64 | T

@type_check_only
class _MinimizeScalarResult[T](_MinimizeScalarResultBase[T]):
    success: bool
    message: LiteralString
    nit: int
    nfev: int
    status: int  # requires `bounds`

###

MINIMIZE_METHODS: Final[list[MethodMimimize]] = ...
MINIMIZE_METHODS_NEW_CB: Final[list[MethodMimimize]] = ...
MINIMIZE_SCALAR_METHODS: Final[list[MethodMinimizeScalar]] = ...

# NOTE: This `OptimizeResult` specialization is specific to `minimize`
class OptimizeResult(_OptimizeResult, Generic[_FunT_co]):
    success: bool
    status: int
    message: LiteralString
    x: _Float1D
    nit: int
    maxcv: float  # requires `bounds`
    fun: _FunT_co
    nfev: int
    jac: _Float1D | Any  # is a list when method="trust-constr"
    njev: int  # requires `jac`
    hess: _Float2D  # requires `hess` or `hessp`
    hess_inv: _Float2D | Any  # requires `hess` or `hessp`, depends on solver
    nhev: int  # requires `hess` or `hessp`
    allvecs: list[onp.Array1D[np.float64 | Any]]  # requires `options={"return_all": True}`
    final_simplex: tuple[_Float2D, _Float1D]  # requires method="Nelder-Mead"
    direc: _Float2D  # requires method="Powell"
    multipliers: _Float1D  # requires method="SLSQP"

    # requires method="trust-constr"
    method: Literal["equality_constrained_sqp", "tr_interior_point"]
    grad: _Float1D
    lagrangian_grad: _Float1D
    constr: list[_Float1D]
    v: list[_Float1D]
    constr_nfev: list[int]
    constr_njev: list[int]
    constr_nhev: list[int]
    optimality: np.float64
    constr_violation: np.float64
    tr_radius: np.float64
    constr_penalty: float
    execution_time: float
    barrier_parameter: float  # requires an inequality constraint
    barrier_tolerance: float  # requires an inequality constraint
    niter: int
    cg_niter: int
    cg_stop_cond: int

@type_check_only
class _CobylaResult(OptimizeResult[np.float64]):
    nfev: np.intp  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleVariableOverride] # pyrefly:ignore[bad-override] # ty:ignore[incompatible-attribute-override]

@overload  # method={COBYLA}  (positional)
def minimize(
    fun: _Fun1D[_ToFloatOrArray],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object,
    method: _MethodCobyla,
    jac: _Fun1D[onp.ToFloat | onp.ToFloat1D] | _FDMethod | onp.ToFalse | None = None,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: _MinimizeOptions | dict[str, Any] | None = None,
) -> _CobylaResult: ...
@overload  # method={COBYLA}  (keyword)
def minimize(
    fun: _Fun1D[_ToFloatOrArray],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    *,
    method: _MethodCobyla,
    jac: _Fun1D[onp.ToFloat | onp.ToFloat1D] | _FDMethod | onp.ToFalse | None = None,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: _MinimizeOptions | dict[str, Any] | None = None,
) -> _CobylaResult: ...
@overload  # method={nelder-mead,COBYQA}  (positional)
def minimize(
    fun: _Fun1D[_ToFloatOrArray],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object,
    method: _MethodF64,
    jac: _Fun1D[onp.ToFloat | onp.ToFloat1D] | _FDMethod | onp.ToFalse | None = None,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: _MinimizeOptions | dict[str, Any] | None = None,
) -> OptimizeResult[np.float64]: ...
@overload  # method={nelder-mead,COBYQA}  (keyword)
def minimize(
    fun: _Fun1D[_ToFloatOrArray],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    *,
    method: _MethodF64,
    jac: _Fun1D[onp.ToFloat | onp.ToFloat1D] | _FDMethod | onp.ToFalse | None = None,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: _MinimizeOptions | dict[str, Any] | None = None,
) -> OptimizeResult[np.float64]: ...
@overload  # `fun` return scalar or size-1 array, `jac` not truthy
def minimize[FunT: onp.ToFloat](
    fun: _Fun1D[FunT | _ArrayOf[FunT]],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    method: MethodMimimize | None = None,
    jac: _Fun1D[onp.ToFloat | onp.ToFloat1D] | _FDMethod | onp.ToFalse | None = None,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: _MinimizeOptions | dict[str, Any] | None = None,
) -> OptimizeResult[FunT]: ...
@overload  # fun` return (scalar, vector), `jac` truthy  (positional)
def minimize[FunT: onp.ToFloat](
    fun: _Fun1D[_ToJac[FunT]],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object,
    method: MethodMimimize | None,
    jac: onp.ToTrue,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: _MinimizeOptions | dict[str, Any] | None = None,
) -> OptimizeResult[FunT]: ...
@overload  # fun` return (scalar, vector), `jac` truthy  (keyword)
def minimize[FunT: onp.ToFloat](
    fun: _Fun1D[_ToJac[FunT]],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    method: MethodMimimize | None = None,
    *,
    jac: onp.ToTrue,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: _MinimizeOptions | dict[str, Any] | None = None,
) -> OptimizeResult[FunT]: ...
@overload  # method=<custom>  (positional)
def minimize[ResultT: _OptimizeResult[Any]](
    fun: _Fun1D[object],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object,
    method: _MinimizeMethodFun[ResultT],
    jac: _Fun1D[onp.ToFloat | onp.ToFloat1D] | _FDMethod | onp.ToBool | None = None,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: Mapping[str, object] | None = None,
) -> ResultT: ...
@overload  # method=<custom>  (keyword)
def minimize[ResultT: _OptimizeResult[Any]](
    fun: _Fun1D[object],
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    *,
    method: _MinimizeMethodFun[ResultT],
    jac: _Fun1D[onp.ToFloat | onp.ToFloat1D] | _FDMethod | onp.ToBool | None = None,
    hess: _ToHess | None = None,
    hessp: _Fun1Dp[onp.ToFloat | onp.ToFloat1D] | None = None,
    bounds: _ToBounds | None = None,
    constraints: Constraints | None = (),
    tol: onp.ToFloat | None = None,
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None = None,
    options: Mapping[str, object] | None = None,
) -> ResultT: ...

#
@overload  # method="brent" or method="golden"
def minimize_scalar(
    fun: _Fun0D[_ToFloat0D],
    bracket: onp.ToFloat1D | None = None,
    bounds: None = None,
    args: object = (),
    method: Literal["Brent", "brent", "Golden", "golden"] | None = None,  # default: "brent"
    tol: onp.ToFloat | None = None,
    options: _MinimizeScalarOptionsBracketed | dict[str, Any] | None = None,
) -> _MinimizeScalarResult[Never]: ...
@overload  # size-1 array, method="brent" or method="golden"
def minimize_scalar[ArrayT: onp.Array1D[npc.floating] | onp.Array2D[npc.floating]](
    fun: _Fun0D[_ToFloat0D | ArrayT],
    bracket: onp.ToFloat1D | None = None,
    bounds: None = None,
    args: object = (),
    method: Literal["Brent", "brent", "Golden", "golden"] | None = None,  # default: "brent"
    tol: onp.ToFloat | None = None,
    options: _MinimizeScalarOptionsBracketed | dict[str, Any] | None = None,
) -> _MinimizeScalarResult[ArrayT]: ...
@overload  # bound=<given>  (positional)
def minimize_scalar(
    fun: _Fun0D[_ToFloat0D],
    bracket: _Ignored | None,
    bounds: onp.ToFloat1D | Sequence[_ToFloat0D],
    args: object = (),
    method: Literal["Bounded", "bounded"] | None = None,
    tol: onp.ToFloat | None = None,
    options: _MinimizeScalarOptionsBounded | dict[str, Any] | None = None,
) -> _MinimizeScalarResult[Never]: ...
@overload  # size-1 array, bound=<given>  (positional)
def minimize_scalar[ArrayT: onp.Array1D[npc.floating] | onp.Array2D[npc.floating]](
    fun: _Fun0D[_ToFloat0D | ArrayT],
    bracket: _Ignored | None,
    bounds: onp.ToFloat1D | Sequence[_ToFloat0D],
    args: object = (),
    method: Literal["Bounded", "bounded"] | None = None,
    tol: onp.ToFloat | None = None,
    options: _MinimizeScalarOptionsBounded | dict[str, Any] | None = None,
) -> _MinimizeScalarResult[ArrayT]: ...
@overload  # bound=<given>  (keyword)
def minimize_scalar(
    fun: _Fun0D[_ToFloat0D],
    bracket: _Ignored | None = None,
    *,
    bounds: onp.ToFloat1D | Sequence[_ToFloat0D],
    args: object = (),
    method: Literal["Bounded", "bounded"] | None = None,
    tol: onp.ToFloat | None = None,
    options: _MinimizeScalarOptionsBounded | dict[str, Any] | None = None,
) -> _MinimizeScalarResult[Never]: ...
@overload  # size-1 array, bound=<given>  (keyword)
def minimize_scalar[ArrayT: onp.Array1D[npc.floating] | onp.Array2D[npc.floating]](
    fun: _Fun0D[_ToFloat0D | ArrayT],
    bracket: _Ignored | None = None,
    *,
    bounds: onp.ToFloat1D | Sequence[_ToFloat0D],
    args: object = (),
    method: Literal["Bounded", "bounded"] | None = None,
    tol: onp.ToFloat | None = None,
    options: _MinimizeScalarOptionsBounded | dict[str, Any] | None = None,
) -> _MinimizeScalarResult[ArrayT]: ...
@overload  # method=<custom>  (positional)
def minimize_scalar[ResultT: _OptimizeResult[Any]](
    fun: _Fun0D[_ToFloat0D],
    bracket: onp.ToFloat1D | None,
    bounds: onp.ToFloat1D | None,
    args: object,
    method: _MinimizeScalarMethodFun[ResultT],
    tol: onp.ToFloat | None = None,
    options: Mapping[str, object] | None = None,
) -> ResultT: ...
@overload  # method=<custom>  (keyword)
def minimize_scalar[ResultT: _OptimizeResult[Any]](
    fun: _Fun0D[_ToFloat0D],
    bracket: onp.ToFloat1D | None = None,
    bounds: onp.ToFloat1D | None = None,
    args: object = (),
    *,
    method: _MinimizeScalarMethodFun[ResultT],
    tol: onp.ToFloat | None = None,
    options: Mapping[str, object] | None = None,
) -> ResultT: ...

# undocumented
def standardize_constraints(constraints: Constraints | None, x0: onp.ToFloat1D, meth: MethodMimimize) -> list[Constraint]: ...
