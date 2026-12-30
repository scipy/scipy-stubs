# type-check-only helper types for internal use

from collections.abc import Callable, Sequence
from typing import Any, Concatenate, Literal, NotRequired, Required, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp

from ._constraints import Bounds as _Bounds, LinearConstraint, NonlinearConstraint
from ._hessian_update_strategy import HessianUpdateStrategy
from ._minimize import _CallbackResult, _CallbackVector, _CallbackVectorState, _MinimizeMethodFun, _MinimizeOptions
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = [
    "Bound",
    "Bounds",
    "Constraint",
    "Constraints",
    "FDMethod",
    "MethodAll",
    "MethodLinprog",
    "MethodLinprogLegacy",
    "MethodMimimize",
    "MethodMinimizeScalar",
    "MethodRootScalar",
    "MinimizerKwargs",
    "MinimizerKwargsJac",
    "MinimizerKwargsJacSHGO",
    "MinimizerKwargsSHGO",
    "Solver",
    "TRSolver",
]

type _Float1D = onp.Array1D[np.float64]
type _Args = tuple[object, ...]

# bounds
type Bound = Sequence[onp.ToFloat | None]
type Bounds = Sequence[Bound] | onp.ToFloat2D | _Bounds

# constaints
@type_check_only
class _ConstraintDict(TypedDict):
    type: Literal["eq", "ineq"]
    fun: (
        Callable[Concatenate[_Float1D, ...], onp.ToFloat | onp.ToFloat1D]
        | Callable[[_Float1D], onp.ToFloat | onp.ToFloat1D]  # workaround for https://github.com/python/mypy/issues/22723
    )
    jac: NotRequired[Callable[Concatenate[_Float1D, ...], onp.ToFloat1D | onp.ToFloat2D]]
    args: NotRequired[_Args]

type Constraint = LinearConstraint | NonlinearConstraint | _ConstraintDict | dict[str, Any]
type Constraints = Constraint | Sequence[Constraint]

type Solver = Literal["minimize", "minimize_scalar", "root", "root_scalar", "linprog", "quadratic_assignment"]
type TRSolver = Literal["exact", "lsmr"]

type MethodMimimize = Literal[
    "Nelder-Mead", "nelder-mead",
    "Powell", "powell",
    "CG", "cg",
    "BFGS", "bfgs",
    "Newton-CG", "newton-cg",
    "L-BFGS-B", "l-bfgs-b",
    "TNC", "tnc",
    "COBYLA", "cobyla",
    "COBYQA", "cobyqa",
    "SLSQP", "slsqp",
    "Trust-Constr", "trust-constr",
    "Dogleg", "dogleg",
    "Trust-NCG", "trust-ncg",
    "Trust-Exact", "trust-exact",
    "Trust-Krylov", "trust-krylov",
]  # fmt: skip
type MethodMinimizeScalar = Literal["Brent", "brent", "Golden", "golden", "Bounded", "bounded"]
type MethodLinprog = Literal["highs", "highs-ds", "highs-ipm"]
type MethodLinprogLegacy = Literal["interior-point", "revised simplex", "simplex"]
type _MethodRoot = Literal[
    "hybr",
    "lm",
    "broyden1",
    "broyden2",
    "anderson",
    "linearmixing",
    "diagbroyden",
    "excitingmixing",
    "krylov",
    "df-sane",
]  # fmt: skip
type MethodRootScalar = Literal["bisect", "brentq", "brenth", "ridder", "toms748", "newton", "secant", "halley"]
type _MethodQuadraticAssignment = Literal["faq", "2opt"]
type MethodAll = Literal[
    MethodMimimize,
    _MethodRoot,
    MethodMinimizeScalar,
    MethodRootScalar,
    MethodLinprog,
    _MethodQuadraticAssignment,
]  # fmt: skip

type FDMethod = Literal["2-point", "3-point", "cs"]

@type_check_only
class _MinimizerKwargsBase(TypedDict, total=False):
    args: _Args
    hess: (
        Callable[
            Concatenate[_Float1D, ...],
            onp.ToFloat | onp.ToFloat2D | _spbase[Any, tuple[int, int]] | LinearOperator[Any, tuple[int, int]],
        ]
        | FDMethod
        | HessianUpdateStrategy
        | None
    )
    hessp: Callable[Concatenate[_Float1D, _Float1D, ...], onp.ToFloat | onp.ToFloat1D] | None
    bounds: Bounds | None
    constraints: Constraints | None
    tol: onp.ToFloat | None
    callback: _CallbackResult | _CallbackVector | _CallbackVectorState | None

@type_check_only
class MinimizerKwargs(_MinimizerKwargsBase):
    method: NotRequired[MethodMimimize | _MinimizeMethodFun[Any] | None]
    options: NotRequired[_MinimizeOptions | None]
    jac: NotRequired[Callable[Concatenate[_Float1D, ...], onp.ToFloat | onp.ToFloat1D] | FDMethod | Literal[False] | None]

@type_check_only
class MinimizerKwargsJac(_MinimizerKwargsBase):
    method: NotRequired[MethodMimimize | _MinimizeMethodFun[Any] | None]
    options: NotRequired[_MinimizeOptions | None]
    jac: Required[Literal[True]]

@type_check_only
class MinimizerKwargsSHGO(_MinimizerKwargsBase):
    method: NotRequired[MethodMimimize]
    options: NotRequired[_MinimizeOptions]
    jac: NotRequired[Callable[Concatenate[_Float1D, ...], onp.ToFloat | onp.ToFloat1D] | FDMethod | Literal[False] | None]

@type_check_only
class MinimizerKwargsJacSHGO(_MinimizerKwargsBase):
    method: NotRequired[MethodMimimize]
    options: NotRequired[_MinimizeOptions]
    jac: Required[Literal[True]]
