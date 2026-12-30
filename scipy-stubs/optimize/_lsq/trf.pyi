from _typeshed import Unused
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import optype.numpy as onp

from scipy._typing import FloatND
from scipy.optimize import OptimizeResult as _OptimizeResult
from scipy.optimize._typing import TRSolver
from scipy.sparse import sparray, spmatrix
from scipy.sparse.linalg import LinearOperator

###

type _ValueFloat = float | np.float64
type _MatrixFloat = onp.ArrayND[np.float64] | sparray | spmatrix | LinearOperator

type _FunObj = Callable[[onp.Array1D[np.float64], _ValueFloat], _MatrixFloat]
type _FunJac = Callable[[onp.Array1D[np.float64], _ValueFloat], _MatrixFloat]
type _FunLoss = Callable[[_ValueFloat], _ValueFloat]
type _FunCallback = Callable[[OptimizeResult], Unused]

###

class OptimizeResult(_OptimizeResult):
    x: FloatND
    jac: _MatrixFloat
    cost: _ValueFloat
    f0: _ValueFloat
    J0: _MatrixFloat
    ftol: _ValueFloat
    xtol: _ValueFloat
    gtol: _ValueFloat
    max_nfev: int
    x_scale: _ValueFloat | FloatND
    loss_function: _ValueFloat | FloatND
    tr_solver: TRSolver | None
    tr_options: Mapping[str, Any]

# undocumented
def trf(
    fun: _FunObj,
    jac: _FunJac,
    x0: FloatND,
    f0: _ValueFloat,
    J0: _MatrixFloat,
    lb: FloatND,
    ub: FloatND,
    ftol: _ValueFloat,
    xtol: _ValueFloat,
    gtol: _ValueFloat,
    max_nfev: int,
    x_scale: Literal["jac"] | _ValueFloat | FloatND,
    loss_function: _FunLoss,
    tr_solver: TRSolver | None,
    tr_options: Mapping[str, object],
    verbose: bool,
    callback: _FunCallback | None = None,
) -> OptimizeResult: ...

# undocumented
def trf_bounds(
    fun: _FunObj,
    jac: _FunJac,
    x0: FloatND,
    f0: _ValueFloat,
    J0: _MatrixFloat,
    lb: FloatND,
    ub: FloatND,
    ftol: _ValueFloat,
    xtol: _ValueFloat,
    gtol: _ValueFloat,
    max_nfev: int,
    x_scale: Literal["jac"] | _ValueFloat | FloatND,
    loss_function: _FunLoss,
    tr_solver: TRSolver | None,
    tr_options: Mapping[str, object],
    verbose: bool,
    callback: _FunCallback | None = None,
) -> OptimizeResult: ...

# undocumented
def trf_no_bounds(
    fun: _FunObj,
    jac: _FunJac,
    x0: FloatND,
    f0: _ValueFloat,
    J0: _MatrixFloat,
    ftol: _ValueFloat,
    xtol: _ValueFloat,
    gtol: _ValueFloat,
    max_nfev: int,
    x_scale: Literal["jac"] | _ValueFloat | FloatND,
    loss_function: _FunLoss,
    tr_solver: TRSolver | None,
    tr_options: Mapping[str, object],
    verbose: bool,
    callback: _FunCallback | None = None,
) -> OptimizeResult: ...

# undocumented
def select_step(
    x: FloatND,
    J_h: _MatrixFloat,
    diag_h: FloatND,
    g_h: FloatND,
    p: FloatND,
    p_h: FloatND,
    d: FloatND,
    Delta: _ValueFloat,
    lb: FloatND,
    ub: FloatND,
    theta: _ValueFloat,
) -> tuple[FloatND, FloatND, _ValueFloat]: ...
