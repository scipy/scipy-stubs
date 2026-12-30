from _typeshed import Unused
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import optype.numpy as onp

from scipy._typing import Float0D, FloatND
from scipy.optimize import OptimizeResult as _OptimizeResult
from scipy.optimize._typing import TRSolver
from scipy.sparse import sparray, spmatrix
from scipy.sparse.linalg import LinearOperator

###

type _MatrixFloat = onp.ArrayND[np.float64] | sparray | spmatrix | LinearOperator

type _FunObj = Callable[[onp.Array1D[np.float64], Float0D], _MatrixFloat]
type _FunJac = Callable[[onp.Array1D[np.float64], Float0D], _MatrixFloat]
type _FunLoss = Callable[[Float0D], Float0D]
type _FunCallback = Callable[[OptimizeResult], Unused]

###

class OptimizeResult(_OptimizeResult):
    x: FloatND
    jac: _MatrixFloat
    cost: Float0D
    f0: Float0D
    J0: _MatrixFloat
    ftol: Float0D
    xtol: Float0D
    gtol: Float0D
    max_nfev: int
    x_scale: Float0D | FloatND
    loss_function: Float0D | FloatND
    tr_solver: TRSolver | None
    tr_options: Mapping[str, Any]

# undocumented
def trf(
    fun: _FunObj,
    jac: _FunJac,
    x0: FloatND,
    f0: Float0D,
    J0: _MatrixFloat,
    lb: FloatND,
    ub: FloatND,
    ftol: Float0D,
    xtol: Float0D,
    gtol: Float0D,
    max_nfev: int,
    x_scale: Literal["jac"] | Float0D | FloatND,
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
    f0: Float0D,
    J0: _MatrixFloat,
    lb: FloatND,
    ub: FloatND,
    ftol: Float0D,
    xtol: Float0D,
    gtol: Float0D,
    max_nfev: int,
    x_scale: Literal["jac"] | Float0D | FloatND,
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
    f0: Float0D,
    J0: _MatrixFloat,
    ftol: Float0D,
    xtol: Float0D,
    gtol: Float0D,
    max_nfev: int,
    x_scale: Literal["jac"] | Float0D | FloatND,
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
    Delta: Float0D,
    lb: FloatND,
    ub: FloatND,
    theta: Float0D,
) -> tuple[FloatND, FloatND, Float0D]: ...
