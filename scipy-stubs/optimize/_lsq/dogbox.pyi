from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np
import optype.numpy as onp

from scipy._typing import Float1D
from scipy.optimize import OptimizeResult as _OptimizeResult
from scipy.optimize._typing import TRSolver
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

###

type _Vector_b1 = onp.Array1D[np.bool]
type _Vector_i0 = onp.Array1D[np.int_]

type _Scalar_f8 = float | np.float64
type _Matrix_f8 = onp.Array2D[np.float64] | _spbase | LinearOperator

type _FunResid = Callable[[Float1D], Float1D]
type _FunJac = Callable[[Float1D, Float1D], _Matrix_f8]
type _FunLoss = Callable[[Float1D], _Scalar_f8]

###

class OptimizeResult(_OptimizeResult):
    x: Float1D
    cost: _Scalar_f8
    fun: _Scalar_f8
    jac: Float1D
    grad: Float1D
    optimality: _Scalar_f8
    active_mask: _Vector_b1
    nfev: int
    njev: int
    status: Literal[0, 1, 2, 3, 4]

def lsmr_operator(Jop: LinearOperator, d: Float1D, active_set: _Vector_b1) -> LinearOperator: ...  # undocumented

#
def find_intersection(
    x: Float1D, tr_bounds: Float1D, lb: Float1D, ub: Float1D
) -> tuple[Float1D, Float1D, _Vector_b1, _Vector_b1, _Vector_b1, _Vector_b1]: ...

#
def dogleg_step(
    x: Float1D, newton_step: Float1D, g: Float1D, a: _Scalar_f8, b: _Scalar_f8, tr_bounds: Float1D, lb: Float1D, ub: Float1D
) -> tuple[Float1D, _Vector_i0, np.bool]: ...

#
def dogbox(
    fun: _FunResid,
    jac: _FunJac,
    x0: Float1D,
    f0: Float1D,
    J0: _Matrix_f8,
    lb: Float1D,
    ub: Float1D,
    ftol: _Scalar_f8,
    xtol: _Scalar_f8,
    gtol: _Scalar_f8,
    max_nfev: int,
    x_scale: Literal["jac"] | _Scalar_f8 | Float1D,
    loss_function: _FunLoss,
    tr_solver: TRSolver | None,
    tr_options: Mapping[str, object],
    verbose: bool,
    callback: Callable[[OptimizeResult], object] | None = None,
) -> OptimizeResult: ...  # undocumented
