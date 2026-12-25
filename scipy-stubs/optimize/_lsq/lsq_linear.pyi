from typing import Any, Final, Literal, SupportsIndex, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.optimize import Bounds, OptimizeResult
from scipy.optimize._typing import Bound
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

###

type _Float = float | np.float64
type _Float1D = onp.Array1D[np.float64]

type _ToBounds = tuple[float | onp.ToFloat1D, float | onp.ToFloat1D] | Bound | onp.Array2D[npc.floating | npc.integer]
type _TerminationStatus = Literal[-1, 0, 1, 2, 3]

@type_check_only
class _OptimizeResult(OptimizeResult):
    x: _Float1D
    fun: _Float1D
    cost: np.float64 | Any
    optimality: np.float64 | Any
    active_mask: onp.Array1D[np.intp | np.float64]
    unbounded_sol: tuple[_Float1D, *tuple[Any, ...]]
    nit: int
    status: _TerminationStatus
    message: str
    success: bool

###

TERMINATION_MESSAGES: Final[dict[_TerminationStatus, str]] = ...

def lsq_linear(
    A: onp.ToFloat2D | _spbase | LinearOperator,
    b: onp.ToFloat1D,
    bounds: _ToBounds | Bounds = ...,  # (inf, inf)
    method: Literal["trf", "bvls"] = "trf",
    tol: onp.ToFloat = 1e-10,
    lsq_solver: Literal["exact", "lsmr"] | None = None,
    lsmr_tol: float | Literal["auto"] | None = None,
    max_iter: onp.ToJustInt | None = None,
    verbose: Literal[0, 1, 2] = 0,
    *,
    lsmr_maxiter: onp.ToJustInt | None = None,
) -> _OptimizeResult: ...

# undocumented
def prepare_bounds(bounds: _ToBounds, n: SupportsIndex) -> tuple[_Float, _Float] | tuple[_Float1D, _Float1D]: ...
