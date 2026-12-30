from collections.abc import Sequence
from typing import Any, Literal, LiteralString, TypedDict, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._constraints import Bounds, LinearConstraint
from ._optimize import OptimizeResult as _OptimizeResult
from scipy._typing import Float0D
from scipy.sparse._base import _spbase

###

type _Max4 = Literal[0, 1, 2, 3, 4]

type _ToFloat2D = onp.ToFloat2D | _spbase[np.bool | npc.integer | np.float32 | np.float64 | npc.floating80]
type _ToLinearConstraint = (
    LinearConstraint
    | tuple[onp.ToFloat1D | _ToFloat2D]
    | tuple[onp.ToFloat1D | _ToFloat2D, onp.ToFloat | onp.ToFloat1D]
    | tuple[onp.ToFloat1D | _ToFloat2D, onp.ToFloat | onp.ToFloat1D, onp.ToFloat | onp.ToFloat1D]
)

@type_check_only
class _OptionsMILP(TypedDict, total=False):
    disp: bool  # default: False
    presolve: bool  # default: True
    node_limit: int  # default: no limit
    time_limit: onp.ToFloat  # default: no limit
    mip_rel_gap: onp.ToFloat  # default: ?

@type_check_only
class _OptimizeResultSucess(_OptimizeResult):
    x: onp.Array1D[np.float64]
    fun: Float0D
    status: Literal[0]
    message: LiteralString
    success: Literal[True]
    mip_node_count: int
    mip_dual_bound: Float0D
    mip_gap: Float0D

@type_check_only
class _OptimizeResultNoSolution(_OptimizeResult):
    x: onp.Array1D[np.float64] | None
    fun: Float0D | None
    status: Literal[1, 2, 3, 4]
    message: LiteralString
    success: Literal[False]
    mip_node_count: int | None
    mip_dual_bound: Float0D | None
    mip_gap: Float0D | None

###

# only used as implicit export
class OptimizeResult(_OptimizeResult):
    x: onp.Array1D[np.float64] | None
    fun: Float0D | None
    status: _Max4
    message: LiteralString
    success: bool  # status == 0
    mip_node_count: int | None
    mip_dual_bound: Float0D | None
    mip_gap: Float0D | None

def milp(
    c: onp.ToFloat | onp.ToFloat1D,
    *,
    integrality: onp.ToFloat | onp.ToFloat1D | None = None,
    bounds: Bounds | tuple[onp.ToFloat | onp.ToFloat1D, onp.ToFloat | onp.ToFloat1D] | None = None,
    constraints: _ToLinearConstraint | Sequence[_ToLinearConstraint] | None = None,
    options: _OptionsMILP | dict[str, Any] | None = None,
) -> _OptimizeResultSucess | _OptimizeResultNoSolution: ...
