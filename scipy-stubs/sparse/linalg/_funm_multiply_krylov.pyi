from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._interface import LinearOperator
from scipy.sparse._base import _spbase

__all__ = ["funm_multiply_krylov"]

###

@overload  # T, T, T
def funm_multiply_krylov[ScalarT: npc.inexact](
    f: Callable[[onp.Array2D[Any]], onp.ArrayND[ScalarT]],
    A: onp.Array2D[ScalarT] | LinearOperator[ScalarT] | _spbase[ScalarT, tuple[int, int]],
    b: op.Just[onp.Array1D[ScalarT]],
    *,
    assume_a: Literal["general", "gen", "hermitian", "her"] = "general",
    t: float | onp.ToFloat32 = 1.0,
    atol: onp.ToFloat = 0.0,
    rtol: onp.ToFloat = 1e-6,
    restart_every_m: onp.ToInt | None = None,
    max_restarts: onp.ToInt = 20,
) -> onp.Array1D[ScalarT]: ...
@overload  # (fallback)
def funm_multiply_krylov[ScalarT: npc.inexact](
    f: Callable[[onp.Array2D[Any]], onp.ArrayND[ScalarT]],
    A: onp.Array2D[npc.number] | LinearOperator[npc.number] | _spbase[npc.number, tuple[int, int]],
    b: onp.Array1D[npc.inexact],
    *,
    assume_a: Literal["general", "gen", "hermitian", "her"] = "general",
    t: float = 1.0,
    atol: float = 0.0,
    rtol: float = 1e-6,
    restart_every_m: int | None = None,
    max_restarts: int = 20,
) -> onp.Array1D[np.float64 | Any]: ...
