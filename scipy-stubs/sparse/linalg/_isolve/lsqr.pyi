from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["lsqr"]

###

type _Real = np.bool | npc.integer | npc.floating
type _ToMatrix[ScalarT: npc.number | np.bool] = onp.CanArrayND[ScalarT] | _spbase[ScalarT] | LinearOperator[ScalarT]

type _IStop = Literal[0, 1, 2, 3, 4, 5, 6, 7]
type _Result[ScalarT: npc.inexact64, VarT: np.float64] = tuple[
    onp.Array1D[ScalarT],  # x
    _IStop,  # istop
    int,  # itn
    float,  # r1norm
    float,  # r2norm
    float,  # anorm
    float,  # acond
    float,  # arnorm
    float,  # xnorm
    onp.Array1D[VarT],  # var
]

###

@overload
def lsqr(
    A: _ToMatrix[_Real],
    b: onp.ToFloat | onp.ToFloat1D,
    damp: onp.ToFloat = 0.0,
    atol: onp.ToFloat = 1e-6,
    btol: onp.ToFloat = 1e-6,
    conlim: onp.ToFloat = 1e8,
    iter_lim: onp.ToInt | None = None,
    show: bool = False,
    calc_var: bool = False,
    x0: onp.ToFloat1D | None = None,
) -> _Result[np.float64, np.float64]: ...
@overload
def lsqr(
    A: _ToMatrix[npc.number | np.bool],
    b: onp.ToComplex | onp.ToComplex1D,
    damp: onp.ToFloat = 0.0,
    atol: onp.ToFloat = 1e-6,
    btol: onp.ToFloat = 1e-6,
    conlim: onp.ToFloat = 1e8,
    iter_lim: onp.ToInt | None = None,
    show: bool = False,
    calc_var: bool = False,
    x0: onp.ToComplex1D | None = None,
) -> _Result[np.complex128 | Any, np.float64 | Any]: ...
