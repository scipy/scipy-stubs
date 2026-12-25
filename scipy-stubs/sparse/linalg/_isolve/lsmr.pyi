from typing import Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["lsmr"]

###

type _Real = np.bool | npc.integer | npc.floating
type _ToMatrix[ScalarT: npc.number | np.bool] = onp.CanArrayND[ScalarT] | _spbase[ScalarT] | LinearOperator[ScalarT]

type _IStop = Literal[0, 1, 2, 3, 4, 5, 6, 7]
type _Result[ScalarT: npc.inexact64] = tuple[
    onp.Array1D[ScalarT],  # x
    _IStop,  # istop
    int,  # itn
    float,  # normr
    float,  # normar
    float,  # norma
    float,  # conda
    float,  # normx
]

###

@overload
def lsmr(
    A: _ToMatrix[_Real],
    b: onp.ToFloat | onp.ToFloat1D,
    damp: float | npc.floating = 0.0,
    atol: float | npc.floating = 1e-6,
    btol: float | npc.floating = 1e-6,
    conlim: onp.ToFloat = 1e8,
    maxiter: int | None = None,
    show: bool = False,
    x0: onp.ToFloat1D | None = None,
) -> _Result[np.float64]: ...
@overload
def lsmr(
    A: _ToMatrix[npc.number | np.bool],
    b: onp.ToJustComplex | onp.ToJustComplex1D,
    damp: float | npc.floating = 0.0,
    atol: float | npc.floating = 1e-6,
    btol: float | npc.floating = 1e-6,
    conlim: onp.ToFloat = 1e8,
    maxiter: int | None = None,
    show: bool = False,
    x0: onp.ToComplex1D | None = None,
) -> _Result[np.complex128]: ...
