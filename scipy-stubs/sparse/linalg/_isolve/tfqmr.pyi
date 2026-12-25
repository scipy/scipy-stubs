from _typeshed import Unused
from collections.abc import Callable
from typing import Any, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["tfqmr"]

###

type _ToLinearOperator[_ScalarT: npc.number | np.bool] = onp.CanArrayND[_ScalarT] | _spbase[_ScalarT] | LinearOperator[_ScalarT]
type _Callback[_ScalarT: npc.number | np.bool] = Callable[[onp.Array1D[_ScalarT]], Unused]

_Inexact64T = TypeVar("_Inexact64T", bound=npc.inexact64, default=np.float64)

###

@overload  # f32 | c64, same or f32 | i64
def tfqmr[Inexact32T: npc.inexact32](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D | onp.ToJustInt64_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[npc.inexact64 | npc.inexact32 | npc.integer | np.bool] | None = None,
    callback: _Callback[Inexact32T] | None = None,
    show: bool = False,
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # f64 | c128 | int, real
def tfqmr(
    A: _ToLinearOperator[_Inexact64T | npc.integer | np.bool],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[npc.inexact64 | npc.inexact32 | npc.integer | np.bool] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
    show: bool = False,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # any, c128
def tfqmr(
    A: _ToLinearOperator[npc.inexact64 | npc.inexact32 | npc.integer | np.bool],
    b: onp.ToJustComplex128_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[npc.inexact64 | npc.inexact32 | npc.integer | np.bool] | None = None,
    callback: _Callback[np.complex128] | None = None,
    show: bool = False,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # fallback
def tfqmr(
    A: _ToLinearOperator[npc.inexact64 | npc.inexact32 | npc.integer | np.bool],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[npc.inexact64 | npc.inexact32 | npc.integer | np.bool] | None = None,
    callback: _Callback[Any] | None = None,
    show: bool = False,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...
