from _typeshed import Unused
from collections.abc import Callable
from typing import Any, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import to_integer
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["lgmres"]

###

type _Inexact = npc.inexact64 | npc.inexact32

type _ToLinearOperator[_ScalarT: npc.number | np.bool] = onp.CanArrayND[_ScalarT] | _spbase[_ScalarT] | LinearOperator[_ScalarT]

type _Callback[_ScalarT: npc.number | np.bool] = Callable[[onp.Array1D[_ScalarT]], Unused]

_Inexact64T = TypeVar("_Inexact64T", bound=npc.inexact64, default=np.float64)

###

@overload  # f64 | c128 | int, real
def lgmres(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
    inner_m: onp.ToInt = 30,
    outer_k: onp.ToInt = 3,
    outer_v: list[tuple[onp.ArrayND[Any], Any]] | None = None,
    store_outer_Av: bool = True,
    prepend_outer_v: bool = False,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def lgmres(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[np.complex128] | None = None,
    inner_m: onp.ToInt = 30,
    outer_k: onp.ToInt = 3,
    outer_v: list[tuple[onp.ArrayND[Any], Any]] | None = None,
    store_outer_Av: bool = True,
    prepend_outer_v: bool = False,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def lgmres[Inexact32T: npc.inexact32](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[Inexact32T] | None = None,
    inner_m: onp.ToInt = 30,
    outer_k: onp.ToInt = 3,
    outer_v: list[tuple[onp.ArrayND[Any], Any]] | None = None,
    store_outer_Av: bool = True,
    prepend_outer_v: bool = False,
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def lgmres(
    A: _ToLinearOperator[_Inexact | to_integer],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[Any] | None = None,
    inner_m: onp.ToInt = 30,
    outer_k: onp.ToInt = 3,
    outer_v: list[tuple[onp.ArrayND[Any], Any]] | None = None,
    store_outer_Av: bool = True,
    prepend_outer_v: bool = False,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...
