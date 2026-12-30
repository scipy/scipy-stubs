from _typeshed import Unused
from collections.abc import Callable, Sequence
from typing import Any, Literal, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import to_integer
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["gcrotmk"]

###

type _Inexact = npc.inexact64 | npc.inexact32

type _ToLinearOperator[_NumericT: npc.number | np.bool] = (
    onp.CanArrayND[_NumericT] | _spbase[_NumericT] | LinearOperator[_NumericT]
)

type _Callback[_NumericT: npc.number | np.bool] = Callable[[onp.Array1D[_NumericT]], Unused]

type _Truncate = Literal["oldest", "smallest"]

_Inexact64T = TypeVar("_Inexact64T", bound=npc.inexact64, default=np.float64)

###

@overload  # f64 | c128 | int, real
def gcrotmk(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: onp.ToInt = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
    m: onp.ToInt = 20,
    k: onp.ToInt | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def gcrotmk(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: onp.ToInt = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[np.complex128] | None = None,
    m: onp.ToInt = 20,
    k: onp.ToInt | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def gcrotmk[Inexact32T: npc.inexact32](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: onp.ToInt = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[Inexact32T] | None = None,
    m: onp.ToInt = 20,
    k: onp.ToInt | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def gcrotmk(
    A: _ToLinearOperator[_Inexact | to_integer],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: onp.ToInt = 1_000,
    M: _ToLinearOperator[_Inexact | to_integer] | None = None,
    callback: _Callback[Any] | None = None,
    m: onp.ToInt = 20,
    k: onp.ToInt | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...
