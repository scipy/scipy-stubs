from _typeshed import Unused
from collections.abc import Callable, Sequence
from typing import Any, Literal, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["gcrotmk"]

###

type _Float = np.float32 | np.float64
type _Complex = np.complex64 | np.complex128
type _Inexact = _Float | _Complex

type _ToInt = npc.integer | np.bool
type _ToLinearOperator[_NumericT: npc.number | np.bool] = (
    onp.CanArrayND[_NumericT] | _spbase[_NumericT] | LinearOperator[_NumericT]
)

type _Callback[_NumericT: npc.number | np.bool] = Callable[[onp.Array1D[_NumericT]], Unused]

type _Truncate = Literal["oldest", "smallest"]

_Inexact64T = TypeVar("_Inexact64T", bound=np.float64 | np.complex128, default=np.float64)

###

@overload  # f64 | c128 | int, real
def gcrotmk(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | _ToInt] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
    m: int = 20,
    k: int | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def gcrotmk(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | _ToInt] | None = None,
    callback: _Callback[np.complex128] | None = None,
    m: int = 20,
    k: int | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def gcrotmk[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | _ToInt] | None = None,
    callback: _Callback[Inexact32T] | None = None,
    m: int = 20,
    k: int | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def gcrotmk(
    A: _ToLinearOperator[_Inexact | _ToInt],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int = 1_000,
    M: _ToLinearOperator[_Inexact | _ToInt] | None = None,
    callback: _Callback[Any] | None = None,
    m: int = 20,
    k: int | None = None,
    CU: Sequence[tuple[onp.ArrayND[_Inexact] | None, onp.ArrayND[_Inexact]]] | None = None,
    discard_C: bool = False,
    truncate: _Truncate = "oldest",
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...
