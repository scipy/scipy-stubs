from _typeshed import Unused
from collections.abc import Callable
from typing import Any, Literal, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import to_integer
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["bicg", "bicgstab", "cg", "cgs", "gmres", "qmr"]

###

type _ToFloat = np.float64 | np.float32 | to_integer
type _ToComplex = npc.inexact64 | npc.inexact32 | to_integer

type _AsF64_1D = onp.ToArray1D[float, to_integer | np.float16 | np.float64 | npc.floating80]

type _ToLinearOperator[_ScalarT: npc.number | np.bool] = onp.CanArrayND[_ScalarT] | _spbase[_ScalarT] | LinearOperator[_ScalarT]

type _Callback = Callable[[onp.Array1D[Any]], Unused]

_Inexact64T = TypeVar("_Inexact64T", bound=npc.inexact64, default=np.float64)

###

@overload  # real, non-f32 real
def bicg(
    A: _ToLinearOperator[_ToFloat],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def bicg(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def bicg(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # T, T | f32
def bicg[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToLinearOperator[InexactT],
    b: op.Just[onp.ArrayND[InexactT]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[InexactT], int]: ...
@overload  # complex, complex  (fallback)
def bicg(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # real, non-f32 real
def bicgstab(
    A: _ToLinearOperator[_ToFloat],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def bicgstab(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def bicgstab(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # T, T | f32
def bicgstab[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToLinearOperator[InexactT],
    b: op.Just[onp.ArrayND[InexactT]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[InexactT], int]: ...
@overload  # complex, complex  (fallback)
def bicgstab(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # real, non-f32 real
def cg(
    A: _ToLinearOperator[_ToFloat],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def cg(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def cg(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # T, T | f32
def cg[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToLinearOperator[InexactT],
    b: op.Just[onp.ArrayND[InexactT]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[InexactT], int]: ...
@overload  # complex, complex  (fallback)
def cg(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # real, non-f32 real
def cgs(
    A: _ToLinearOperator[_ToFloat],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def cgs(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def cgs(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # T, T | f32
def cgs[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToLinearOperator[InexactT],
    b: op.Just[onp.ArrayND[InexactT]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[InexactT], int]: ...
@overload  # complex, complex  (fallback)
def cgs(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # real, non-f32 real, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres(
    A: _ToLinearOperator[_ToFloat],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # real, non-f32 real, callback_type: {"x"}
def gmres(
    A: _ToLinearOperator[_ToFloat],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, real, callback_type: {"x"}
def gmres(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f64 | c128 | int, complex, callback_type: {"x"}
def gmres(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # T, T | f32, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToLinearOperator[InexactT],
    b: op.Just[onp.ArrayND[InexactT]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[InexactT], int]: ...
@overload  # T, T | f32, callback_type: {"x"}
def gmres[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToLinearOperator[InexactT],
    b: op.Just[onp.ArrayND[InexactT]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[InexactT], int]: ...
@overload  # complex, complex, callback_type: {"pr_norm", "legacy"} | None = ...  (fallback)
def gmres(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...
@overload  # complex, complex, callback_type: {"x"}  (fallback)
def gmres(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: onp.ToInt | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # real, non-f32 real
def qmr(
    A: _ToLinearOperator[_ToFloat],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToFloat] | None = None,
    M2: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def qmr(
    A: _ToLinearOperator[_Inexact64T | to_integer],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToComplex] | None = None,
    M2: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def qmr(
    A: _ToLinearOperator[npc.inexact64 | to_integer],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToComplex] | None = None,
    M2: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # T, T | f32
def qmr[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToLinearOperator[InexactT],
    b: op.Just[onp.ArrayND[InexactT]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToComplex] | None = None,
    M2: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[InexactT], int]: ...
@overload  # complex, complex  (fallback)
def qmr(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToComplex] | None = None,
    M2: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...
