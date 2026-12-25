from _typeshed import Unused
from collections.abc import Callable
from typing import Any, Literal, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["bicg", "bicgstab", "cg", "cgs", "gmres", "qmr"]

###

type _Float = np.float32 | np.float64
type _Complex = np.complex64 | np.complex128

type _ToInt = npc.integer | np.bool
type _ToFloat = _Float | _ToInt
type _ToComplex = _Complex | _ToFloat

type _AsF64_1D = onp.ToArray1D[float, _ToInt | np.float16 | np.float64 | npc.floating80]

type _ToLinearOperator[_ScalarT: npc.number | np.bool] = onp.CanArrayND[_ScalarT] | _spbase[_ScalarT] | LinearOperator[_ScalarT]

type _Callback[_ScalarT: npc.number | np.bool] = Callable[[onp.Array1D[_ScalarT]], Unused]

_Inexact64T = TypeVar("_Inexact64T", bound=np.float64 | np.complex128, default=np.float64)

###

# mypy false positive
# mypy: disable-error-code=overload-overlap

@overload  # f32, non-f32 real
def bicg(
    A: _ToLinearOperator[np.float32],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback[np.float64] | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def bicg(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def bicg(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[np.complex128] | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def bicg[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Inexact32T] | None = None,
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def bicg(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Any] | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # f32, non-f32 real
def bicgstab(
    A: _ToLinearOperator[np.float32],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback[np.float64] | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def bicgstab(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def bicgstab(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[np.complex128] | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def bicgstab[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Inexact32T] | None = None,
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def bicgstab(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Any] | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # f32, non-f32 real
def cg(
    A: _ToLinearOperator[np.float32],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback[np.float64] | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def cg(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def cg(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[np.complex128] | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def cg[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Inexact32T] | None = None,
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def cg(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Any] | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # f32, non-f32 real
def cgs(
    A: _ToLinearOperator[np.float32],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback[np.float64] | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def cgs(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def cgs(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[np.complex128] | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def cgs[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Inexact32T] | None = None,
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def cgs(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Any] | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # f32, non-f32 real, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres(
    A: _ToLinearOperator[np.float32],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f32, non-f32 real, callback_type: {"x"}
def gmres(
    A: _ToLinearOperator[np.float32],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback[np.float64] | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, real, callback_type: {"x"}
def gmres(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f64 | c128 | int, complex, callback_type: {"x"}
def gmres(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[np.complex128] | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32, callback_type: {"pr_norm", "legacy"} | None = ...
def gmres[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[float], Unused] | Callable[[np.float64], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy"] | None = "pr_norm",
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # f32 | c64, same or f32, callback_type: {"x"}
def gmres[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Inexact32T] | None = None,
    callback_type: Literal["x"],
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
def gmres(
    A: _ToLinearOperator[_ToComplex],
    b: onp.ToComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _ToLinearOperator[_ToComplex] | None = None,
    callback: Callable[[Any], Unused] | None = None,
    callback_type: Literal["pr_norm", "legacy", "x"] | None = "pr_norm",
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...

#
@overload  # f32, non-f32 real
def qmr(
    A: _ToLinearOperator[np.float32],
    b: _AsF64_1D,
    x0: onp.ToFloat1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToFloat] | None = None,
    M2: _ToLinearOperator[_ToFloat] | None = None,
    callback: _Callback[np.float64] | None = None,
) -> tuple[onp.Array1D[np.float64], int]: ...
@overload  # f64 | c128 | int, real
def qmr(
    A: _ToLinearOperator[_Inexact64T | _ToInt],
    b: onp.ToFloat1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToComplex] | None = None,
    M2: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[_Inexact64T] | None = None,
) -> tuple[onp.Array1D[_Inexact64T], int]: ...
@overload  # f64 | c128 | int, complex
def qmr(
    A: _ToLinearOperator[np.float64 | np.complex128 | _ToInt],
    b: onp.ToJustComplex1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToComplex] | None = None,
    M2: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[np.complex128] | None = None,
) -> tuple[onp.Array1D[np.complex128], int]: ...
@overload  # f32 | c64, same or f32
def qmr[Inexact32T: np.float32 | np.complex64](
    A: _ToLinearOperator[Inexact32T],
    b: op.Just[onp.ArrayND[Inexact32T]] | onp.ToJustFloat32_1D,
    x0: onp.ToComplex1D | None = None,
    *,
    rtol: onp.ToFloat = 1e-5,
    atol: onp.ToFloat = 0.0,
    maxiter: int | None = None,
    M1: _ToLinearOperator[_ToComplex] | None = None,
    M2: _ToLinearOperator[_ToComplex] | None = None,
    callback: _Callback[Inexact32T] | None = None,
) -> tuple[onp.Array1D[Inexact32T], int]: ...
@overload  # fallback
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
    callback: _Callback[Any] | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], int]: ...
