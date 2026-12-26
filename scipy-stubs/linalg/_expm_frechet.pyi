from typing import Any, Literal, Never, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

__all__ = ["expm_cond", "expm_frechet"]

###

type _Method = Literal["SPS", "blockEnlarge"]
type _AsF64ND = onp.ToArrayND[float, npc.floating64 | npc.integer32 | npc.integer64]

###

@overload  # array API
def expm_frechet[ArrayT: XPArray](
    A: ArrayT, E: XPArray, method: _Method | None = None, compute_expm: onp.ToTrue = True, check_finite: bool = True
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API
def expm_frechet[ArrayT: XPArray](
    A: ArrayT, E: XPArray, method: _Method | None = None, *, compute_expm: onp.ToFalse, check_finite: bool = True
) -> ArrayT: ...
@overload  # Nd T, Nd T
def expm_frechet[ScalarT: npc.inexact32 | npc.complexfloating128](
    A: onp.ArrayND[ScalarT],
    E: op.Just[onp.ArrayND[ScalarT]],
    method: _Method | None = None,
    compute_expm: onp.ToTrue = True,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[ScalarT], onp.ArrayND[ScalarT]]: ...
@overload  # ~f64, +float
def expm_frechet(
    A: _AsF64ND, E: onp.ToFloatND, method: _Method | None = None, compute_expm: onp.ToTrue = True, check_finite: bool = True
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload  # +complex, +complex
def expm_frechet(
    A: onp.ToComplexND,
    E: onp.ToComplexND,
    method: _Method | None = None,
    compute_expm: onp.ToTrue = True,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[Any], onp.ArrayND[Any]]: ...
@overload  # Nd T, Nd T, compute_expm=False
def expm_frechet[ScalarT: npc.inexact32 | npc.complexfloating128](
    A: onp.ArrayND[ScalarT],
    E: op.Just[onp.ArrayND[ScalarT]],
    method: _Method | None,
    compute_expm: onp.ToFalse,
    check_finite: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload  # ~f64, +float, compute_expm=False
def expm_frechet(
    A: _AsF64ND, E: onp.ToFloatND, method: _Method | None, compute_expm: onp.ToFalse, check_finite: bool = True
) -> onp.ArrayND[np.float64]: ...
@overload  # +complex, +complex, compute_expm=False
def expm_frechet(
    A: onp.ToComplexND, E: onp.ToComplexND, method: _Method | None, compute_expm: onp.ToFalse, check_finite: bool = True
) -> onp.ArrayND[Any]: ...
@overload  # Nd T, Nd T, compute_expm=False (keyword)
def expm_frechet[ScalarT: npc.inexact32 | npc.complexfloating128](
    A: onp.ArrayND[ScalarT],
    E: op.Just[onp.ArrayND[ScalarT]],
    method: _Method | None = None,
    *,
    compute_expm: onp.ToFalse,
    check_finite: bool = True,
) -> onp.ArrayND[ScalarT]: ...
@overload  # ~f64, +float, compute_expm=False (keyword)
def expm_frechet(
    A: _AsF64ND, E: onp.ToFloatND, method: _Method | None = None, *, compute_expm: onp.ToFalse, check_finite: bool = True
) -> onp.ArrayND[np.float64]: ...
@overload  # +complex, +complex, compute_expm=False (keyword)
def expm_frechet(
    A: onp.ToComplexND, E: onp.ToComplexND, method: _Method | None = None, *, compute_expm: onp.ToFalse, check_finite: bool = True
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def expm_cond[ArrayT: XPArray](A: ArrayT, check_finite: bool = True) -> ArrayT: ...
@overload  # ?d  (workaround)
def expm_cond(A: onp.ArrayND[npc.number, tuple[Never, Never, Never, Never]], check_finite: bool = True) -> np.float64 | Any: ...
@overload  # 2d ~float64 | ~complex128
def expm_cond(A: onp.ToArrayStrict2D[complex, npc.inexact64 | npc.integer], check_finite: bool = True) -> np.float64: ...
@overload  # 2d ~float32 | ~complex64
def expm_cond(A: onp.ToArrayStrict2D[npc.inexact32, npc.inexact32], check_finite: bool = True) -> np.float32: ...
@overload  # 3d
def expm_cond(A: onp.ToComplexStrict3D, check_finite: bool = True) -> onp.Array1D[np.float64 | Any]: ...
@overload  # Nd
def expm_cond(A: onp.ToComplexND, check_finite: bool = True) -> np.float64 | Any: ...
