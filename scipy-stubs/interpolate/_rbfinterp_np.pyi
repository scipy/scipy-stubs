from _typeshed import Unused

import numpy as np
import optype.numpy as onp

from scipy._lib._ccallback import LowLevelCallable
from scipy._typing import Float1D, Float2D
from scipy.linalg.blas import _FortranFunction  # type-check-only

###

type _Int2D = onp.Array2D[np.int64]

###

dsysv: _FortranFunction = ...

def _build_evaluation_coefficients(
    x: Float2D,
    y: Float2D,
    kernel: str | LowLevelCallable,
    epsilon: float,
    powers: _Int2D,
    shift: Float1D,
    scale: Float1D,
    xp: Unused,
) -> Float2D: ...

#
def polynomial_matrix(x: Float2D, powers: _Int2D, xp: Unused) -> Float2D: ...

#
def _monomial_powers(ndim: int, degree: int, xp: Unused, device: Unused = None) -> _Int2D: ...

#
def _build_system(
    y: Float2D, d: Float2D, smoothing: Float1D, kernel: str | LowLevelCallable, epsilon: float, powers: _Int2D, xp: Unused
) -> tuple[Float2D, Float2D, Float1D, Float1D]: ...

#
def _build_and_solve_system(
    y: Float2D, d: Float2D, smoothing: Float1D, kernel: str | LowLevelCallable, epsilon: float, powers: _Int2D, xp: Unused
) -> tuple[Float2D, Float1D, Float1D]: ...

#
def compute_interpolation(
    x: Float2D,
    y: Float2D,
    kernel: str | LowLevelCallable,
    epsilon: float,
    powers: _Int2D,
    shift: Float1D,
    scale: Float1D,
    coeffs: Float2D,
    xp: Unused,
) -> Float2D: ...
