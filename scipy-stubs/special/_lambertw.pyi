from typing import overload

import numpy as np
import optype as op
import optype.numpy as onp

from ._ufuncs import _XPOrFloat
from scipy._typing import XPArray

__all__ = ["lambertw"]

@overload
def lambertw(z: onp.ToComplex, k: onp.ToInt = 0, tol: onp.ToFloat64 = 1e-8) -> np.complex128: ...
@overload  # array API
def lambertw[T1: XPArray, T2: XPArray](z: _XPOrFloat[T1], k: T2 | op.JustInt = 0, tol: float = 1e-8) -> T1 | T2: ...
@overload
def lambertw(z: onp.ToComplex, k: onp.ToIntND, tol: onp.ToFloat64 = 1e-8) -> onp.ArrayND[np.complex128]: ...
@overload
def lambertw(z: onp.ToComplexND, k: onp.ToInt | onp.ToIntND = 0, tol: onp.ToFloat64 = 1e-8) -> onp.ArrayND[np.complex128]: ...
