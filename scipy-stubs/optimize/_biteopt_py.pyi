from _typeshed import Unused
from collections.abc import Callable

import numpy as np
import optype.numpy as onp

from ._constraints import Bounds
from ._optimize import OptimizeResult as _OptimizeResult
from scipy._typing import Fn1

__all__ = ["biteopt"]

###

class OptimizeResult(_OptimizeResult):
    x: onp.Array1D[np.float64]
    fun: float
    nfev: int
    success: bool
    status: int
    message: str

def biteopt(
    func: Fn1[onp.Array1D[np.float64], onp.ToFloat | onp.ToFloat1D],
    bounds: onp.ToFloat2D | Bounds,
    *,
    args: tuple[object, ...] = (),
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
    maxfun: onp.ToJustInt | None = None,
    depth: onp.ToJustInt = 1,
    f_min: onp.ToFloat = ...,
    rng: onp.random.ToRNG | None = None,
) -> OptimizeResult: ...
