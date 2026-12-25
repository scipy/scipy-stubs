from _typeshed import Unused
from collections.abc import Callable, Sequence
from typing import Concatenate, Literal

import numpy as np
import optype.numpy as onp

__all__ = ["fmin_cobyla"]

###

type _Constraint = Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D]

###

def fmin_cobyla(
    func: (
        Callable[Concatenate[onp.Array1D[np.float64], ...], onp.ToFloat | onp.ToFloat1D]
        # workaround for https://github.com/python/mypy/issues/22723
        | Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D]
    ),
    x0: onp.ToFloat1D,
    cons: _Constraint | Sequence[_Constraint],
    args: tuple[object, ...] = (),
    consargs: tuple[object, ...] | None = None,
    rhobeg: onp.ToFloat = 1.0,
    rhoend: onp.ToFloat = 0.0001,
    maxfun: onp.ToInt = 1000,
    disp: Literal[0, 1, 2, 3] | bool | None = None,
    catol: onp.ToFloat = 0.0002,
    *,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None = None,
) -> onp.Array1D[np.float64]: ...
