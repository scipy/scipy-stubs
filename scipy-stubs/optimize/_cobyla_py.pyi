from _typeshed import Unused
from collections.abc import Callable, Sequence
from typing import Concatenate, Literal

import numpy as np
import optype.numpy as onp

__all__ = ["fmin_cobyla"]

###

type _Fun = Callable[Concatenate[onp.Array1D[np.float64], ...], onp.ToFloat | onp.ToFloat1D]
# workaround for https://github.com/python/mypy/issues/22723
type _Fun1 = _Fun | Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D]

###

def fmin_cobyla(
    func: _Fun1,
    x0: onp.ToFloat1D,
    cons: _Fun1 | Sequence[_Fun],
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
