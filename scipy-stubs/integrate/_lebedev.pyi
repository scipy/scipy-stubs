from _typeshed import Incomplete
from types import ModuleType
from typing import Literal, overload

import numpy as np
import optype.numpy as onp

__all__ = ["lebedev_rule"]

@overload
def lebedev_rule(
    n: onp.ToJustInt, *, xp: None = None, device: Literal["cpu"] | None = None
) -> tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]]: ...
@overload
def lebedev_rule(n: onp.ToJustInt, *, xp: ModuleType, device: object | None = None) -> Incomplete: ...
