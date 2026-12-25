# defined in scipy/optimize/_biteopt/_biteopt.cpp

from _typeshed import Unused
from collections.abc import Callable
from typing import Any, SupportsIndex, SupportsInt
from typing_extensions import CapsuleType

import numpy as np
import optype.numpy as onp

def minimize(
    func: Callable[[onp.Array1D[np.float64]], onp.ToFloat],
    lb: onp.ToFloat1D,
    ub: onp.ToFloat1D,
    iter: SupportsInt | SupportsIndex,
    depth: SupportsInt | SupportsIndex,
    attc: SupportsInt | SupportsIndex,
    bit_generator: CapsuleType,
    f_min: onp.ToFloat,
    callback: Callable[[onp.Array1D[np.float64]], Unused] | None,
) -> dict[str, Any]: ...
