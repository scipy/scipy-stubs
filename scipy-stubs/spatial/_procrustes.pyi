from typing import overload

import numpy as np
import optype.numpy as onp

from scipy._typing import XPArray

__all__ = ["procrustes"]

@overload  # array API
def procrustes[ArrayT: XPArray](data1: ArrayT, data2: XPArray) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload
def procrustes(
    data1: onp.ToFloat2D, data2: onp.ToFloat2D
) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], np.float64]: ...
