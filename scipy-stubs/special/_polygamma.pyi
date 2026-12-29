from typing import overload

import numpy as np
import optype as op
import optype.numpy as onp

from scipy._typing import XPArray

type _ToIntOrND = onp.ToInt | onp.ToIntND

#
@overload  # array API
def polygamma[ArrayT: XPArray](n: XPArray | op.JustInt, x: ArrayT) -> ArrayT: ...
@overload  # >=0d, >0d  (first for pyright)
def polygamma(n: _ToIntOrND, x: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...
@overload  # 0d, 0d
def polygamma(n: onp.ToInt, x: onp.ToFloat) -> onp.Array0D[np.float64]: ...
@overload  # fallback
def polygamma(n: _ToIntOrND, x: onp.ToFloat | onp.ToFloatND) -> onp.ArrayND[np.float64]: ...
