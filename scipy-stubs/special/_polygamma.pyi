from typing import overload

import numpy as np
import optype.numpy as onp

type _ToIntOrND = onp.ToInt | onp.ToIntND

#
@overload  # >=0d, >0d  (first for pyright)
def polygamma(n: _ToIntOrND, x: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...
@overload  # 0d, 0d
def polygamma(n: onp.ToInt, x: onp.ToFloat) -> onp.Array0D[np.float64]: ...
@overload  # fallback
def polygamma(n: _ToIntOrND, x: onp.ToFloat | onp.ToFloatND) -> onp.ArrayND[np.float64]: ...
