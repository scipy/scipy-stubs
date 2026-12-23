from typing import overload

import numpy as np
import optype.numpy as onp

type _ToIntOrND = onp.ToInt | onp.ToIntND
type _ToFloatOrND = onp.ToFloat | onp.ToFloatND

#
@overload
def polygamma(n: onp.ToInt, x: onp.ToFloat) -> onp.Array0D[np.float64]: ...
@overload
def polygamma(n: _ToIntOrND, x: _ToFloatOrND) -> onp.ArrayND[np.float64]: ...
