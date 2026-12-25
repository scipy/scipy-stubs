from typing import overload

import numpy as np
import optype.numpy as onp

type _Float1D = onp.Array1D[np.float64]

#
@overload
def gauss_legendre(n: onp.ToInt, mu: onp.ToFalse = False) -> tuple[_Float1D, _Float1D]: ...  # undocumented
@overload
def gauss_legendre(n: onp.ToInt, mu: onp.ToTrue) -> tuple[_Float1D, _Float1D, float]: ...  # undocumented
