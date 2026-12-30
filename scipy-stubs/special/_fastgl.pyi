from typing import overload

import optype.numpy as onp

from scipy._typing import Float1D

#
@overload
def gauss_legendre(n: onp.ToInt, mu: onp.ToFalse = False) -> tuple[Float1D, Float1D]: ...  # undocumented
@overload
def gauss_legendre(n: onp.ToInt, mu: onp.ToTrue) -> tuple[Float1D, Float1D, float]: ...  # undocumented
