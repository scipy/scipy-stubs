from typing import Literal, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import lsmr

a: csr_array[np.float64]
a_c: csr_array[np.complex128]
b: onp.Array1D[np.float64]
b_c: onp.Array1D[np.complex128]

# lsmr
assert_type(lsmr(a, b), tuple[onp.Array1D[np.float64], Literal[0, 1, 2, 3, 4, 5, 6, 7], int, float, float, float, float, float])
assert_type(
    lsmr(a, b_c), tuple[onp.Array1D[np.complex128], Literal[0, 1, 2, 3, 4, 5, 6, 7], int, float, float, float, float, float]
)
assert_type(
    lsmr(a_c, b_c), tuple[onp.Array1D[np.complex128], Literal[0, 1, 2, 3, 4, 5, 6, 7], int, float, float, float, float, float]
)
assert_type(lsmr(a[:1], 3.0)[0], onp.Array1D[np.float64])
assert_type(lsmr(a[:1], 3j)[0], onp.Array1D[np.complex128])
