from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import lgmres

_i64: np.int64
a_f: csr_array[np.float64]
a_c: csr_array[np.complex128]
_a_c64: csr_array[np.complex64]
b_f: onp.Array1D[np.float64]
b_c: onp.Array1D[np.complex128]
_b_c64: onp.Array1D[np.complex64]
v_i: onp.Array1D[np.int64]
outer_v_f: list[tuple[onp.Array1D[np.float64], onp.Array1D[np.float64] | None]]

# lgmres
assert_type(lgmres(a_f, b_f), tuple[onp.Array1D[np.float64], int])
assert_type(lgmres(a_c, b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(a_c, b_c, M=a_f), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(a_f, b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(lgmres(_a_c64, b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(lgmres(a_f, b_f, outer_v=[(v_i, None), (b_f, None)]), tuple[onp.Array1D[np.float64], int])
assert_type(lgmres(a_c, b_c, outer_v=outer_v_f), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(a_f, b_f, inner_m=_i64, outer_k=_i64), tuple[onp.Array1D[np.float64], int])
