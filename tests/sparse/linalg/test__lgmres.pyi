from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import lgmres

_i64: np.int64
_a_f: csr_array[np.float64]
_a_c: csr_array[np.complex128]
_a_c64: csr_array[np.complex64]
_b_f: onp.Array1D[np.float64]
_b_c: onp.Array1D[np.complex128]
_b_c64: onp.Array1D[np.complex64]
_v_i: onp.Array1D[np.int64]
_outer_v_f: list[tuple[onp.Array1D[np.float64], onp.Array1D[np.float64] | None]]

# lgmres
assert_type(lgmres(_a_f, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(lgmres(_a_c, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(_a_c, _b_c, M=_a_f), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(_a_f, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(lgmres(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(lgmres(_a_f, _b_f, outer_v=[(_v_i, None), (_b_f, None)]), tuple[onp.Array1D[np.float64], int])
assert_type(lgmres(_a_c, _b_c, outer_v=_outer_v_f), tuple[onp.Array1D[np.complex128], int])
assert_type(lgmres(_a_f, _b_f, inner_m=_i64, outer_k=_i64), tuple[onp.Array1D[np.float64], int])
