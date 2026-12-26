from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import gcrotmk

_i64: np.int64
_a_f: csr_array[np.float64]
_a_c: csr_array[np.complex128]
_a_c64: csr_array[np.complex64]
_b_f: onp.Array1D[np.float64]
_b_c: onp.Array1D[np.complex128]
_b_c64: onp.Array1D[np.complex64]
_cu_f: list[tuple[onp.Array1D[np.float64] | None, onp.Array1D[np.float64]]]

# gcrotmk
assert_type(gcrotmk(_a_f, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(gcrotmk(_a_f, _b_f, truncate="smallest"), tuple[onp.Array1D[np.float64], int])
assert_type(gcrotmk(_a_c, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(gcrotmk(_a_c, _b_c, M=_a_f), tuple[onp.Array1D[np.complex128], int])
assert_type(gcrotmk(_a_f, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(gcrotmk(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(gcrotmk(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(gcrotmk(_a_f, _b_f, CU=_cu_f), tuple[onp.Array1D[np.float64], int])
assert_type(gcrotmk(_a_c, _b_c, CU=_cu_f), tuple[onp.Array1D[np.complex128], int])
assert_type(gcrotmk(_a_f, _b_f, maxiter=_i64, m=_i64, k=_i64), tuple[onp.Array1D[np.float64], int])
