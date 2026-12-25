from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import tfqmr

_f32: np.float32
a_i: csr_array[np.int64]
a_f: csr_array[np.float64]
a_c: csr_array[np.complex128]
_a_c64: csr_array[np.complex64]
_b_i64: onp.Array1D[np.int64]
b_f: onp.Array1D[np.float64]
b_c: onp.Array1D[np.complex128]
_b_c64: onp.Array1D[np.complex64]

# tfqmr
assert_type(tfqmr(a_f, b_f), tuple[onp.Array1D[np.float64], int])
assert_type(tfqmr(a_c, b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(a_f, b_f, M=a_i), tuple[onp.Array1D[np.float64], int])
assert_type(tfqmr(a_c, b_c, M=a_f), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(a_f, b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(tfqmr(_a_c64, b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(_a_c64, _b_i64), tuple[onp.Array1D[np.complex64], int])
assert_type(tfqmr(_a_c64, b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(tfqmr(a_f, b_f, rtol=_f32, atol=_f32), tuple[onp.Array1D[np.float64], int])
