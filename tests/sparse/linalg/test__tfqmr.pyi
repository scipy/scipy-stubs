from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import tfqmr

_f32: np.float32
_a_i: csr_array[np.int64]
_a_f: csr_array[np.float64]
_a_c: csr_array[np.complex128]
_a_c64: csr_array[np.complex64]
_b_i64: onp.Array1D[np.int64]
_b_f: onp.Array1D[np.float64]
_b_c: onp.Array1D[np.complex128]
_b_c64: onp.Array1D[np.complex64]

# tfqmr
assert_type(tfqmr(_a_f, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(tfqmr(_a_c, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(_a_f, _b_f, M=_a_i), tuple[onp.Array1D[np.float64], int])
assert_type(tfqmr(_a_c, _b_c, M=_a_f), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(_a_f, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(tfqmr(_a_c64, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(tfqmr(_a_c64, _b_i64), tuple[onp.Array1D[np.complex64], int])
assert_type(tfqmr(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(tfqmr(_a_f, _b_f, rtol=_f32, atol=_f32), tuple[onp.Array1D[np.float64], int])
