from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import lsqr

_i64: np.int64
_f32: np.float32
_a: csr_array[np.float64]
_a_c: csr_array[np.complex128]
_b: onp.Array1D[np.float64]
_b_c: onp.Array1D[np.complex128]

# lsqr
assert_type(
    lsqr(_a, _b),
    tuple[
        onp.Array1D[np.float64],
        Literal[0, 1, 2, 3, 4, 5, 6, 7],
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        onp.Array1D[np.float64],
    ],
)
assert_type(lsqr(_a, _b_c)[0], onp.Array1D[np.complex128 | Any])
assert_type(lsqr(_a_c, _b)[0], onp.Array1D[np.complex128 | Any])
assert_type(lsqr(_a_c, _b_c)[0], onp.Array1D[np.complex128 | Any])
assert_type(lsqr(_a[:1], 3.0)[0], onp.Array1D[np.float64])
assert_type(lsqr(_a[:1], 3j)[0], onp.Array1D[np.complex128 | Any])
assert_type(lsqr(_a, _b, damp=_f32, atol=_f32, btol=_f32, iter_lim=_i64)[0], onp.Array1D[np.float64])
