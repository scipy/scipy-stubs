from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.linalg import expm
from scipy.sparse import csr_array
from scipy.sparse.linalg import funm_multiply_krylov

def _f_c128(A: onp.Array2D[np.complex128]) -> onp.ArrayND[np.complex128]: ...

_i64: np.int64
_f32: np.float32
_sp_f64: csr_array[np.float64]
_A_c: onp.Array2D[np.complex128]
_b_f32: onp.Array1D[np.float32]
_b_f: onp.Array1D[np.float64]
_b_c: onp.Array1D[np.complex128]

# funm_multiply_krylov
assert_type(funm_multiply_krylov(expm, _sp_f64, _b_f), onp.Array1D[np.float64])
assert_type(funm_multiply_krylov(expm, _sp_f64, _b_f32), onp.Array1D[np.float64 | Any])
assert_type(funm_multiply_krylov(_f_c128, _A_c, _b_c), onp.Array1D[np.complex128])
assert_type(
    funm_multiply_krylov(expm, _sp_f64, _b_f, t=_f32, atol=_f32, rtol=_f32, restart_every_m=_i64), onp.Array1D[np.float64]
)
