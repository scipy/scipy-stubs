from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import onenormest

_i64: np.int64
_a: csr_array[np.float64]
_a_c: csr_array[np.complex128]

# onenormest
assert_type(onenormest(_a), np.float64)
assert_type(onenormest(_a, 2, 5, False, True), tuple[np.float64, onp.Array1D[np.float64 | Any]])
assert_type(onenormest(_a, compute_w=True), tuple[np.float64, onp.Array1D[np.float64 | Any]])
assert_type(onenormest(_a, 2, 5, True, False), tuple[np.float64, onp.Array1D[np.float64]])
assert_type(onenormest(_a, compute_v=True), tuple[np.float64, onp.Array1D[np.float64]])
assert_type(onenormest(_a, 2, 5, True, True), tuple[np.float64, onp.Array1D[np.float64], onp.Array1D[np.float64 | Any]])
assert_type(
    onenormest(_a, compute_v=True, compute_w=True), tuple[np.float64, onp.Array1D[np.float64], onp.Array1D[np.float64 | Any]]
)
assert_type(onenormest(_a_c, compute_w=True), tuple[np.float64, onp.Array1D[np.float64 | Any]])
assert_type(onenormest(_a, _i64, _i64), np.float64)
