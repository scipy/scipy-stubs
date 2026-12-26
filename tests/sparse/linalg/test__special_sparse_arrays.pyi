from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array, dia_array
from scipy.sparse.linalg import LaplacianNd

_gs: tuple[int, int]
_gs_i64: tuple[np.int64, np.int64]

_lap_i8 = LaplacianNd(_gs)
assert_type(_lap_i8, LaplacianNd[np.int8])
assert_type(LaplacianNd(_gs_i64), LaplacianNd[np.int8])

_lap_f64 = LaplacianNd(_gs, dtype=np.dtype(np.float64))
assert_type(_lap_f64, LaplacianNd[np.float64])

_lap_any = LaplacianNd(_gs, dtype="float64")
assert_type(_lap_any, LaplacianNd[Any])

# methods
_lap: LaplacianNd[np.float64]
assert_type(_lap.eigenvalues(), onp.Array1D[np.float64])
assert_type(_lap.eigenvectors(), onp.Array2D[np.float64])
assert_type(_lap.toarray(), onp.Array2D[np.float64])
assert_type(_lap.tosparse(), dia_array[np.float64] | csr_array[np.float64])
