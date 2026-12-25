from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.sparse import csr_array, dia_array
from scipy.sparse.linalg import LaplacianNd

gs: tuple[int, int]
gs_i64: tuple[np.int64, np.int64]

lap_i8 = LaplacianNd(gs)
assert_type(lap_i8, LaplacianNd[np.int8])
assert_type(LaplacianNd(gs_i64), LaplacianNd[np.int8])

lap_f64 = LaplacianNd(gs, dtype=np.dtype(np.float64))
assert_type(lap_f64, LaplacianNd[np.float64])

lap_any = LaplacianNd(gs, dtype="float64")
assert_type(lap_any, LaplacianNd[Any])

# methods
lap: LaplacianNd[np.float64]
assert_type(lap.eigenvalues(), onp.Array1D[np.float64])
assert_type(lap.eigenvectors(), onp.Array2D[np.float64])
assert_type(lap.toarray(), onp.Array2D[np.float64])
assert_type(lap.tosparse(), dia_array[np.float64] | csr_array[np.float64])
