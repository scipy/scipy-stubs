from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import nnls

###
# nnls

_a: list[list[float]]
_b: list[float]
_py_f_2d: list[list[float]]
_maxiter: np.int64

assert_type(nnls(_a, _b), tuple[onp.Array1D[np.float64], float])
assert_type(nnls(_a, _py_f_2d), tuple[onp.Array1D[np.float64], float])
assert_type(nnls(_a, _b, maxiter=9), tuple[onp.Array1D[np.float64], float])
assert_type(nnls(_a, _b, maxiter=_maxiter), tuple[onp.Array1D[np.float64], float])
