from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import Bounds, lsq_linear

###
# lsq_linear

_A: list[list[float]]
_b: list[float]
_bounds_2d: onp.Array2D[np.float64]
_tol: np.float32
_max_iter: np.int64

_res = lsq_linear(_A, _b)
assert_type(_res.x, onp.Array1D[np.float64])
assert_type(_res.fun, onp.Array1D[np.float64])
assert_type(_res.cost, np.float64 | Any)
assert_type(_res.optimality, np.float64 | Any)
assert_type(_res.active_mask, onp.Array1D[np.intp | np.float64])
assert_type(_res.unbounded_sol[0], onp.Array1D[np.float64])
assert_type(_res.nit, int)
assert_type(_res.status, Literal[-1, 0, 1, 2, 3])
assert_type(_res.message, str)
assert_type(_res.success, bool)

assert_type(lsq_linear(_A, _b, method="bvls").x, onp.Array1D[np.float64])
assert_type(lsq_linear(_A, _b, tol=_tol, max_iter=_max_iter).x, onp.Array1D[np.float64])
assert_type(lsq_linear(_A, _b, bounds=Bounds([0.0, 0.0], [1.0, 1.0])).x, onp.Array1D[np.float64])
assert_type(lsq_linear(_A, _b, bounds=_bounds_2d).x, onp.Array1D[np.float64])
