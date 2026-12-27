from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import direct

###
# direct

def _func(x: onp.Array1D[np.float64]) -> float: ...
def _func_1d(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _callback(xk: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _callback_py_f(xk: list[float]) -> None: ...

_bounds_2d: onp.Array2D[np.float64]

direct(_func, bounds=((0.0, 1.0), (0.0, 1.0)))
direct(_func, bounds=[[0.0, 1.0], [0.0, 1.0]])
direct(_func, bounds=[(0, 1), (0, 1)])
direct(_func, bounds=_bounds_2d)

_res = direct(_func, bounds=[(0.0, 1.0), (0.0, 1.0)])
assert_type(_res.x, onp.Array1D[np.float64])
assert_type(_res.fun, float | np.float64)
assert_type(_res.status, int)
assert_type(_res.success, bool)
assert_type(_res.message, str)
assert_type(_res.nfev, int)
assert_type(_res.nit, int)

assert_type(direct(_func_1d, _bounds_2d).fun, float | np.float64)
assert_type(direct(lambda x: x[0], _bounds_2d).x, onp.Array1D[np.float64])
assert_type(direct(_func, _bounds_2d, callback=_callback).x, onp.Array1D[np.float64])
assert_type(direct(_func, _bounds_2d, callback=_callback_py_f).x, onp.Array1D[np.float64])
