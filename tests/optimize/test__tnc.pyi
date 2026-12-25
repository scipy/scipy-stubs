from typing import Literal, assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import fmin_tnc

###
# fmin_tnc

def _func(x: onp.Array1D[np.float64]) -> float: ...
def _fgrad(x: onp.Array1D[np.float64]) -> tuple[float, onp.Array1D[np.float64]]: ...
def _fgrad_1d(x: onp.Array1D[np.float64]) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
def _grad(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _callback(x: onp.Array1D[np.float64]) -> bool: ...

_x0: list[float]
_bounds: list[list[float | None]]
_f64_2d: onp.Array2D[np.float64]

assert_type(fmin_tnc(_func, _x0)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_func, _x0)[1], int)
assert_type(fmin_tnc(_func, _x0)[2], Literal[-1, 0, 1, 2, 3, 4, 5, 6, 7])
assert_type(fmin_tnc(_fgrad, _x0)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_fgrad_1d, _x0)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_fgrad, _x0, disp=5)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_func, _x0, _grad)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_func, _x0, _grad, bounds=_bounds)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_func, _x0, _grad, bounds=_f64_2d)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_grad, _x0, _grad)[0], onp.Array1D[np.float64])
assert_type(fmin_tnc(_func, _x0, _grad, callback=_callback)[0], onp.Array1D[np.float64])
