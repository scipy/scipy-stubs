from typing import Literal, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.optimize import fmin_slsqp

_bounds: list[list[float | None]]
_f64_0d: onp.Array0D[np.float64]
_f64_2d: onp.Array2D[np.float64]

def _func(x: onp.Array1D[np.float64]) -> float: ...
def _func_1d(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _func_args(x: onp.Array1D[np.float64], a: float) -> float: ...

###
# fmin_slsqp

assert_type(fmin_slsqp(_func, [0.5, 0.5]), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5, 0.5], iprint=False), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5, 0.5], bounds=_bounds), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5, 0.5], bounds=_f64_2d), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5], bounds=[(None, _f64_0d)]), onp.Array1D[np.float64])

assert_type(fmin_slsqp(_func, [0.5, 0.5], full_output=True)[0], onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5, 0.5], full_output=True)[1], float | np.float64)
assert_type(fmin_slsqp(_func, [0.5, 0.5], full_output=True)[2], int)
assert_type(fmin_slsqp(_func, [0.5, 0.5], full_output=True)[3], Literal[-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
assert_subtype[str](fmin_slsqp(_func, [0.5, 0.5], full_output=True)[4])
assert_type(fmin_slsqp(_func, [0.5, 0.5], iprint=False, full_output=True)[0], onp.Array1D[np.float64])

assert_type(fmin_slsqp(_func_1d, [0.5]), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func_1d, [0.5], full_output=True)[1], float | np.float64)
assert_type(fmin_slsqp(lambda x: x[0], [0.5, 0.5]), onp.Array1D[np.float64])

assert_type(fmin_slsqp(_func, [0.5, 0.5], eqcons=[_func_1d]), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5, 0.5], f_ieqcons=_func, fprime_ieqcons=_func_1d), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func_args, [0.5, 0.5], eqcons=[_func_args], args=(1.0,)), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5], fprime=_func), onp.Array1D[np.float64])
assert_type(fmin_slsqp(_func, [0.5], f_ieqcons=_func, fprime_ieqcons=_func), onp.Array1D[np.float64])
