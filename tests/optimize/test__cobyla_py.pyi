from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import fmin_cobyla

###
# fmin_cobyla

def _func(x: onp.Array1D[np.float64]) -> float: ...
def _func_1d(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _con(x: onp.Array1D[np.float64]) -> float: ...
def _con_args(x: onp.Array1D[np.float64], a: float) -> float: ...

_i64_1d: onp.Array1D[np.int64]

assert_type(fmin_cobyla(_func, [0.5, 0.5], [_con]), onp.Array1D[np.float64])
assert_type(fmin_cobyla(_func, [0.5, 0.5], _con), onp.Array1D[np.float64])
assert_type(fmin_cobyla(_func, [0.5, 0.5], _con, disp=False), onp.Array1D[np.float64])
assert_type(fmin_cobyla(_func, _i64_1d, _con), onp.Array1D[np.float64])

assert_type(fmin_cobyla(_func_1d, [0.5], _con), onp.Array1D[np.float64])
assert_type(fmin_cobyla(lambda x: x[0], [0.5, 0.5], _con), onp.Array1D[np.float64])
assert_type(fmin_cobyla(_func, [0.5, 0.5], _con_args, consargs=(1.0,)), onp.Array1D[np.float64])
assert_type(fmin_cobyla(_func, [0.5, 0.5], [_con_args], consargs=(1.0,)), onp.Array1D[np.float64])
