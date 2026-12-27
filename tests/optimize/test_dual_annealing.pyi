from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import dual_annealing

###

def _obj(x: onp.Array1D[np.float64]) -> float: ...
def _obj_f64(x: onp.Array1D[np.float64]) -> np.float64: ...
def _obj_f64_nd(x: onp.Array1D[np.float64]) -> onp.ArrayND[np.float64]: ...
def _obj_0d_or_nd(x: onp.Array1D[np.float64]) -> float | onp.ArrayND[np.float64]: ...
def _callback(x: onp.Array1D[np.float64], f: float, context: int) -> np.bool: ...
def _callback_f64(x: onp.Array1D[np.float64], f: np.float64, context: int) -> None: ...

_i64: np.int64
_f64_2d: onp.Array2D[np.float64]
_kwargs: dict[str, str]

###

_res = dual_annealing(_obj, bounds=_f64_2d)
assert_type(_res.x, onp.Array1D[np.float64])
assert_type(_res.fun, float)
assert_type(_res.status, int)
assert_type(_res.success, bool)
assert_type(_res.message, list[str])
assert_type(_res.nit, int)
assert_type(_res.nfev, int)
assert_type(_res.njev, int)
assert_type(_res.nhev, int)

assert_type(dual_annealing(_obj_f64, _f64_2d).fun, np.float64)
assert_type(dual_annealing(_obj_f64, _f64_2d, minimizer_kwargs=_kwargs).fun, np.float64)

assert_type(dual_annealing(_obj, _f64_2d, seed=0).x, onp.Array1D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(dual_annealing(lambda x: x[0], _f64_2d).x, onp.Array1D[np.float64])
assert_type(dual_annealing(_obj, _f64_2d, callback=_callback).x, onp.Array1D[np.float64])
assert_type(dual_annealing(_obj_f64, _f64_2d, callback=_callback_f64).x, onp.Array1D[np.float64])
assert_type(dual_annealing(_obj, _f64_2d, maxiter=_i64).x, onp.Array1D[np.float64])
assert_type(dual_annealing(_obj_f64_nd, _f64_2d).fun, np.float64 | Any)
assert_type(dual_annealing(_obj_0d_or_nd, _f64_2d).fun, np.float64 | Any)
