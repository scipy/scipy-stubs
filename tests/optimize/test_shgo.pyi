from collections.abc import Callable, Iterable
from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import Bounds, shgo
from scipy.optimize._shgo import OptimizeResult

###

def _obj(x: onp.Array1D[np.float64]) -> float: ...
def _obj_1d(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _callback(x: onp.Array1D[np.float64]) -> bool: ...
def _mapper(func: Callable[[onp.Array1D[np.float64]], float], iterable: Iterable[onp.Array1D[np.float64]]) -> list[float]: ...
def _obj_jac(x: onp.Array1D[np.float64]) -> tuple[float, onp.Array1D[np.float64]]: ...
def _obj_1d_jac(x: onp.Array1D[np.float64]) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...

_i64: np.int64
_f64_2d: onp.Array2D[np.float64]
_kwargs: dict[str, str]
_options: dict[str, bool]

###

assert_type(shgo(_obj, bounds=[(-5.0, 5.0), (-2.0, 2.0)]), OptimizeResult)
assert_type(shgo(_obj, bounds=((-5.0, 5.0), (-2.0, 2.0))), OptimizeResult)
assert_type(shgo(_obj, bounds=[(-5, 5), (-2, 2)]), OptimizeResult)
assert_type(shgo(_obj, bounds=[(None, None), (None, None)]), OptimizeResult)
assert_type(shgo(_obj, bounds=[(0.0, None), (None, 1.0)]), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, n=None, iters=None), OptimizeResult)
assert_type(shgo(_obj, bounds=Bounds([-5.0], [5.0])), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, options={"maxtime": 1.0}), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, options=_options), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, minimizer_kwargs={"jac": None, "bounds": None}), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, minimizer_kwargs=_kwargs), OptimizeResult)
assert_type(shgo(_obj_jac, bounds=_f64_2d, options={"jac": True}), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, options={"hess": _obj}), OptimizeResult)
assert_type(shgo(_obj_jac, bounds=_f64_2d, options=_options), OptimizeResult)

assert_type(shgo(_obj_1d, bounds=_f64_2d), OptimizeResult)
assert_type(shgo(lambda x: x[0], bounds=_f64_2d), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, callback=_callback), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, options={"jac": _obj}), OptimizeResult)
assert_type(shgo(_obj_1d_jac, bounds=_f64_2d, options={"jac": True}), OptimizeResult)
assert_type(shgo(_obj_1d_jac, bounds=_f64_2d, minimizer_kwargs={"jac": True}), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, n=_i64, iters=_i64), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, options={"hessp": lambda x, p: p}), OptimizeResult)
assert_type(shgo(_obj, bounds=_f64_2d, workers=_mapper), OptimizeResult)
