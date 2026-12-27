from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import basinhopping

###

def _fn_f64_1d(x: onp.Array1D[np.float64]) -> float: ...
def _fn_f64_1d_vec(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _callback_bool(x: onp.Array1D[np.float64], f: float, accept: bool) -> np.bool: ...
def _fn_f64_1d_jac(x: onp.Array1D[np.float64]) -> tuple[float, onp.Array1D[np.float64]]: ...
def _callback(x: onp.Array1D[np.float64]) -> None: ...
def _fn_f64_1d_vec_jac(x: onp.Array1D[np.float64]) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
def _step_f64_1d(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _accept(f_new: float, x_new: onp.Array1D[np.float64], f_old: float, x_old: onp.Array1D[np.float64]) -> np.bool: ...

_i64: np.int64
_f64_1d: onp.Array1D[np.float64]
_kwargs: dict[str, str]
_kwargs_jac: dict[str, str | bool]

###

assert_type(basinhopping(_fn_f64_1d, 1.0).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d, _f64_1d).success, bool)
assert_type(basinhopping(_fn_f64_1d, _f64_1d).nit, int)
assert_type(basinhopping(_fn_f64_1d, _f64_1d).message, list[str])
assert_type(basinhopping(_fn_f64_1d, _f64_1d).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d, _f64_1d).fun, float | np.float64)
assert_type(basinhopping(_fn_f64_1d, _f64_1d).minimization_failures, int)
assert_type(basinhopping(_fn_f64_1d, _f64_1d).lowest_optimization_result.status, int)

assert_type(basinhopping(_fn_f64_1d, _f64_1d, callback=_callback_bool).x, onp.Array1D[np.float64])

# https://github.com/scipy/scipy-stubs/issues/1730
assert_type(basinhopping(_fn_f64_1d, _f64_1d, minimizer_kwargs={"args": (1, 2)}).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d, _f64_1d, minimizer_kwargs={"bounds": [(0, 1)]}).x, onp.Array1D[np.float64])

# https://github.com/scipy/scipy-stubs/issues/1733
assert_type(basinhopping(_fn_f64_1d, _f64_1d, minimizer_kwargs={"jac": False}).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d_jac, _f64_1d, minimizer_kwargs={"jac": True}).x, onp.Array1D[np.float64])

assert_type(basinhopping(_fn_f64_1d, _f64_1d, minimizer_kwargs={"jac": None, "bounds": None}).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d, _f64_1d, minimizer_kwargs={"callback": _callback}).x, onp.Array1D[np.float64])

assert_type(basinhopping(_fn_f64_1d, _f64_1d, take_step=_step_f64_1d).x, onp.Array1D[np.float64])
assert_type(
    basinhopping(_fn_f64_1d_jac, _f64_1d, minimizer_kwargs={"jac": True}, take_step=_step_f64_1d).x, onp.Array1D[np.float64]
)
assert_type(basinhopping(_fn_f64_1d, _f64_1d, accept_test=_accept).x, onp.Array1D[np.float64])

assert_type(basinhopping(_fn_f64_1d, _f64_1d, seed=0).x, onp.Array1D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(basinhopping(lambda x: x[0], _f64_1d).x, onp.Array1D[np.float64])

assert_type(basinhopping(_fn_f64_1d, _f64_1d, minimizer_kwargs=_kwargs).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d_jac, _f64_1d, minimizer_kwargs=_kwargs_jac).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d_vec, _f64_1d).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d_vec_jac, _f64_1d, minimizer_kwargs={"jac": True}).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d, _f64_1d, _i64, interval=_i64, niter_success=_i64).x, onp.Array1D[np.float64])
assert_type(basinhopping(_fn_f64_1d, _f64_1d, minimizer_kwargs={"jac": _fn_f64_1d}).x, onp.Array1D[np.float64])
