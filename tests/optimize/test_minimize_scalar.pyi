from collections.abc import Callable
from typing import assert_type

import numpy as np
import numpy.polynomial as npp
import optype.numpy as onp

from scipy.optimize import OptimizeResult, minimize_scalar

def _f_nd(x: float, /) -> onp.ArrayND[np.float64]: ...
def _f(x: float, /) -> float: ...
def _f_1d(x: float, /) -> onp.Array1D[np.float64]: ...
def _f_0d_1d(x: float, /) -> float | onp.Array1D[np.float64]: ...
def _f_args(x: float, a: float, /) -> float: ...
def _custmin(
    fun: Callable[..., object], args: tuple[object, ...] = (), bracket: object = None, bounds: object = None
) -> OptimizeResult: ...
def _custmin_float(
    fun: Callable[..., float], bracket: tuple[float, float] | None, args: tuple[float, ...] = (), **options: object
) -> OptimizeResult: ...

_bracket: None
_bounds: tuple[float, float]
_options: dict[str, float]
_f64_0d: onp.Array0D[np.float64]
_f64_1d: onp.Array1D[np.float64]

_res = minimize_scalar(_f)
assert_type(_res.success, bool)
assert_type(_res.nit, int)
assert_type(_res.nfev, int)

# https://github.com/scipy/scipy-stubs/issues/949
_res = minimize_scalar(_f, bounds=_bounds)
assert_type(_res.status, int)
_res = minimize_scalar(_f, _bracket, _bounds)

_res = minimize_scalar(_f_args, args=1.5)

_res = minimize_scalar(_f, method="Brent")
_res = minimize_scalar(_f, bounds=_bounds, method="Bounded")

_res = minimize_scalar(_f, bracket=[0, 2])
_res = minimize_scalar(_f, bracket=[0, 1, 2])
_res = minimize_scalar(_f, bracket=_f64_1d)
_res = minimize_scalar(_f, bounds=[0, 2], method="bounded")
_res = minimize_scalar(_f, bounds=_f64_1d, method="bounded")
_res = minimize_scalar(_f, bounds=(0, _f64_0d), method="bounded")
_res = minimize_scalar(_f, options={"disp": True})

# https://github.com/scipy/scipy-stubs/issues/465
_p = npp.Polynomial([3, -2, 1, 1, 0.2])
assert_type(minimize_scalar(_p).x, np.float64)

assert_type(minimize_scalar(_f_nd).x, np.float64)
assert_type(minimize_scalar(_f_nd, bounds=_bounds).x, np.float64)

assert_type(minimize_scalar(_f, _bracket, _bounds, (), _custmin), OptimizeResult)
assert_type(minimize_scalar(_f, bracket=_f64_1d, method=_custmin), OptimizeResult)
assert_type(minimize_scalar(_f, bracket=_bounds, method=_custmin_float), OptimizeResult)
_res = minimize_scalar(_f, options=_options)

assert_type(minimize_scalar(_f).x, np.float64)
assert_type(minimize_scalar(_f, bounds=_bounds).fun, np.float64)
assert_type(minimize_scalar(_f_1d).x, np.float64 | onp.Array1D[np.float64])
assert_type(minimize_scalar(_f_1d, _bracket, _bounds).x, np.float64 | onp.Array1D[np.float64])
assert_type(minimize_scalar(_f_0d_1d, bounds=_bounds).fun, np.float64 | onp.Array1D[np.float64])
