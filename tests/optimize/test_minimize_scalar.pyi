from collections.abc import Callable
from typing import assert_type

import numpy as np
import numpy.polynomial as npp
import optype.numpy as onp

from scipy.optimize import OptimizeResult, minimize_scalar

def f_nd(x: float, /) -> onp.ArrayND[np.float64]: ...
def f(x: float, /) -> float: ...
def f_args(x: float, a: float, /) -> float: ...
def _custmin(
    fun: Callable[..., object], args: tuple[object, ...] = (), bracket: object = None, bounds: object = None
) -> OptimizeResult: ...

bracket: None
bounds: tuple[float, float]
options: dict[str, float]
arr_0d: onp.Array0D[np.float64]
arr_1d: onp.Array1D[np.float64]

res = minimize_scalar(f)
assert_type(res.success, bool)
assert_type(res.nit, int)
assert_type(res.nfev, int)

# https://github.com/scipy/scipy-stubs/issues/949
res = minimize_scalar(f, bounds=bounds)
assert_type(res.status, int)
res = minimize_scalar(f, bracket, bounds)

res = minimize_scalar(f_args, args=1.5)

res = minimize_scalar(f, method="Brent")
res = minimize_scalar(f, bounds=bounds, method="Bounded")

res = minimize_scalar(f, bracket=[0, 2])
res = minimize_scalar(f, bracket=[0, 1, 2])
res = minimize_scalar(f, bracket=arr_1d)
res = minimize_scalar(f, bounds=[0, 2], method="bounded")
res = minimize_scalar(f, bounds=arr_1d, method="bounded")
res = minimize_scalar(f, bounds=(0, arr_0d), method="bounded")
res = minimize_scalar(f, options={"disp": True})

# https://github.com/scipy/scipy-stubs/issues/465
p = npp.Polynomial([3, -2, 1, 1, 0.2])
res_poly = minimize_scalar(p)
assert_type(res.success, bool)

res = minimize_scalar(f_nd)
res = minimize_scalar(f_nd, bounds=bounds)

assert_type(minimize_scalar(f, bracket, bounds, (), _custmin), OptimizeResult)
assert_type(minimize_scalar(f, bracket=arr_1d, method=_custmin), OptimizeResult)
res = minimize_scalar(f, options=options)
