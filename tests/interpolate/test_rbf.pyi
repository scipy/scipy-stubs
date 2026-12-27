# type-tests for `interpolate/_rbf.pyi`

from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.interpolate import Rbf

_f64_1d: onp.Array1D[np.float64]
_rbf: Rbf

def _rbf_func(self: Rbf, r: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def _rbf_func_r(r: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def _rbf_norm(a: onp.Array1D[np.float64], b: onp.Array1D[np.float64]) -> float: ...

assert_type(Rbf(_f64_1d, _f64_1d, _f64_1d), Rbf)
assert_type(Rbf(_f64_1d, _f64_1d, function=_rbf_func), Rbf)
assert_type(Rbf(_f64_1d, _f64_1d, function=_rbf_func, scale=2.0), Rbf)
assert_type(Rbf(_f64_1d, _f64_1d, function=_rbf_func_r), Rbf)
assert_type(Rbf(_f64_1d, _f64_1d, function="thin-plate", epsilon=None), Rbf)
assert_type(Rbf(_f64_1d, _f64_1d, norm=_rbf_norm), Rbf)
assert_type(_rbf(_f64_1d), onp.ArrayND[np.float64])
assert_type(_rbf.N, int)
assert_type(_rbf.di, onp.Array1D[np.float64])
assert_type(_rbf.xi, onp.Array2D[np.float64])
assert_type(_rbf.nodes, onp.Array1D[np.float64])
assert_type(_rbf.A, onp.Array2D[np.float64])
