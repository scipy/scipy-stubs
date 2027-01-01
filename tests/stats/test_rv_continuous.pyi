from typing import Any, assert_type, override

import numpy as np
import optype.numpy as onp

from scipy.stats import rv_continuous

###

_i64: np.int64
_f32: np.float32
_f64_nd: onp.ArrayND[np.float64]
_shape_nd: tuple[int, ...]
_kwargs: dict[str, float]

def _f2c(x: float, /) -> complex: ...
def _f2f_0d(x: float, /) -> onp.Array0D[np.float64]: ...
def _f2c_0d(x: float, /) -> onp.Array0D[np.complex128]: ...

class _ExponGen(rv_continuous):
    @override
    def _pdf(self, x: onp.ArrayND[np.float64], a: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
    @override
    def _fitstart(self, data: onp.ArrayND[np.float64]) -> tuple[float, ...]: ...

###

_mydist = rv_continuous(name="mydist")
assert_type(rv_continuous(a=_i64, b=_f32, xtol=_f32), rv_continuous)
assert_type(_ExponGen(name="expon"), _ExponGen)

###
# rvs

# scalar size (default)
assert_type(_mydist.rvs(), np.float64)
assert_type(_mydist.rvs(0.5), np.float64)
assert_type(_mydist.rvs(0.5, 0.1), np.float64)
assert_type(_mydist.rvs(0.5, 0.1, 1.2), np.float64)
assert_type(_mydist.rvs(loc=0), np.float64)
assert_type(_mydist.rvs(scale=1), np.float64)
assert_type(_mydist.rvs(s=0.5), np.float64)

# custom size
assert_type(_mydist.rvs(size=()), np.float64)
assert_type(_mydist.rvs(size=4), onp.Array1D[np.float64])
assert_type(_mydist.rvs(size=(4,)), onp.Array1D[np.float64])
assert_type(_mydist.rvs(size=(4, 2)), onp.Array2D[np.float64])
assert_type(_mydist.rvs(s=0.5, size=_shape_nd), onp.ArrayND[np.float64] | Any)

# batching
assert_type(_mydist.rvs(_f64_nd), onp.ArrayND[np.float64])
assert_type(_mydist.rvs(0.5, _f64_nd), onp.ArrayND[np.float64])
assert_type(_mydist.rvs(0.5, 0.1, _f64_nd), onp.ArrayND[np.float64])
assert_type(_mydist.rvs(loc=_f64_nd), onp.ArrayND[np.float64])
assert_type(_mydist.rvs(scale=_f64_nd), onp.ArrayND[np.float64])
assert_type(_mydist.rvs(s=_f64_nd), onp.ArrayND[np.float64])

# unpacked dict
assert_type(_mydist.rvs(size=4, **_kwargs), onp.ArrayND[np.float64] | Any)

###
# expect

assert_type(_mydist.expect(), np.float64)
assert_type(_mydist.expect(limlst=100, maxp1=100), np.float64)
assert_type(_mydist.expect(_f2c, complex_func=True), np.complex128)
assert_type(_mydist.expect(_f2f_0d), np.float64)
assert_type(_mydist.expect(_f2c_0d, complex_func=True), np.complex128)
