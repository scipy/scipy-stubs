from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.stats import distributions as d

###

type _Float = np.float64

_any: Any
_f64_nd: onp.ArrayND[np.float64]
_shape_list: list[int]
_shape_any: tuple[Any, ...]
_frozen: d.rv_frozen

def _f2c(x: float, /) -> complex: ...
def _f2f_0d(x: float, /) -> onp.Array0D[np.float64]: ...
def _f2c_0d(x: float, /) -> onp.Array0D[np.complex128]: ...

###
# `rv_continuous_frozen`
# .mean()
assert_type(d.uniform().mean(), _Float)
assert_type(d.uniform(0).mean(), _Float)
assert_type(d.uniform(0.5, 2).mean(), _Float)
assert_type(d.uniform([0, -1]).mean(), Any)
assert_type(d.uniform([0, 0.5], 2).mean(), Any)
assert_type(d.uniform(0, [0.5, 2]).mean(), Any)
# .ppf()
assert_type(d.uniform(0.5, 2).ppf(0.5), _Float)
assert_type(d.uniform(0.5, 2).ppf(_f64_nd), onp.ArrayND[np.float64])
assert_type(d.uniform(_any).ppf(0.5), Any)
assert_type(d.uniform(_f64_nd).ppf(0.5), Any)
assert_type(d.uniform.freeze(_any).ppf(0.5), Any)
assert_type(d.uniform.freeze(_f64_nd).ppf(0.5), Any)
assert_type(d.gamma(_any).ppf(0.5), Any)
assert_type(d.gamma(_f64_nd).ppf(0.5), Any)
assert_type(d.gamma.freeze(_any).ppf(0.5), Any)
assert_type(d.gamma.freeze(_f64_nd).ppf(0.5), Any)
assert_type(d.gamma(_f64_nd).ppf(_f64_nd), onp.ArrayND[np.float64])
# .rvs()
assert_type(d.uniform(0.5, 2).rvs(3), onp.Array1D[np.float64])
assert_type(d.uniform(0.5, 2).rvs(random_state=np.random), _Float)
assert_subtype[onp.ArrayND[np.float64]](d.uniform(0.5, 2).rvs(_shape_any))
assert_type(d.uniform(0.5, 2).rvs(size=_shape_list), onp.ArrayND[np.float64] | Any)
# .interval()
assert_type(d.uniform(0.5, 2).interval(0.9), tuple[_Float, _Float])
assert_type(d.uniform(0.5, 2).interval(_f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
# .dist
assert_type(d.gamma(_f64_nd).dist, d.rv_continuous)
assert_type(d.uniform.freeze(_f64_nd).dist, d.rv_continuous)
assert_type(d.levy_stable(1.5, 0.5).dist.parameterization, Literal["S0", "S1"])
d.levy_stable(_any, _any).dist.parameterization = "S0"
assert_type(d.levy_stable(_f64_nd, 0.5).dist.parameterization, Literal["S0", "S1"])
assert_type(d.levy_stable.freeze(_f64_nd, 0.5).dist.parameterization, Literal["S0", "S1"])
# .parameterization
assert_type(d.levy_stable(1.5, 0.5).parameterization, Literal["S0", "S1"])
d.levy_stable(1.5, 0.5).parameterization = "S0"
assert_type(d.levy_stable(_f64_nd, 0.5).parameterization, Literal["S0", "S1"])
# .expect()
assert_type(d.uniform().expect(), _Float)
assert_type(d.uniform(0).expect(), _Float)
assert_type(d.uniform(0.5, 2).expect(), _Float)
assert_type(d.uniform().expect(limlst=100, maxp1=100), _Float)
assert_type(d.uniform().expect(_f2c, complex_func=True), np.complex128)
assert_type(d.uniform().expect(_f2f_0d), _Float)
assert_type(d.uniform().expect(_f2c_0d, complex_func=True), np.complex128)
###

###
# `rv_discrete_frozen`
# .mean()
assert_type(d.bernoulli().mean(), _Float)  # TODO: Reject empty constructor (for all `rv_discrete`?)
assert_type(d.bernoulli(0.5).mean(), _Float)
assert_type(d.bernoulli(0.5, 1).mean(), _Float)
assert_type(d.bernoulli(0.5, loc=1).mean(), _Float)
assert_type(d.bernoulli([0, 0.5]).mean(), Any)
# .expect()
assert_type(d.bernoulli(0.5).expect(), _Float)
assert_type(d.bernoulli(0.5, 1).expect(), _Float)
assert_type(d.bernoulli(0.5, loc=1).expect(), _Float)
# .ppf()
assert_type(d.binom(10, 0.3).ppf(0.5), _Float)
assert_type(d.binom(10, _any).ppf(0.5), Any)
assert_type(d.binom(10, _f64_nd).ppf(0.5), Any)
assert_type(d.binom.freeze(10, _any).ppf(0.5), Any)
assert_type(d.binom.freeze(10, _f64_nd).ppf(0.5), Any)
# .dist
assert_type(d.binom(10, _f64_nd).dist, d.rv_discrete)
# .rvs()
assert_type(d.binom(10, 0.3).rvs(), int)
assert_subtype[onp.ArrayND[np.int64]](d.binom(10, _f64_nd).rvs())
assert_subtype[onp.ArrayND[np.int64]](d.binom(10, 0.3).rvs(_shape_any))
# .support()
assert_type(d.binom(10, 0.3).support(), tuple[np.float64 | Any, np.float64 | Any])
###

###
# `rv_frozen`
# .mean()
assert_type(_frozen.mean(), np.float64 | Any)
# .ppf()
assert_type(_frozen.ppf(0.5), np.float64 | Any)
assert_type(_frozen.ppf(_f64_nd), onp.ArrayND[np.float64])
###

# TODO: more tests
