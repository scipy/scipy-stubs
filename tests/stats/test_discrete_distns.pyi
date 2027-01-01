from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.stats import (
    bernoulli,
    betabinom,
    betanbinom,
    binom,
    boltzmann,
    distributions,
    dlaplace,
    geom,
    hypergeom,
    logser,
    nbinom,
    nchypergeom_fisher,
    nchypergeom_wallenius,
    nhypergeom,
    planck,
    poisson,
    poisson_binom,
    randint,
    rv_discrete,
    skellam,
    yulesimon,
    zipf,
    zipfian,
)

_py_i_1d: list[int]
_py_f_1d: list[float]
_i64_2d: onp.Array2D[np.int64]
_shape_any: tuple[Any, ...]
_kwargs: dict[str, float]

def _f64_1d_to_f(x: onp.Array1D[np.float64], /) -> float: ...

assert_subtype[rv_discrete](bernoulli)
assert_subtype[rv_discrete](betabinom)
assert_subtype[rv_discrete](betanbinom)
assert_subtype[rv_discrete](binom)
assert_subtype[rv_discrete](boltzmann)
assert_subtype[rv_discrete](dlaplace)
assert_subtype[rv_discrete](geom)
assert_subtype[rv_discrete](hypergeom)
assert_subtype[rv_discrete](nchypergeom_fisher)
assert_subtype[rv_discrete](nchypergeom_wallenius)
assert_subtype[rv_discrete](logser)
assert_subtype[rv_discrete](nbinom)
assert_subtype[rv_discrete](planck)
assert_subtype[rv_discrete](poisson)
assert_subtype[rv_discrete](poisson_binom)
assert_subtype[rv_discrete](randint)
assert_subtype[rv_discrete](skellam)
assert_subtype[rv_discrete](zipf)
assert_subtype[rv_discrete](zipfian)
assert_subtype[rv_discrete](yulesimon)
assert_subtype[rv_discrete](nhypergeom)

assert_subtype[type[rv_discrete]](distributions.poisson_gen)

###

# .rvs

assert_type(poisson.rvs(1.0), int)
assert_type(poisson.rvs(1.0, size=None), int)
assert_type(poisson.rvs(1.0, size=()), int)
assert_type(poisson.rvs(1.0, random_state=np.random), int)
assert_type(poisson.rvs(1.0, size=4), onp.Array1D[np.int64])
assert_type(poisson.rvs(1.0, size=(4, 2)), onp.ArrayND[np.int64])
assert_subtype[onp.ArrayND[np.int64]](poisson.rvs(1.0, size=_shape_any))
assert_type(poisson.rvs(_py_f_1d), onp.ArrayND[np.int64] | Any)
assert_type(poisson.rvs(size=4, **_kwargs), onp.ArrayND[np.int64] | Any)

# .pmf (same as .logpmf, .cdf, .logcdf, .sf, .logsf, .ppf, .isf)

assert_type(binom.pmf(_py_i_1d, 10, 0.3), onp.ArrayND[np.float64, tuple[int] | tuple[Any, ...]])
assert_type(binom.pmf(3, 10, 0.3), np.float64)
assert_type(binom.pmf(3, _py_i_1d, 0.3), onp.ArrayND[np.float64, tuple[int] | tuple[Any, ...]] | Any)
assert_type(binom.pmf(_i64_2d, 10, 0.3), onp.Array2D[np.float64])

# .numargs

assert_type(poisson.numargs, int)

# .expect

_frozen = poisson(1.0)
assert_type(_frozen.expect(), np.float64)
assert_type(_frozen.expect(lambda k: k), np.float64)
assert_type(_frozen.expect(lambda k: k, lb=0, ub=5, conditional=True), np.float64)
assert_type(_frozen.expect(lambda k: k, maxcount=2000), np.float64)
assert_type(_frozen.expect(lambda k: k, tolerance=1e-8), np.float64)
assert_type(_frozen.expect(lambda k: k, chunksize=64), np.float64)
assert_type(_frozen.expect(lambda _: 1), np.float64)
assert_type(_frozen.expect(_f64_1d_to_f), np.float64)
assert_type(poisson.expect(lambda _: 1, args=(2,), lb=3), np.float64)
assert_type(poisson.expect(_f64_1d_to_f, args=(2,)), np.float64)
assert_type(poisson_binom.expect(lambda k: k, args=(_py_f_1d,)), np.float64)

# frozen .pmf (same as .logpmf)

assert_type(_frozen.pmf(3), np.float64)
assert_type(_frozen.pmf(_py_i_1d), onp.ArrayND[np.float64])
