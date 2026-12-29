from typing import Any, Literal as L, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.special import multigammaln, poisson_binom_cdf

_f64_nd: onp.ArrayND[np.float64]
_f32_1d: onp.Array1D[np.float32]
_i64_0d: onp.Array0D[np.int64]
_i64_1d: onp.Array1D[np.int64]

# multigammaln
assert_type(multigammaln(1.0, 2), np.float64)
assert_type(multigammaln(1.0, np.uint8(2)), np.float64)
assert_type(multigammaln(1.0, _i64_0d), np.float64)
assert_type(multigammaln(_f64_nd, 2), onp.ArrayND[np.float64])
assert_type(multigammaln(_f64_nd, np.uint8(2)), onp.ArrayND[np.float64])
assert_type(multigammaln(_f64_nd, _i64_0d), onp.ArrayND[np.float64])
assert_type(multigammaln(xp.ones(3), 2), Array)

# poisson_binom_cdf
assert_type(poisson_binom_cdf(1, _f64_nd), Any)
assert_type(poisson_binom_cdf(1, [0.2, 0.4]), np.float64)
assert_type(poisson_binom_cdf(1, _f32_1d), np.float32)
assert_type(poisson_binom_cdf(_i64_1d, _f64_nd), onp.ArrayND[np.float64])
assert_type(poisson_binom_cdf(_i64_1d, _f32_1d), onp.ArrayND[np.float32])
assert_type(poisson_binom_cdf(1, [[0.2, 0.4]]), onp.ArrayND[np.float64 | Any])
assert_type(poisson_binom_cdf(1, [0.2, 0.4], casting="same_kind"), np.float64)
assert_type(poisson_binom_cdf(_i64_1d, [0.2, 0.4], signature="lf->f"), onp.ArrayND[np.float64 | Any] | Any)
assert_type(poisson_binom_cdf(_i64_1d, _f64_nd, out=_f32_1d), onp.Array1D[np.float32])
assert_type(poisson_binom_cdf(1, xp.ones(3), axis=0), Array)
assert_type(poisson_binom_cdf.__name__, L["poisson_binom_cdf"])
assert_type(poisson_binom_cdf.__qualname__, L["poisson_binom_cdf"])
assert_type(poisson_binom_cdf.nin, L[2])
assert_type(poisson_binom_cdf.nout, L[1])
assert_type(poisson_binom_cdf.nargs, L[3])
assert_type(poisson_binom_cdf.ntypes, L[3])
assert_type(poisson_binom_cdf.types, list[L["if->f", "lf->f", "ld->d"]])
assert_type(poisson_binom_cdf.signature, L["(),(i)->()"])
assert_type(
    poisson_binom_cdf.resolve_dtypes((np.dtype(np.int64), np.dtype(np.float64), None), signature=(np.int64, np.float64, None)),
    tuple[np.dtype[Any], ...],
)
