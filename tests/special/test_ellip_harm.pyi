from typing import assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.special import ellip_harm, ellip_harm_2, ellip_normal

###

_i64_1d: onp.Array1D[np.int64]
_f64_1d: onp.Array1D[np.float64]

###

assert_type(ellip_harm(2.0, 3.0, 3, 4.0, 6), np.float64)
assert_type(ellip_harm(2.0, 3.0, 3.0, 4.0, 6), np.float64)
assert_type(ellip_harm(_f64_1d, 3.0, 3, 4.0, 6), onp.ArrayND[np.float64])
assert_type(ellip_harm(2.0, _f64_1d, 3, 4.0, 6), onp.ArrayND[np.float64])
assert_type(ellip_harm(2.0, 3.0, _i64_1d, 4.0, 6), onp.ArrayND[np.float64])
assert_type(ellip_harm(2.0, 3.0, _f64_1d, 4.0, 6), onp.ArrayND[np.float64])
assert_type(ellip_harm(2.0, 3.0, 3, _f64_1d, 6), onp.ArrayND[np.float64])
assert_type(ellip_harm(2.0, 3.0, 3, 4.0, _f64_1d), onp.ArrayND[np.float64])
assert_type(ellip_harm(5.0, 8.0, 1, 1, xp.ones(3)), Array)

#
assert_type(ellip_harm_2(2.0, 3.0, 3, 4, 6.0), onp.Array0D[np.float64])
assert_type(ellip_harm_2(2.0, 3.0, 3, 4, _f64_1d), onp.ArrayND[np.float64])
assert_type(ellip_harm_2(2.0, 3.0, _f64_1d, _f64_1d, 6.0), onp.ArrayND[np.float64])
assert_type(ellip_harm_2(5.0, 8.0, 1, 1, xp.ones(3)), Array)

#
assert_type(ellip_normal(2.0, 3.0, 3, 4), onp.Array0D[np.float64])
assert_type(ellip_normal(2.0, 3.0, _f64_1d, 4), onp.ArrayND[np.float64])
assert_type(ellip_normal(xp.ones(3), 8.0, 1, 1), Array)
assert_type(ellip_normal(5.0, 8.0, 1, xp.ones(3)), Array)
