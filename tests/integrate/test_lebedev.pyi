from typing import assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.integrate import lebedev_rule

_i64: np.int64
# kinda trivial, but helps against regressions I guess...
assert_type(lebedev_rule(6), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(lebedev_rule(n=6), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(lebedev_rule(_i64), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(lebedev_rule(3, xp=xp), tuple[Array, Array])
