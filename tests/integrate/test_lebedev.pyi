from types import ModuleType
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.integrate import lebedev_rule

_i64: np.int64
_xp: ModuleType

# kinda trivial, but helps against regressions I guess...
assert_type(lebedev_rule(6), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(lebedev_rule(n=6), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(lebedev_rule(_i64), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(lebedev_rule(3, xp=_xp), Any)
