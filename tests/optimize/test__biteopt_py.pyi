from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import biteopt
from scipy.optimize._biteopt_py import OptimizeResult

###

def _obj(x: onp.Array1D[np.float64]) -> float: ...
def _obj_1d(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...

_f64_2d: onp.Array2D[np.float64]

###
# biteopt

assert_type(biteopt(_obj, _f64_2d), OptimizeResult)
assert_type(biteopt(lambda x: x[0], _f64_2d), OptimizeResult)
assert_type(biteopt(_obj_1d, _f64_2d), OptimizeResult)
