from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import quadratic_assignment
from scipy.optimize._qap import OptimizeResult

_a2d: onp.Array2D[np.float64]
_options: dict[str, bool]

assert_type(quadratic_assignment(_a2d, _a2d), OptimizeResult)
assert_type(quadratic_assignment(_a2d, _a2d, method="faq"), OptimizeResult)
assert_type(quadratic_assignment(_a2d, _a2d, options={"shuffle_input": True}), OptimizeResult)
assert_type(quadratic_assignment(_a2d, _a2d, options=_options), OptimizeResult)
assert_type(quadratic_assignment(_a2d, _a2d, method="2opt"), OptimizeResult)
assert_type(quadratic_assignment(_a2d, _a2d, method="2opt", options=_options), OptimizeResult)
