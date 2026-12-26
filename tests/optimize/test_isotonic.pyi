from typing import assert_type

from scipy.optimize import isotonic_regression
from scipy.optimize._isotonic import OptimizeResult

_y1d: list[float]

assert_type(isotonic_regression(_y1d), OptimizeResult)
assert_type(isotonic_regression(_y1d, weights=_y1d, increasing=False), OptimizeResult)
