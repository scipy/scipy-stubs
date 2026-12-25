import numpy as np

from ._base import FixedRule as FixedRule
from scipy.special import roots_legendre as roots_legendre

###

class GaussLegendreQuadrature(FixedRule[np.float64]):  # undocumented
    npoints: int
    def __init__(self, /, npoints: int) -> None: ...
