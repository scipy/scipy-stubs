import numpy as np

from ._base import NestedFixedRule
from ._gauss_legendre import GaussLegendreQuadrature

###

class GaussKronrodQuadrature(NestedFixedRule[np.float64]):  # undocumented
    npoints: int
    gauss: GaussLegendreQuadrature
    def __init__(self, /, npoints: int) -> None: ...
