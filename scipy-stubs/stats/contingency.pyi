from typing import Any, Literal, Self, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._crosstab import crosstab
from ._odds_ratio import odds_ratio
from ._relative_risk import relative_risk
from ._resampling import ResamplingMethod
from ._typing import BunchMixin, PowerDivergenceStatistic
from scipy._typing import XPArray

__all__ = ["association", "chi2_contingency", "crosstab", "expected_freq", "margins", "odds_ratio", "relative_risk"]

###

type _to_floating = npc.floating | npc.integer | np.bool  # ruff: ignore[snake-case-type-alias]

###

# NOTE: On numpy<2.1, pyright reports 12 false positive incompatible overload errors here.
# pyright: reportOverlappingOverload=false

class Chi2ContingencyResult[ShapeT: tuple[int, ...]](
    BunchMixin[tuple[np.float64, np.float64, int | Any, onp.ArrayND[np.float64, ShapeT]]],
    tuple[np.float64, np.float64, int | Any, onp.ArrayND[np.float64, ShapeT]],
):
    @property
    def statistic(self, /) -> np.float64: ...
    @property
    def pvalue(self, /) -> np.float64: ...
    @property
    def dof(self, /) -> int | Any: ...
    @property
    def expected_freq(self, /) -> onp.ArrayND[np.float64, ShapeT]: ...

    #
    def __new__(
        _cls, statistic: np.float64, pvalue: np.float64, dof: float, expected_freq: onp.ArrayND[np.float64, ShapeT]
    ) -> Self: ...
    def __init__(
        self, /, statistic: np.float64, pvalue: np.float64, dof: float, expected_freq: onp.ArrayND[np.float64, ShapeT]
    ) -> None: ...

#
@overload  # array API
def margins[ArrayT: XPArray](a: ArrayT) -> list[ArrayT]: ...
@overload
def margins[ScalarT: npc.number | np.timedelta64, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[ScalarT, ShapeT],
) -> list[onp.ArrayND[ScalarT, ShapeT]]: ...
@overload
def margins(a: onp.ArrayND[np.bool]) -> list[onp.ArrayND[np.int_]]: ...

#
@overload  # array API
def expected_freq[ArrayT: XPArray](observed: ArrayT) -> ArrayT: ...
@overload
def expected_freq[FloatT: npc.floating, ShapeT: tuple[int, ...]](
    observed: onp.ArrayND[FloatT, ShapeT],
) -> onp.ArrayND[FloatT, ShapeT]: ...
@overload
def expected_freq[ShapeT: tuple[int, ...]](
    observed: onp.ArrayND[npc.integer | np.bool, ShapeT],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload
def expected_freq(observed: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...

#
@overload
def chi2_contingency[ShapeT: tuple[int, ...]](
    observed: onp.ArrayND[_to_floating, ShapeT],
    correction: bool = True,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    method: ResamplingMethod | None = None,
) -> Chi2ContingencyResult[ShapeT]: ...
@overload
def chi2_contingency(
    observed: onp.ToFloatND,
    correction: bool = True,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    method: ResamplingMethod | None = None,
) -> Chi2ContingencyResult[tuple[Any, ...]]: ...

#
def association(
    observed: onp.ToJustIntND,
    method: Literal["cramer", "tschuprow", "pearson"] = "cramer",
    correction: bool = False,
    lambda_: PowerDivergenceStatistic | float | None = None,
) -> float: ...
