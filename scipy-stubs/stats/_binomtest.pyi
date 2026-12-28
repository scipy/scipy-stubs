from types import ModuleType
from typing import Any, Generic, Literal, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._common import ConfidenceInterval
from ._typing import Alternative
from scipy._typing import XPArray

###

_NumT_co = TypeVar("_NumT_co", bound=int | onp.ArrayND[np.float64] | XPArray, default=int, covariant=True)
_StatT_co = TypeVar("_StatT_co", bound=np.float64 | onp.ArrayND[np.float64] | XPArray, default=np.float64, covariant=True)

type _ToCountND = onp.ToArrayND[float, npc.floating64 | npc.integer]

###

class BinomTestResult(Generic[_NumT_co, _StatT_co]):
    k: _NumT_co
    n: _NumT_co
    alternative: Alternative
    statistic: _StatT_co
    pvalue: _StatT_co
    proportion_estimate: _StatT_co  # alias of `statistic` for backwards compatibility

    def __init__(
        self, /, k: _StatT_co, n: _StatT_co, alternative: Alternative, statistic: _StatT_co, pvalue: _StatT_co, xp: ModuleType
    ) -> None: ...
    def proportion_ci(
        self, /, confidence_level: float = 0.95, method: Literal["exact", "wilson", "wilsoncc"] = "exact"
    ) -> ConfidenceInterval[_StatT_co]: ...

@overload  # array API
def binomtest[ArrayT: XPArray](
    k: ArrayT, n: XPArray | op.Just[float] | op.JustInt, p: float | XPArray = 0.5, alternative: Alternative = "two-sided"
) -> BinomTestResult[ArrayT | Any, ArrayT]: ...
@overload
def binomtest(
    k: int | npc.integer, n: int | npc.integer, p: float = 0.5, alternative: Alternative = "two-sided"
) -> BinomTestResult[int, np.float64]: ...
@overload
def binomtest(
    k: _ToCountND | int | npc.integer,
    n: _ToCountND,
    p: onp.ToArrayND[float, npc.floating] | float = 0.5,
    alternative: Alternative = "two-sided",
) -> BinomTestResult[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def binomtest(
    k: _ToCountND,
    n: _ToCountND | int | npc.integer,
    p: onp.ToArrayND[float, npc.floating] | float = 0.5,
    alternative: Alternative = "two-sided",
) -> BinomTestResult[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def binomtest(
    k: _ToCountND | int | npc.integer,
    n: _ToCountND | int | npc.integer,
    p: onp.ToArrayND[float, npc.floating],
    alternative: Alternative = "two-sided",
) -> BinomTestResult[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
