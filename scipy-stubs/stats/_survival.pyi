# NOTE: mypy incorrectly sees disjoint dtypes as overlapping on numpy>=2.6
# mypy: disable-error-code=overload-overlap
from dataclasses import dataclass
from typing import Any, Generic, Literal, Protocol, Self, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._censored_data import CensoredData
from ._common import ConfidenceInterval
from ._typing import Alternative

__all__ = ["ecdf", "logrank"]

###

type _EDFKind = Literal["cdf", "sf"]
type _CIMethod = Literal["linear", "log-log"]

type _Int1D = onp.Array1D[np.int_]
type _Float1D = onp.Array1D[np.float64]

_QuantileT_co = TypeVar("_QuantileT_co", bound=np.float64 | npc.floating80, default=np.float64, covariant=True)
_LineT = TypeVar("_LineT")

type _SampleData = onp.ToFloat1D | CensoredData[np.float64]

@type_check_only
class _CanStep(Protocol[_LineT]):
    def step(self, x: _Float1D, y: _Float1D, /, *args: Any, **kwargs: Any) -> list[_LineT]: ...

###

@dataclass
class EmpiricalDistributionFunction(Generic[_QuantileT_co]):
    # NOTE: the order of attributes matters
    quantiles: onp.Array1D[_QuantileT_co]
    probabilities: _Float1D
    _n: _Int1D
    _d: _Int1D
    _sf: _Float1D
    _kind: _EDFKind

    def __init__(self, /, q: onp.Array1D[_QuantileT_co], p: _Float1D, n: _Int1D, d: _Int1D, kind: _EDFKind) -> None: ...
    def evaluate(self, /, x: onp.ToFloat | onp.ToFloatND) -> onp.ArrayND[np.float64]: ...
    @overload
    def plot(self, /, ax: None = None, **kwds: object) -> list[Any]: ...
    @overload
    def plot[LineT](self, /, ax: _CanStep[LineT], **kwds: object) -> list[LineT]: ...
    def confidence_interval(
        self, /, confidence_level: onp.ToFloat = 0.95, *, method: _CIMethod = "linear"
    ) -> ConfidenceInterval[Self]: ...

@dataclass
class ECDFResult(Generic[_QuantileT_co]):
    cdf: EmpiricalDistributionFunction[_QuantileT_co]
    sf: EmpiricalDistributionFunction[_QuantileT_co]

    def __init__(self, /, q: onp.Array1D[_QuantileT_co], cdf: _Float1D, sf: _Float1D, n: _Int1D, d: _Int1D) -> None: ...

@dataclass
class LogRankResult:
    statistic: np.float64
    pvalue: np.float64

@overload
def ecdf(sample: onp.ToFloat64_1D | CensoredData[np.float64]) -> ECDFResult[np.float64]: ...
@overload
def ecdf(sample: onp.ToJustLongDouble1D) -> ECDFResult[np.longdouble]: ...

#
def logrank(x: _SampleData, y: _SampleData, alternative: Alternative = "two-sided") -> LogRankResult: ...
