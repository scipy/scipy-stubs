import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Concatenate, Generic, Literal as L, NamedTuple, Never, Protocol, Self, overload, type_check_only
from typing_extensions import TypeVar, deprecated

import numpy as np
import numpy_typing_compat as nptc
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._resampling import BootstrapMethod, MonteCarloMethod, PermutationMethod, ResamplingMethod
from ._typing import Alternative, BunchMixin, NanPolicy, PowerDivergenceStatistic
from scipy._typing import XPArray

__all__ = [
    "alexandergovern",
    "brunnermunzel",
    "chisquare",
    "combine_pvalues",
    "cumfreq",
    "describe",
    "energy_distance",
    "expectile",
    "f_oneway",
    "fisher_exact",
    "friedmanchisquare",
    "gmean",
    "gstd",
    "gzscore",
    "hmean",
    "iqr",
    "jarque_bera",
    "kendalltau",
    "kruskal",
    "ks_1samp",
    "ks_2samp",
    "kstest",
    "kurtosis",
    "kurtosistest",
    "linregress",
    "lmoment",
    "median_abs_deviation",
    "mode",
    "moment",
    "normaltest",
    "obrientransform",
    "pearsonr",
    "percentileofscore",
    "pmean",
    "pointbiserialr",
    "power_divergence",
    "quantile_test",
    "rankdata",
    "ranksums",
    "relfreq",
    "scoreatpercentile",
    "sem",
    "sigmaclip",
    "skew",
    "skewtest",
    "spearmanr",
    "tiecorrect",
    "tmax",
    "tmean",
    "tmin",
    "trim1",
    "trim_mean",
    "trimboth",
    "tsem",
    "tstd",
    "ttest_1samp",
    "ttest_ind",
    "ttest_ind_from_stats",
    "ttest_rel",
    "tvar",
    "wasserstein_distance",
    "wasserstein_distance_nd",
    "weightedtau",
    "zmap",
    "zscore",
]

###

_FloatOrArrayT = TypeVar("_FloatOrArrayT", bound=npc.floating | onp.ArrayND[npc.floating] | XPArray, default=np.float64 | Any)
_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=np.float64 | Any, covariant=True)
_RealT_co = TypeVar("_RealT_co", bound=_Real0D, default=np.float64 | Any, covariant=True)

_IntOrArrayT_co = TypeVar("_IntOrArrayT_co", bound=_ScalarOrND[np.intp] | XPArray, default=_ScalarOrND[np.intp], covariant=True)
_FloatOrArrayT_co = TypeVar(
    "_FloatOrArrayT_co",
    bound=float | npc.floating | onp.ArrayND[npc.floating, Any] | XPArray,
    default=float | onp.ArrayND[np.float64],
    covariant=True,
)
_IntFloatOrArrayT_co = TypeVar(
    "_IntFloatOrArrayT_co",
    bound=float | npc.integer | npc.floating | onp.ArrayND[npc.integer | npc.floating, Any] | XPArray,
    default=_FloatOrArrayT_co,
    covariant=True,
)
_SignOrArrayT_co = TypeVar(
    "_SignOrArrayT_co", bound=np.int8 | onp.ArrayND[np.int8] | XPArray, default=np.int8 | onp.ArrayND[np.int8], covariant=True
)
_FloatOrArrayT2_co = TypeVar(
    "_FloatOrArrayT2_co",
    bound=float | _ScalarOrND[npc.floating] | XPArray,
    default=float | onp.ArrayND[np.float64],
    covariant=True,
)
_ScalarOrArrayT_co = TypeVar(
    "_ScalarOrArrayT_co", bound=_ScalarOrND[npc.number] | XPArray, default=_ScalarOrND[Any], covariant=True
)

type _Real0D = npc.integer | npc.floating

type _ScalarOrND[SCT: np.generic] = SCT | onp.ArrayND[SCT]

type _XPOrFloat = XPArray | op.Just[float] | op.JustInt

type _InterpolationMethod = L[
    "linear",
    "lower",
    "higher",
    "nearest",
    "midpoint",
    # from numpy.percentile:
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "median_unbiased",
    "normal_unbiased",
]
type _QuantileInterpolation = L["fraction", "lower", "higher"]
type _PercentileInterpolation = L["rank", "weak", "strict", "mean"]
type _TrimTail = L["left", "right"]
type _KendallTauMethod = L["auto", "asymptotic", "exact"]
type _KendallTauVariant = L["b", "c"]
type _KS1TestMethod = L[_KS2TestMethod, "approx"]
type _KS2TestMethod = L["auto", "exact", "asymp"]
type _CombinePValuesMethod = L["fisher", "pearson", "tippett", "stouffer", "mudholkar_george"]
type _RankMethod = L["average", "min", "max", "dense", "ordinal"]

type _RealLimit = float | _Real0D
type _RealLimits = Sequence[_RealLimit | None]
type _RealRange = tuple[_RealLimit, _RealLimit]
type _ComplexLimit = complex | npc.number
type _ComplexLimits = Sequence[_ComplexLimit | None]

type _MonteCarloOrPermutation = MonteCarloMethod | PermutationMethod
type _Weigher = Callable[[int], onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]]
# workaround for https://github.com/python/mypy/issues/22723
type _ToCDF = (
    Callable[Concatenate[onp.ArrayND[Any], ...], onp.ToFloat | onp.ToFloatND]
    | Callable[[onp.ArrayND[Any]], onp.ToFloat | onp.ToFloatND]
)

type _ToXPCDF = Callable[Concatenate[Any, ...], XPArray] | Callable[[Any], XPArray]

type _JustAnyShape = tuple[Never, Never, Never, Never]  # workaround for https://github.com/microsoft/pyright/issues/10232
type _AsFloat64_1D = onp.ToArrayStrict1D[float, npc.floating64 | npc.integer]
type _AsFloat64_2D = onp.ToArrayStrict2D[float, npc.floating64 | npc.integer]
type _AsFloat64_3D = onp.ToArrayStrict3D[float, npc.floating64 | npc.integer]
type _AsFloat64_ND = onp.ToArrayND[float, npc.floating64 | npc.integer]
type _F64I32I64 = npc.floating64 | npc.integer32 | npc.integer64
type _F64I32I64_1D = onp.ToArrayStrict1D[float, _F64I32I64]
type _F64I32I64_ND = onp.ToArrayND[float, _F64I32I64]
type _AsFloat32_1D = onp.ToArrayStrict1D[np.float32, np.float32 | np.float16]
type _AsFloat32_2D = onp.ToArrayStrict2D[np.float32, np.float32 | np.float16]
type _AsFloat32_ND = onp.ToArrayND[Never, np.float32 | np.float16]

type _ToFloatStrictND = onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape]
type _ToFloat64StrictND = onp.ArrayND[npc.floating64 | npc.floating32 | npc.floating16 | npc.integer | np.bool, _JustAnyShape]
type _AsFloat64StrictND = onp.ArrayND[npc.floating64 | npc.integer, _JustAnyShape]
type _AsFloat32StrictND = onp.ArrayND[np.float32, _JustAnyShape]

type _JustMaxND[ScalarT: np.generic] = op.Just[onp.ArrayND[ScalarT]] | op.Just[ScalarT] | op.Just[float] | int
type _ToGenericND[ScalarT: np.generic] = onp.ArrayND[ScalarT] | Sequence[onp.ArrayND[ScalarT] | ScalarT]
type _ToFloatOrND = onp.ToFloat | onp.ToFloatND
type _JustScalar[ScalarT: np.generic] = op.Just[ScalarT] | op.Just[float] | op.Just[int]
type _JustOrND[ScalarT: np.generic] = _JustScalar[ScalarT] | op.Just[onp.ArrayND[ScalarT]]
type _AsFloat64 = float | npc.floating64 | onp.ToInt
type _AsFloat64OrND = _AsFloat64 | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool]

@type_check_only
class _RVSCallable(Protocol):
    def __call__(self, /, *, size: int | tuple[int, ...]) -> onp.ToFloat | onp.ToFloatND: ...

@type_check_only
class _MADCenterFunc(Protocol):
    def __call__(self, x: onp.ArrayND[Any], /, *, axis: Any) -> Any: ...

@type_check_only
class _TestResultTuple(NamedTuple, Generic[_FloatOrArrayT_co]):
    statistic: _FloatOrArrayT_co
    pvalue: _FloatOrArrayT_co

@type_check_only
class _TestResultBunch(BunchMixin[tuple[_FloatOrArrayT_co, _FloatOrArrayT2_co]], Generic[_FloatOrArrayT_co, _FloatOrArrayT2_co]):
    @property
    def statistic(self, /) -> _FloatOrArrayT_co: ...
    @property
    def pvalue(self, /) -> _FloatOrArrayT2_co: ...

    #
    def __new__(_cls, statistic: _FloatOrArrayT_co, pvalue: _FloatOrArrayT2_co) -> Self: ...
    def __init__(self, /, statistic: _FloatOrArrayT_co, pvalue: _FloatOrArrayT2_co) -> None: ...

###

# NOTE: On numpy<2.1, pyright reports 15 false positive incompatible overload errors here.
# pyright: reportOverlappingOverload=false

class SkewtestResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class KurtosistestResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class NormaltestResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class Ttest_indResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class Power_divergenceResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class RanksumsResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class KruskalResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class FriedmanchisquareResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class BrunnerMunzelResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...
class F_onewayResult(_TestResultTuple[_FloatOrArrayT_co], Generic[_FloatOrArrayT_co]): ...

class ConfidenceInterval(NamedTuple, Generic[_FloatOrArrayT_co]):
    low: _FloatOrArrayT_co
    high: _FloatOrArrayT_co

class DescribeResult(NamedTuple, Generic[_ScalarOrArrayT_co, _FloatOrArrayT_co]):
    nobs: np.int64 | Any
    minmax: tuple[_ScalarOrArrayT_co, _ScalarOrArrayT_co]
    mean: _FloatOrArrayT_co
    variance: _FloatOrArrayT_co
    skewness: _FloatOrArrayT_co
    kurtosis: _FloatOrArrayT_co

class ModeResult(NamedTuple, Generic[_ScalarOrArrayT_co, _IntOrArrayT_co]):
    mode: _ScalarOrArrayT_co
    count: _IntOrArrayT_co  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]

class HistogramResult(NamedTuple):
    count: onp.Array1D[np.float64]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]
    lowerlimit: L[0] | npc.floating
    binsize: onp.Array1D[np.float64]
    extrapoints: int

class CumfreqResult(NamedTuple):
    cumcount: onp.Array1D[np.float64]
    lowerlimit: np.float64 | Any
    binsize: np.float64
    extrapoints: np.int64

class RelfreqResult(NamedTuple):
    frequency: onp.Array1D[np.float64]
    lowerlimit: np.float64 | Any
    binsize: np.float64
    extrapoints: np.int64

class SigmaclipResult(NamedTuple, Generic[_RealT_co, _FloatT_co]):
    clipped: onp.Array1D[_RealT_co]
    lower: _FloatT_co
    upper: _FloatT_co

if sys.version_info >= (3, 13):
    @dataclass
    class AlexanderGovernResult(Generic[_FloatOrArrayT_co]):
        # NOTE: an invariant typevar avoids these py>=3.13 mypy errors, but makes pyrefly infer `Unknown` for `... | Any` results
        statistic: _FloatOrArrayT_co
        pvalue: _FloatOrArrayT_co

else:
    @dataclass
    class AlexanderGovernResult(Generic[_FloatOrArrayT_co]):
        # NOTE: an invariant typevar avoids these py>=3.13 mypy errors, but makes pyrefly infer `Unknown` for `... | Any` results
        statistic: _FloatOrArrayT_co
        pvalue: _FloatOrArrayT_co

@dataclass
class QuantileTestResult(Generic[_FloatOrArrayT]):
    statistic: _FloatOrArrayT
    statistic_type: _FloatOrArrayT  # 1 or 2
    pvalue: _FloatOrArrayT
    _alternative: Alternative
    _x: onp.ArrayND[np.float64 | Any]
    _p: onp.Array1D[np.float32]
    _statistic: onp.ArrayND[np.float64 | Any]
    _statistic_type: onp.ArrayND[np.float64 | Any]
    _pvalue: onp.ArrayND[np.float64 | Any]
    _axis: int
    _axis_none: bool
    _keepdims: bool
    _ndim: int
    _nan_out: onp.Array1D[np.bool_]
    _xp: ModuleType

    def confidence_interval(self, /, confidence_level: float = 0.95) -> ConfidenceInterval[_FloatOrArrayT]: ...

class SignificanceResult(
    _TestResultBunch[_FloatOrArrayT_co, _FloatOrArrayT_co],
    tuple[_FloatOrArrayT_co, _FloatOrArrayT_co],
    Generic[_FloatOrArrayT_co],
): ...

@type_check_only
class _CorrelationResult(  # type: ignore[misc]  # mypy false positive
    SignificanceResult[_FloatOrArrayT_co], tuple[_FloatOrArrayT_co, _FloatOrArrayT_co], Generic[_FloatOrArrayT_co]
):
    correlation: _FloatOrArrayT_co

class PearsonRResultBase(
    _TestResultBunch[_FloatOrArrayT_co, _FloatOrArrayT2_co],
    tuple[_FloatOrArrayT_co, _FloatOrArrayT2_co],
    Generic[_FloatOrArrayT_co, _FloatOrArrayT2_co],
): ...

class PearsonRResult(  # type: ignore[misc]  # mypy false positive
    PearsonRResultBase[_FloatOrArrayT_co, _FloatOrArrayT2_co],
    tuple[_FloatOrArrayT_co, _FloatOrArrayT2_co],
    Generic[_FloatOrArrayT_co, _FloatOrArrayT2_co],
):
    _alternative: Alternative
    _n: int
    _x: onp.ArrayND[_Real0D]
    _y: onp.ArrayND[_Real0D]
    _axis: int
    correlation: _FloatOrArrayT_co  # alias for `statistic`

    def __init__(  # pyright: ignore[reportInconsistentConstructor]
        self,
        /,
        statistic: _FloatOrArrayT_co,
        pvalue: _FloatOrArrayT2_co,
        alternative: Alternative,
        n: int,
        x: onp.ArrayND[_Real0D],
        y: onp.ArrayND[_Real0D],
        axis: int,
    ) -> None: ...
    def confidence_interval(
        self, /, confidence_level: float = 0.95, method: BootstrapMethod | None = None
    ) -> ConfidenceInterval[_FloatOrArrayT_co]: ...

class TtestResultBase(
    _TestResultBunch[_FloatOrArrayT_co, _FloatOrArrayT_co],
    tuple[_FloatOrArrayT_co, _FloatOrArrayT_co],
    Generic[_FloatOrArrayT_co, _IntFloatOrArrayT_co],
):
    @property
    def df(self, /) -> _IntFloatOrArrayT_co: ...

    #
    def __new__(_cls, statistic: _FloatOrArrayT_co, pvalue: _FloatOrArrayT_co, *, df: _FloatOrArrayT_co) -> Self: ...
    def __init__(self, /, statistic: _FloatOrArrayT_co, pvalue: _FloatOrArrayT_co, *, df: _FloatOrArrayT_co) -> None: ...

class TtestResult(  # type: ignore[misc]  # mypy false positive
    TtestResultBase[_FloatOrArrayT_co, _IntFloatOrArrayT_co],
    tuple[_FloatOrArrayT_co, _FloatOrArrayT_co],
    Generic[_FloatOrArrayT_co, _IntFloatOrArrayT_co],
):
    _alternative: Alternative
    _standard_error: _FloatOrArrayT_co
    _estimate: _FloatOrArrayT_co
    _statistic_np: _FloatOrArrayT_co
    _dtype: np.dtype[npc.floating]
    _xp: ModuleType

    def __init__(  # pyright: ignore[reportInconsistentConstructor]
        self,
        /,
        statistic: _FloatOrArrayT_co,
        pvalue: _FloatOrArrayT_co,
        df: _IntFloatOrArrayT_co,
        alternative: Alternative,
        standard_error: _FloatOrArrayT_co,
        estimate: _FloatOrArrayT_co,
        statistic_np: _FloatOrArrayT_co | None = None,
        xp: ModuleType | None = None,
    ) -> None: ...
    def confidence_interval(self, /, confidence_level: float = 0.95) -> ConfidenceInterval[_FloatOrArrayT_co]: ...

class KstestResult(
    _TestResultBunch[_FloatOrArrayT_co, _FloatOrArrayT_co],
    tuple[_FloatOrArrayT_co, _FloatOrArrayT_co],
    Generic[_FloatOrArrayT_co, _SignOrArrayT_co],
):
    @property
    def statistic_location(self, /) -> _FloatOrArrayT_co | Any: ...
    @property
    def statistic_sign(self, /) -> _SignOrArrayT_co: ...

    #
    def __new__(
        _cls,
        statistic: _FloatOrArrayT_co,
        pvalue: _FloatOrArrayT_co,
        *,
        statistic_location: _FloatOrArrayT_co,
        statistic_sign: _SignOrArrayT_co,
    ) -> Self: ...
    def __init__(
        self,
        /,
        statistic: _FloatOrArrayT_co,
        pvalue: _FloatOrArrayT_co,
        *,
        statistic_location: _FloatOrArrayT_co,
        statistic_sign: _SignOrArrayT_co,
    ) -> None: ...

Ks_2sampResult = KstestResult

type _KstestResult0 = KstestResult[np.float64, np.int8]
# we can't use a generic shape-type here due to a variance bug in pyright
type _KstestResult1 = KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]]
type _KstestResult2 = KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]]
type _KstestResultN = KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]]

class LinregressResult(
    BunchMixin[tuple[_FloatOrArrayT_co, _FloatOrArrayT_co, _FloatOrArrayT_co, _FloatOrArrayT_co, _FloatOrArrayT_co]],
    tuple[_FloatOrArrayT_co, _FloatOrArrayT_co, _FloatOrArrayT_co, _FloatOrArrayT_co, _FloatOrArrayT_co],
    Generic[_FloatOrArrayT_co],
):
    def __new__(
        _cls,
        slope: _FloatOrArrayT_co,
        intercept: _FloatOrArrayT_co,
        rvalue: _FloatOrArrayT_co,
        pvalue: _FloatOrArrayT_co,
        stderr: _FloatOrArrayT_co,
        *,
        intercept_stderr: _FloatOrArrayT_co,
    ) -> Self: ...
    def __init__(
        self,
        /,
        slope: _FloatOrArrayT_co,
        intercept: _FloatOrArrayT_co,
        rvalue: _FloatOrArrayT_co,
        pvalue: _FloatOrArrayT_co,
        stderr: _FloatOrArrayT_co,
        *,
        intercept_stderr: _FloatOrArrayT_co,
    ) -> None: ...
    @property
    def slope(self, /) -> _FloatOrArrayT_co: ...
    @property
    def intercept(self, /) -> _FloatOrArrayT_co: ...
    @property
    def rvalue(self, /) -> _FloatOrArrayT_co: ...
    @property
    def pvalue(self, /) -> _FloatOrArrayT_co: ...
    @property
    def stderr(self, /) -> _FloatOrArrayT_co: ...
    @property
    def intercept_stderr(self, /) -> _FloatOrArrayT_co: ...

# keep in sync with `hmean` and `pmean`
# NOTE: `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def gmean[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    dtype: Any = None,
    weights: XPArray | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@inexact
def gmean[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT, _JustAnyShape],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # ?d +int
def gmean(
    a: onp.ArrayND[npc.integer | np.bool, _JustAnyShape],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # 1d T@inexact
def gmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict1D[InexactT, InexactT],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 1d +float
def gmean(
    a: onp.ToArrayStrict1D[float, npc.integer | np.bool],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~complex
def gmean(
    a: list[complex],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 2d T@inexact
def gmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d +float
def gmean(
    a: onp.ToArrayStrict2D[float, npc.integer | np.bool],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def gmean(
    a: Sequence[list[complex]],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # Nd T@inexact
def gmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    axis: int | tuple[int, ...] = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd T@inexact, keepdims=True
def gmean[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # Nd T@inexact, axis=None
def gmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    axis: None,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # Nd float
def gmean(
    a: onp.SequenceND[Sequence[float]],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd float, axis=<tuple>
def gmean(
    a: onp.SequenceND[float],
    axis: tuple[int, ...],
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd float, keepdims=True
def gmean(
    a: onp.SequenceND[float],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~complex
def gmean(
    a: onp.SequenceND[list[complex]],
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~complex, keepdims=True
def gmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~complex, axis=None
def gmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    axis: None,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # Nd +int
def gmean(
    a: onp.ArrayND[npc.integer | np.bool],
    axis: int | tuple[int, ...] = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd +int, keepdims=True
def gmean[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.integer | np.bool, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd +float, axis=None
def gmean(
    a: onp.ToArrayND[float, npc.integer | np.bool],
    axis: None,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d, dtype=<known>
def gmean[InexactT: npc.inexact](
    a: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    axis: int = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # 1d, dtype=<known>
def gmean[InexactT: npc.inexact](
    a: onp.ToComplexStrict1D,
    axis: int = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 2d, dtype=<known>
def gmean[InexactT: npc.inexact](
    a: onp.ToComplexStrict2D,
    axis: int = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # Nd, dtype=<known>
def gmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd, dtype=<known>, keepdims=True
def gmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT]: ...
@overload  # Nd, dtype=<known>, axis=None
def gmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    axis: None,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # dtype=? (fallback)
def gmean(
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    *,
    dtype: str | type,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> Any: ...

# keep in sync with `gmean` and `pmean`
# NOTE: `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def hmean[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    dtype: Any = None,
    *,
    weights: XPArray | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@inexact
def hmean[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT, _JustAnyShape],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # ?d +int
def hmean(
    a: onp.ArrayND[npc.integer | np.bool, _JustAnyShape],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # 1d T@inexact
def hmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict1D[InexactT, InexactT],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloat1D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 1d +float
def hmean(
    a: onp.ToArrayStrict1D[float, npc.integer | np.bool],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloat1D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~complex
def hmean(
    a: list[complex],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloat1D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 2d T@inexact
def hmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d +float
def hmean(
    a: onp.ToArrayStrict2D[float, npc.integer | np.bool],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def hmean(
    a: Sequence[list[complex]],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # Nd T@inexact
def hmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    axis: int | tuple[int, ...] = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd T@inexact, keepdims=True
def hmean[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # Nd T@inexact, axis=None
def hmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    axis: None,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # Nd float
def hmean(
    a: onp.SequenceND[Sequence[float]],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd float, axis=<tuple>
def hmean(
    a: onp.SequenceND[float],
    axis: tuple[int, ...],
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd float, keepdims=True
def hmean(
    a: onp.SequenceND[float],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~complex
def hmean(
    a: onp.SequenceND[list[complex]],
    axis: int = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~complex, keepdims=True
def hmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~complex, axis=None
def hmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    axis: None,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # Nd +int
def hmean(
    a: onp.ArrayND[npc.integer | np.bool],
    axis: int | tuple[int, ...] = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd +int, keepdims=True
def hmean[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.integer | np.bool, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd +float, axis=None
def hmean(
    a: onp.ToArrayND[float, npc.integer | np.bool],
    axis: None,
    dtype: None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d, dtype=<known>
def hmean[InexactT: npc.inexact](
    a: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    axis: int = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # 1d, dtype=<known>
def hmean[InexactT: npc.inexact](
    a: onp.ToComplexStrict1D,
    axis: int = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 2d, dtype=<known>
def hmean[InexactT: npc.inexact](
    a: onp.ToComplexStrict2D,
    axis: int = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # Nd, dtype=<known>
def hmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd, dtype=<known>, keepdims=True
def hmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    *,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT]: ...
@overload  # Nd, dtype=<known>, axis=None
def hmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    axis: None,
    dtype: onp.ToDType[InexactT],
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # dtype=? (fallback)
def hmean(
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    *,
    dtype: str | type,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> Any: ...

# keep in sync with `gmean` and `hmean`
# NOTE: `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def pmean[ArrayT: XPArray](
    a: ArrayT,
    p: float,
    *,
    axis: int | tuple[int, ...] | None = 0,
    dtype: Any = None,
    weights: XPArray | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@inexact
def pmean[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT, _JustAnyShape],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # ?d +int
def pmean(
    a: onp.ArrayND[npc.integer | np.bool, _JustAnyShape],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # 1d T@inexact
def pmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict1D[InexactT, InexactT],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 1d +float
def pmean(
    a: onp.ToArrayStrict1D[float, npc.integer | np.bool],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~complex
def pmean(
    a: list[complex],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 2d T@inexact
def pmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d +float
def pmean(
    a: onp.ToArrayStrict2D[float, npc.integer | np.bool],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def pmean(
    a: Sequence[list[complex]],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # Nd T@inexact
def pmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    p: float,
    *,
    axis: int | tuple[int, ...] = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd T@inexact, keepdims=True
def pmean[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    p: float,
    *,
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # Nd T@inexact, axis=None
def pmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    p: float,
    *,
    axis: None,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # Nd float
def pmean(
    a: onp.SequenceND[Sequence[float]],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd float, axis=<tuple>
def pmean(
    a: onp.SequenceND[float],
    p: float,
    *,
    axis: tuple[int, ...],
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd float, keepdims=True
def pmean(
    a: onp.SequenceND[float],
    p: float,
    *,
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~complex
def pmean(
    a: onp.SequenceND[list[complex]],
    p: float,
    *,
    axis: int = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~complex, keepdims=True
def pmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    p: float,
    *,
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~complex, axis=None
def pmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    p: float,
    *,
    axis: None,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # Nd +int
def pmean(
    a: onp.ArrayND[npc.integer | np.bool],
    p: float,
    *,
    axis: int | tuple[int, ...] = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd +int, keepdims=True
def pmean[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.integer | np.bool, ShapeT],
    p: float,
    *,
    axis: int | tuple[int, ...] | None = 0,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd +float, axis=None
def pmean(
    a: onp.ToArrayND[float, npc.integer | np.bool],
    p: float,
    *,
    axis: None,
    dtype: None = None,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d, dtype=<known>
def pmean[InexactT: npc.inexact](
    a: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    p: float,
    *,
    axis: int = 0,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # 1d, dtype=<known>
def pmean[InexactT: npc.inexact](
    a: onp.ToComplexStrict1D,
    p: float,
    *,
    axis: int = 0,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 2d, dtype=<known>
def pmean[InexactT: npc.inexact](
    a: onp.ToComplexStrict2D,
    p: float,
    *,
    axis: int = 0,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # Nd, dtype=<known>
def pmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    p: float,
    *,
    axis: int | tuple[int, ...] = 0,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd, dtype=<known>, keepdims=True
def pmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    p: float,
    *,
    axis: int | tuple[int, ...] | None = 0,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT]: ...
@overload  # Nd, dtype=<known>, axis=None
def pmean[InexactT: npc.inexact](
    a: onp.ToComplexND,
    p: float,
    *,
    axis: None,
    dtype: onp.ToDType[InexactT],
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # dtype=? (fallback)
def pmean(
    a: onp.ToComplexND,
    p: float,
    *,
    axis: int | tuple[int, ...] | None = 0,
    dtype: str | type,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> Any: ...

# NOTE: The three mypy `overload-overlap` errors are false positive
@overload  # array API
def mode[ArrayT: XPArray](
    a: ArrayT, axis: int | tuple[int, ...] | None = 0, nan_policy: NanPolicy = "propagate", keepdims: bool = False
) -> ModeResult[ArrayT, ArrayT]: ...
@overload  # int {0,1}d, keepdims=False (default)
def mode(
    a: int | Sequence[int], axis: int | None = 0, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> ModeResult[np.int_, np.intp]: ...
@overload  # int ?d, axis=None, keepdims=False (default)
def mode(
    a: int | onp.SequenceND[int], axis: None, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> ModeResult[np.int_, np.intp]: ...
@overload  # int ?d, keepdims=True (keyword)
def mode(
    a: int | onp.SequenceND[int],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> ModeResult[onp.ArrayND[np.int_], onp.ArrayND[np.intp]]: ...
@overload  # int >1d, axis: int (default)
def mode(  # type: ignore[overload-overlap]
    a: Sequence[onp.SequenceND[int]], axis: int = 0, nan_policy: NanPolicy = "propagate", keepdims: bool = False
) -> ModeResult[onp.ArrayND[np.int_], onp.ArrayND[np.intp]]: ...
@overload  # float {0,1}d, keepdims=False (default)
def mode(
    a: op.Just[float] | Sequence[op.Just[float]],
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> ModeResult[np.float64, np.intp]: ...
@overload  # float ?d, axis=None, keepdims=False (default)
def mode(
    a: op.Just[float] | onp.SequenceND[op.Just[float]],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> ModeResult[np.float64, np.intp]: ...
@overload  # float ?d, keepdims=True (keyword)
def mode(
    a: op.Just[float] | onp.SequenceND[op.Just[float]],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> ModeResult[onp.ArrayND[np.float64], onp.ArrayND[np.intp]]: ...
@overload  # float >1d, axis: int (default)
def mode(  # type: ignore[overload-overlap]
    a: Sequence[onp.SequenceND[op.Just[float]]], axis: int = 0, nan_policy: NanPolicy = "propagate", keepdims: bool = False
) -> ModeResult[onp.ArrayND[np.float64], onp.ArrayND[np.intp]]: ...
@overload  # T@number ?d, keepdims=False (default)  (workaround)
def mode[ST: npc.number](  # type: ignore[overload-overlap,unused-ignore]
    a: onp.ArrayND[ST, _JustAnyShape], axis: int = 0, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> ModeResult[ST | Any, np.intp | Any]: ...
@overload  # T@number {0,1}d, keepdims=False (default)
def mode[ST: npc.number](
    a: ST | onp.ToArrayStrict1D[Never, ST], axis: int | None = 0, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> ModeResult[ST, np.intp]: ...
@overload  # T@number ?d, axis=None, keepdims=False (default)
def mode[ST: npc.number](
    a: ST | onp.ToArrayND[Never, ST], axis: None, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> ModeResult[ST, np.intp]: ...
@overload  # T@number ?d, keepdims=True (keyword)
def mode[ST: npc.number](
    a: ST | onp.ToArrayND[Never, ST],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> ModeResult[onp.ArrayND[ST], onp.ArrayND[np.intp]]: ...
@overload  # T@number >1d, axis: int (default)
def mode[ST: npc.number](
    a: onp.CanArray[onp.AtLeast2D, np.dtype[ST]], axis: int = 0, nan_policy: NanPolicy = "propagate", keepdims: bool = False
) -> ModeResult[onp.ArrayND[ST], onp.ArrayND[np.intp]]: ...
@overload  # real ?d, axis=None, keepdims=False (default)
def mode(
    a: float | _Real0D | onp.ToArrayND[float, _Real0D],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> ModeResult[np.float64 | Any, np.intp]: ...
@overload  # real ?d, keepdims=True (keyword)
def mode(
    a: float | _Real0D | onp.ToArrayND[float, _Real0D],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> ModeResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.intp]]: ...
@overload  # number ?d
def mode(
    a: complex | npc.number | onp.ToArrayND[complex, npc.number],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ModeResult: ...

#
@overload  # array API
def tmean[ArrayT: XPArray](
    a: ArrayT,
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@inexact, axis=None  (default)
def tmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # ?d +f64, axis=None  (default)
def tmean(
    a: onp.ToArrayND[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d ~complex, axis=None  (default)
def tmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # ?d T@inexact, axis=<given>
def tmean[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT, _JustAnyShape],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # ?d +integer, axis=<given>
def tmean(
    a: onp.ArrayND[npc.integer | np.bool, _JustAnyShape],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # 1d T@inexact, axis=<given>
def tmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict1D[InexactT, InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 1d +f64, axis=<given>
def tmean(
    a: onp.ToArrayStrict1D[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~complex, axis=<given>
def tmean(
    a: list[complex],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 2d T@inexact, axis=<given>
def tmean[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d +f64, axis=<given>
def tmean(
    a: onp.ToArrayStrict2D[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex, axis=<given>
def tmean(
    a: Sequence[list[complex]],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # Nd T@inexact, axis=<given>
def tmean[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int | tuple[int, ...],
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd +f64, axis=<given>
def tmean(
    a: onp.ToArrayND[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: int | tuple[int, ...],
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # S@Nd T@inexact, keepdims=True
def tmean[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # S@Nd +integer, keepdims=True
def tmean[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.integer | np.bool, ShapeT],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # ?d +float, keepdims=True
def tmean(
    a: onp.SequenceND[float],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d ~complex, keepdims=True
def tmean(
    a: onp.SequenceND[list[complex]] | list[complex],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.complex128]: ...

#
# NOTE: `?d` input is assumed to be 1d (0d result), and `Nd` to be >2d input or a tuple `axis` (>0d result)
@overload  # array API
def tvar[ArrayT: XPArray](
    a: ArrayT,
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@inexact
def tvar[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT, _JustAnyShape],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # ?d +integer
def tvar(
    a: onp.ArrayND[npc.integer | np.bool, _JustAnyShape],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # 1d T@inexact
def tvar[InexactT: npc.inexact](
    a: onp.ToArrayStrict1D[InexactT, InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # 1d +f64
def tvar(
    a: onp.ToArrayStrict1D[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~complex
def tvar(
    a: list[complex],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 2d T@inexact
def tvar[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d +f64
def tvar(
    a: onp.ToArrayStrict2D[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def tvar(
    a: Sequence[list[complex]],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # Nd T@inexact
def tvar[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd +f64
def tvar(
    a: onp.ToArrayND[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # ?d T@inexact, axis=None
def tvar[InexactT: npc.inexact](
    a: _ToGenericND[InexactT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: None,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # ?d +f64, axis=None
def tvar(
    a: onp.ToArrayND[float, npc.integer | np.bool],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: None,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d ~complex, axis=None
def tvar(
    a: onp.SequenceND[list[complex]] | list[complex],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    axis: None,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # S@Nd T@inexact, keepdims=True
def tvar[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # S@Nd +integer, keepdims=True
def tvar[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.integer | np.bool, ShapeT],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # ?d +float, keepdims=True
def tvar(
    a: onp.SequenceND[float],
    limits: _RealLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d ~complex, keepdims=True
def tvar(
    a: onp.SequenceND[list[complex]] | list[complex],
    limits: _ComplexLimits | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.complex128]: ...

# NOTE: These have actually different implementations, but the same signature, so we're just being lazy (and slightly incorrect)
tstd = tvar
tsem = tvar

# keep in sync with `tmax`, and structurally with `tvar` and `tmean`
# NOTE: `?d` input is assumed to be 1d (0d result), and `Nd` to be >2d input or a tuple `axis` (>0d result)
@overload  # array API
def tmin[ArrayT: XPArray](
    a: ArrayT,
    lowerlimit: _XPOrFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@inexact
def tmin[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT, _JustAnyShape],
    lowerlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # ?d T@+integer
def tmin[ScalarT: npc.integer | np.bool](
    a: onp.ArrayND[ScalarT, _JustAnyShape],
    lowerlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> ScalarT | Any: ...
@overload  # {0,1}d T@inexact
def tmin[InexactT: npc.inexact](
    a: InexactT | onp.ToArrayStrict1D[InexactT, InexactT],
    lowerlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # {0,1}d T@+integer
def tmin[ScalarT: npc.integer | np.bool](
    a: ScalarT | onp.ToArrayStrict1D[ScalarT, ScalarT],
    lowerlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> ScalarT: ...
@overload  # {0,1}d ~int
def tmin(
    a: int | Sequence[int],
    lowerlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.int_: ...
@overload  # {0,1}d +f64
def tmin(
    a: op.Just[float] | onp.ToJustFloat64Strict1D | list[float],
    lowerlimit: _RealLimit | None = None,
    axis: int | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # {0,1}d ~complex
def tmin(
    a: op.JustComplex | list[complex],
    lowerlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 2d T@inexact
def tmin[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    lowerlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d T@+integer
def tmin[ScalarT: npc.integer | np.bool](
    a: onp.ToArrayStrict2D[ScalarT, ScalarT],
    lowerlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[ScalarT]: ...
@overload  # 2d ~int
def tmin(
    a: Sequence[Sequence[int]],
    lowerlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.int_]: ...
@overload  # 2d +f64
def tmin(
    a: onp.ToJustFloat64Strict2D | Sequence[list[float]],
    lowerlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def tmin(
    a: Sequence[list[complex]],
    lowerlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # Nd T@+number
def tmin[ScalarT: npc.number | np.bool](
    a: _ToGenericND[ScalarT],
    lowerlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[ScalarT] | Any: ...
@overload  # Nd +complex
def tmin(
    a: onp.SequenceND[complex],
    lowerlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...
@overload  # ?d T@+number, axis=None
def tmin[ScalarT: npc.number | np.bool](
    a: _ToGenericND[ScalarT],
    lowerlimit: _ComplexLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> ScalarT: ...
@overload  # ?d ~int, axis=None
def tmin(
    a: onp.SequenceND[Sequence[int]] | Sequence[int],
    lowerlimit: _RealLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.int_: ...
@overload  # ?d +f64, axis=None
def tmin(
    a: onp.ToJustFloat64_ND,
    lowerlimit: _RealLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d ~complex, axis=None
def tmin(
    a: onp.SequenceND[list[complex]] | list[complex],
    lowerlimit: _ComplexLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # S@Nd T@inexact, keepdims=True
def tmin[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    lowerlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # S@Nd T@+integer, keepdims=True
def tmin[ScalarT: npc.integer | np.bool, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[ScalarT, ShapeT],
    lowerlimit: _RealLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # ?d ~int, keepdims=True
def tmin(
    a: onp.SequenceND[list[int]] | list[int],
    lowerlimit: _RealLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.int_]: ...
@overload  # ?d +float, keepdims=True
def tmin(
    a: onp.SequenceND[float],
    lowerlimit: _RealLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d ~complex, keepdims=True
def tmin(
    a: onp.SequenceND[list[complex]] | list[complex],
    lowerlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.complex128]: ...

# keep in sync with `tmin`, and structurally with `tvar` and `tmean`
# NOTE: `?d` input is assumed to be 1d (0d result), and `Nd` to be >2d input or a tuple `axis` (>0d result)
@overload  # array API
def tmax[ArrayT: XPArray](
    a: ArrayT,
    upperlimit: _XPOrFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@inexact
def tmax[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT, _JustAnyShape],
    upperlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> InexactT | Any: ...
@overload  # ?d T@+integer
def tmax[ScalarT: npc.integer | np.bool](
    a: onp.ArrayND[ScalarT, _JustAnyShape],
    upperlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> ScalarT | Any: ...
@overload  # {0,1}d T@inexact
def tmax[InexactT: npc.inexact](
    a: InexactT | onp.ToArrayStrict1D[InexactT, InexactT],
    upperlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> InexactT: ...
@overload  # {0,1}d T@+integer
def tmax[ScalarT: npc.integer | np.bool](
    a: ScalarT | onp.ToArrayStrict1D[ScalarT, ScalarT],
    upperlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> ScalarT: ...
@overload  # {0,1}d ~int
def tmax(
    a: int | Sequence[int],
    upperlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.int_: ...
@overload  # {0,1}d +f64
def tmax(
    a: op.Just[float] | onp.ToJustFloat64Strict1D | list[float],
    upperlimit: _RealLimit | None = None,
    axis: int | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # {0,1}d ~complex
def tmax(
    a: op.JustComplex | list[complex],
    upperlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 2d T@inexact
def tmax[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    upperlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d T@+integer
def tmax[ScalarT: npc.integer | np.bool](
    a: onp.ToArrayStrict2D[ScalarT, ScalarT],
    upperlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[ScalarT]: ...
@overload  # 2d ~int
def tmax(
    a: Sequence[Sequence[int]],
    upperlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.int_]: ...
@overload  # 2d +f64
def tmax(
    a: onp.ToJustFloat64Strict2D | Sequence[list[float]],
    upperlimit: _RealLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def tmax(
    a: Sequence[list[complex]],
    upperlimit: _ComplexLimit | None = None,
    axis: int = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # Nd T@+number
def tmax[ScalarT: npc.number | np.bool](
    a: _ToGenericND[ScalarT],
    upperlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[ScalarT] | Any: ...
@overload  # Nd +complex
def tmax(
    a: onp.SequenceND[complex],
    upperlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...
@overload  # ?d T@+number, axis=None
def tmax[ScalarT: npc.number | np.bool](
    a: _ToGenericND[ScalarT],
    upperlimit: _ComplexLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> ScalarT: ...
@overload  # ?d ~int, axis=None
def tmax(
    a: onp.SequenceND[Sequence[int]] | Sequence[int],
    upperlimit: _RealLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.int_: ...
@overload  # ?d +f64, axis=None
def tmax(
    a: onp.ToJustFloat64_ND,
    upperlimit: _RealLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d ~complex, axis=None
def tmax(
    a: onp.SequenceND[list[complex]] | list[complex],
    upperlimit: _ComplexLimit | None = None,
    *,
    axis: None,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # S@Nd T@inexact, keepdims=True
def tmax[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    upperlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # S@Nd T@+integer, keepdims=True
def tmax[ScalarT: npc.integer | np.bool, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[ScalarT, ShapeT],
    upperlimit: _RealLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # ?d ~int, keepdims=True
def tmax(
    a: onp.SequenceND[list[int]] | list[int],
    upperlimit: _RealLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.int_]: ...
@overload  # ?d +float, keepdims=True
def tmax(
    a: onp.SequenceND[float],
    upperlimit: _RealLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d ~complex, keepdims=True
def tmax(
    a: onp.SequenceND[list[complex]] | list[complex],
    upperlimit: _ComplexLimit | None = None,
    axis: int | tuple[int, ...] | None = 0,
    inclusive: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.complex128]: ...

#
# NOTE: `?d` input is assumed to be 1d (0d result), and `Nd` to be >2d input or a tuple `axis` (>0d result)
@overload  # array API
def gstd[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> ArrayT: ...
@overload
def gstd(
    a: _ToFloatStrictND, axis: int = 0, ddof: int = 1, *, keepdims: L[False] = False, nan_policy: NanPolicy = "propagate"
) -> np.float64 | Any: ...
@overload
def gstd[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT], axis: None, ddof: int = 1, *, keepdims: L[False] = False, nan_policy: NanPolicy = "propagate"
) -> InexactT: ...
@overload
def gstd(
    a: onp.ToFloatND, axis: None, ddof: int = 1, *, keepdims: L[False] = False, nan_policy: NanPolicy = "propagate"
) -> np.float64: ...
@overload
def gstd[InexactT: npc.inexact](
    a: onp.ToArrayStrict1D[InexactT, InexactT],
    axis: int = 0,
    ddof: int = 1,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> InexactT: ...
@overload
def gstd(
    a: onp.ToFloat64Strict1D,
    axis: int | None = 0,
    ddof: int = 1,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload
def gstd[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    axis: int = 0,
    ddof: int = 1,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[InexactT]: ...
@overload
def gstd(
    a: onp.ToFloat64Strict2D, axis: int = 0, ddof: int = 1, *, keepdims: L[False] = False, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64]: ...
@overload
def gstd(
    a: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64]: ...
@overload
def gstd(
    a: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    *,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def moment[ArrayT: XPArray](
    a: ArrayT,
    order: onp.ToInt | onp.ToIntND | XPArray = 1,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _XPOrFloat | None = None,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d ~f64, order: 0d
def moment(
    a: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    order: onp.ToInt = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # ?d ~T: floating, order: 0d
def moment[FloatT: npc.floating](
    a: onp.ArrayND[FloatT, _JustAnyShape],
    order: int = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[False] = False,
) -> FloatT | Any: ...
@overload  # 1d ~f64, order: 0d
def moment(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToInt = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~T: floating, order: 0d
def moment[FloatT: npc.floating](
    a: onp.ToArrayStrict1D[FloatT, FloatT],
    order: int = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # 2d ~f64, order: 0d
def moment(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToInt = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~T: floating, order: 0d
def moment[FloatT: npc.floating](
    a: onp.ToArrayStrict2D[FloatT, FloatT],
    order: int = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[False] = False,
) -> onp.Array1D[FloatT]: ...
@overload  # 3d ~f64, order: 0d
def moment(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToInt = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # 3d ~T: floating, order: 0d
def moment[FloatT: npc.floating](
    a: onp.ToArrayStrict3D[FloatT, FloatT],
    order: int = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[False] = False,
) -> onp.Array2D[FloatT]: ...
@overload  # nd ~f64, order: 0d
def moment(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToInt = 1,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # nd ~f64, order: 0d, axis=None  (positional)
def moment(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToInt,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # nd ~f64, order: 0d, axis=None  (keyword)
def moment(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToInt = 1,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # nd ~f64, order: nd
def moment(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToIntND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # nd ~f64, keepdims=True
def moment(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    order: onp.ToInt | onp.ToIntND = 1,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # nd ~T: floating, order: 0d
def moment[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    order: int = 1,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[False] = False,
) -> onp.ArrayND[FloatT] | Any: ...
@overload  # nd ~T: floating, order: 0d, axis=None  (positional)
def moment[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    order: int,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    *,
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # nd ~T: floating, order: 0d, axis=None  (keyword)
def moment[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    order: int = 1,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # nd ~f32, order: nd
def moment(
    a: onp.ToFloat32_ND,
    order: onp.ToArrayND[op.JustInt, npc.integer32 | npc.integer64],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: _AsFloat64 | None = None,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # nd ~f80, order: nd
def moment(
    a: onp.ToJustLongDoubleND,
    order: onp.ToIntND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: onp.ToFloat | None = None,
    keepdims: bool = False,
) -> onp.ArrayND[np.longdouble]: ...
@overload  # nd ~T: floating, order: 0d, keepdims=True
def moment[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    order: int = 1,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: op.Just[float] | int | op.Just[FloatT] | None = None,
    keepdims: L[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # 1d +floating, order: 0d
def moment(
    a: onp.ToFloatStrict1D,
    order: onp.ToInt = 1,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: onp.ToFloat | None = None,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # nd +floating, order: 0d
def moment(
    a: onp.ToFloatND,
    order: onp.ToInt = 1,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: onp.ToFloat | None = None,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...
@overload  # nd +floating, order: 0d, axis=None
def moment(
    a: onp.ToFloatND,
    order: onp.ToInt = 1,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: onp.ToFloat | None = None,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # nd +floating, order: nd
def moment(
    a: onp.ToFloatND,
    order: onp.ToIntND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: onp.ToFloat | None = None,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # nd +floating, keepdims=True
def moment(
    a: onp.ToFloatND,
    order: onp.ToInt | onp.ToIntND = 1,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    center: onp.ToFloat | None = None,
    keepdims: L[True],
) -> onp.ArrayND[np.float64 | Any]: ...

# keep in sync with kurtosis
@overload  # array API
def skew[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d ~f64
def skew(
    a: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # ?d ~T
def skew[FloatT: npc.floating](
    a: onp.ArrayND[FloatT, _JustAnyShape],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT | Any: ...
@overload  # 1d ~f64
def skew(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~T
def skew[FloatT: npc.floating](
    a: onp.ToArrayStrict1D[FloatT, FloatT],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # 2d ~f64
def skew(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~T
def skew[FloatT: npc.floating](
    a: onp.ToArrayStrict2D[FloatT, FloatT],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[FloatT]: ...
@overload  # 3d ~f64
def skew(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # 3d ~T
def skew[FloatT: npc.floating](
    a: onp.ToArrayStrict3D[FloatT, FloatT],
    axis: int = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array2D[FloatT]: ...
@overload  # nd ~f64
def skew(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: int | tuple[int, ...] = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # nd ~f64, axis=None
def skew(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: None,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # nd ~f64, keepdims=True
def skew(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: int | tuple[int, ...] | None = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # nd ~T
def skew[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    axis: int | tuple[int, ...] = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[FloatT] | Any: ...
@overload  # nd ~T, axis=None
def skew[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    axis: None,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # nd ~T, keepdims=True
def skew[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    axis: int | tuple[int, ...] | None = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # nd +floating
def skew(
    a: onp.ToFloatND,
    axis: int | tuple[int, ...] = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...
@overload  # nd +floating, axis=None
def skew(
    a: onp.ToFloatND, axis: None, bias: bool = True, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> np.float64 | Any: ...
@overload  # nd +floating, keepdims=True
def skew(
    a: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64 | Any]: ...

# keep in sync with skew
@overload  # array API
def kurtosis[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d ~f64
def kurtosis(
    a: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # ?d ~T
def kurtosis[FloatT: npc.floating](
    a: onp.ArrayND[FloatT, _JustAnyShape],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT | Any: ...
@overload  # 1d ~f64
def kurtosis(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~T
def kurtosis[FloatT: npc.floating](
    a: onp.ToArrayStrict1D[FloatT, FloatT],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # 2d ~f64
def kurtosis(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~T
def kurtosis[FloatT: npc.floating](
    a: onp.ToArrayStrict2D[FloatT, FloatT],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array1D[FloatT]: ...
@overload  # 3d ~f64
def kurtosis(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # 3d ~T
def kurtosis[FloatT: npc.floating](
    a: onp.ToArrayStrict3D[FloatT, FloatT],
    axis: int = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.Array2D[FloatT]: ...
@overload  # nd ~f64
def kurtosis(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: int | tuple[int, ...] = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # nd ~f64, axis=None
def kurtosis(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: None,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # nd ~f64, keepdims=True
def kurtosis(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: int | tuple[int, ...] | None = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # nd ~T
def kurtosis[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    axis: int | tuple[int, ...] = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[FloatT] | Any: ...
@overload  # nd ~T, axis=None
def kurtosis[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    axis: None,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # nd ~T, keepdims=True
def kurtosis[FloatT: npc.floating](
    a: onp.ToArrayND[FloatT, FloatT],
    axis: int | tuple[int, ...] | None = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # nd +floating
def kurtosis(
    a: onp.ToFloatND,
    axis: int | tuple[int, ...] = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...
@overload  # nd +floating, axis=None
def kurtosis(
    a: onp.ToFloatND,
    axis: None,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # nd +floating, keepdims=True
def kurtosis(
    a: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    fisher: bool = True,
    bias: bool = True,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64 | Any]: ...

#
@overload  # array API
def describe[ArrayT: XPArray](
    a: ArrayT, axis: int | None = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[ArrayT, ArrayT]: ...
@overload  # ?d T@integer, axis=None
def describe[IntT: npc.integer](
    a: onp.ArrayND[IntT], axis: None, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[IntT, np.float64]: ...
@overload  # ?d T@floating, axis=None
def describe[FloatT: npc.floating](
    a: onp.ArrayND[FloatT], axis: None, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[FloatT, FloatT]: ...
@overload  # ?d T@integer
def describe[IntT: npc.integer](
    a: onp.ArrayND[IntT, _JustAnyShape], axis: int = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[IntT | Any, np.float64 | Any]: ...
@overload  # ?d T@floating
def describe[FloatT: npc.floating](
    a: onp.ArrayND[FloatT, _JustAnyShape], axis: int = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[FloatT | Any, FloatT | Any]: ...
@overload  # 1d int
def describe(
    a: Sequence[int], axis: int | None = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[np.int_, np.float64]: ...
@overload  # 1d float
def describe(
    a: list[float], axis: int | None = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[np.float64, np.float64]: ...
@overload  # 1d T@integer
def describe[IntT: npc.integer](
    a: onp.Array1D[IntT], axis: int | None = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[IntT, np.float64]: ...
@overload  # 1d T@floating
def describe[FloatT: npc.floating](
    a: onp.Array1D[FloatT], axis: int | None = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[FloatT, FloatT]: ...
@overload  # 2d int
def describe(
    a: Sequence[Sequence[int]], axis: int = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[onp.Array1D[np.int_], onp.Array1D[np.float64]]: ...
@overload  # 2d int, axis=None
def describe(
    a: Sequence[Sequence[int]], axis: None, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[np.int_, np.float64]: ...
@overload  # 2d float
def describe(
    a: Sequence[list[float]], axis: int = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
@overload  # 2d float, axis=None
def describe(
    a: Sequence[list[float]], axis: None, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[np.float64, np.float64]: ...
@overload  # 2d T@integer
def describe[IntT: npc.integer](
    a: onp.Array2D[IntT], axis: int = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[onp.Array1D[IntT], onp.Array1D[np.float64]]: ...
@overload  # 2d T@floating
def describe[FloatT: npc.floating](
    a: onp.Array2D[FloatT], axis: int = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[onp.Array1D[FloatT], onp.Array1D[FloatT]]: ...
@overload  # fallback
def describe(
    a: _ToFloatOrND, axis: int | None = 0, ddof: int = 1, bias: bool = True, nan_policy: NanPolicy = "propagate"
) -> DescribeResult[Any, Any]: ...

# keep in sync with `kurtosistest` and `normaltest`
# NOTE: in practice, `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def skewtest[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: bool = False,
) -> SkewtestResult[ArrayT]: ...
@overload  # ?d ~f64, axis=None
def skewtest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[np.float64]: ...
@overload  # ?d ~f64, axis=<given>  (default)
def skewtest(
    a: onp.ArrayND[npc.floating64 | npc.integer, _JustAnyShape],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[np.float64 | Any]: ...
@overload  # 1d ~f64, axis=<given>  (default)
def skewtest(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[np.float64]: ...
@overload  # 2d ~f64, axis=<given>  (default)
def skewtest(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[onp.Array1D[np.float64]]: ...
@overload  # Nd ~f64, axis=<given>  (default)
def skewtest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~f64, keepdims=True
def skewtest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.floating64 | npc.integer, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> SkewtestResult[onp.ArrayND[np.float64, ShapeT]]: ...
@overload  # ?d ~f64, keepdims=True
def skewtest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> SkewtestResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def skewtest(
    a: onp.ToJustFloat32_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[np.float32]: ...
@overload  # ?d ~f32, axis=<given>  (default)
def skewtest(
    a: onp.ArrayND[np.float32, _JustAnyShape],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[np.float32 | Any]: ...
@overload  # 1d ~f32, axis=<given>  (default)
def skewtest(
    a: onp.ToJustFloat32Strict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[np.float32]: ...
@overload  # 2d ~f32, axis=<given>  (default)
def skewtest(
    a: onp.ToJustFloat32Strict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[onp.Array1D[np.float32]]: ...
@overload  # Nd ~f32, axis=<given>  (default)
def skewtest(
    a: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[onp.ArrayND[np.float32] | Any]: ...
@overload  # Nd ~f32, keepdims=True
def skewtest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[np.float32, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> SkewtestResult[onp.ArrayND[np.float32, ShapeT]]: ...
@overload  # ?d ~f32, keepdims=True
def skewtest(
    a: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> SkewtestResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d floating, axis=None
def skewtest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[np.float64 | Any]: ...
@overload  # Nd floating, axis=<given>  (default)
def skewtest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> SkewtestResult[onp.ArrayND[np.float64 | Any] | Any]: ...
@overload  # Nd floating, keepdims=True
def skewtest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.floating, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> SkewtestResult[onp.ArrayND[np.float64 | Any, ShapeT]]: ...
@overload  # ?d floating, keepdims=True
def skewtest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> SkewtestResult[onp.ArrayND[np.float64 | Any]]: ...

# keep in sync with `skewtest` and `normaltest`
# NOTE: in practice, `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def kurtosistest[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: bool = False,
) -> KurtosistestResult[ArrayT]: ...
@overload  # ?d ~f64, axis=None
def kurtosistest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[np.float64]: ...
@overload  # ?d ~f64, axis=<given>  (default)
def kurtosistest(
    a: onp.ArrayND[npc.floating64 | npc.integer, _JustAnyShape],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[np.float64 | Any]: ...
@overload  # 1d ~f64, axis=<given>  (default)
def kurtosistest(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[np.float64]: ...
@overload  # 2d ~f64, axis=<given>  (default)
def kurtosistest(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[onp.Array1D[np.float64]]: ...
@overload  # Nd ~f64, axis=<given>  (default)
def kurtosistest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~f64, keepdims=True
def kurtosistest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.floating64 | npc.integer, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> KurtosistestResult[onp.ArrayND[np.float64, ShapeT]]: ...
@overload  # ?d ~f64, keepdims=True
def kurtosistest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> KurtosistestResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def kurtosistest(
    a: onp.ToJustFloat32_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[np.float32]: ...
@overload  # ?d ~f32, axis=<given>  (default)
def kurtosistest(
    a: onp.ArrayND[np.float32, _JustAnyShape],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[np.float32 | Any]: ...
@overload  # 1d ~f32, axis=<given>  (default)
def kurtosistest(
    a: onp.ToJustFloat32Strict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[np.float32]: ...
@overload  # 2d ~f32, axis=<given>  (default)
def kurtosistest(
    a: onp.ToJustFloat32Strict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[onp.Array1D[np.float32]]: ...
@overload  # Nd ~f32, axis=<given>  (default)
def kurtosistest(
    a: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[onp.ArrayND[np.float32] | Any]: ...
@overload  # Nd ~f32, keepdims=True
def kurtosistest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[np.float32, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> KurtosistestResult[onp.ArrayND[np.float32, ShapeT]]: ...
@overload  # ?d ~f32, keepdims=True
def kurtosistest(
    a: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> KurtosistestResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d floating, axis=None
def kurtosistest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[np.float64 | Any]: ...
@overload  # Nd floating, axis=<given>  (default)
def kurtosistest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> KurtosistestResult[onp.ArrayND[np.float64 | Any] | Any]: ...
@overload  # Nd floating, keepdims=True
def kurtosistest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.floating, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> KurtosistestResult[onp.ArrayND[np.float64 | Any, ShapeT]]: ...
@overload  # ?d floating, keepdims=True
def kurtosistest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> KurtosistestResult[onp.ArrayND[np.float64 | Any]]: ...

# keep in sync with `skewtest` and `kurtosistest`
# NOTE: in practice, `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def normaltest[ArrayT: XPArray](
    a: ArrayT, axis: int | tuple[int, ...] | None = 0, nan_policy: NanPolicy = "propagate", *, keepdims: bool = False
) -> NormaltestResult[ArrayT]: ...
@overload  # ?d ~f64, axis=None
def normaltest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> NormaltestResult[np.float64]: ...
@overload  # ?d ~f64, axis=<given>  (default)
def normaltest(
    a: onp.ArrayND[npc.floating64 | npc.integer, _JustAnyShape],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> NormaltestResult[np.float64 | Any]: ...
@overload  # 1d ~f64, axis=<given>  (default)
def normaltest(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> NormaltestResult[np.float64]: ...
@overload  # 2d ~f64, axis=<given>  (default)
def normaltest(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> NormaltestResult[onp.Array1D[np.float64]]: ...
@overload  # Nd ~f64, axis=<given>  (default)
def normaltest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> NormaltestResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~f64, keepdims=True
def normaltest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.floating64 | npc.integer, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> NormaltestResult[onp.ArrayND[np.float64, ShapeT]]: ...
@overload  # ?d ~f64, keepdims=True
def normaltest(
    a: onp.ToArrayND[float, npc.floating64 | npc.integer],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> NormaltestResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def normaltest(
    a: onp.ToJustFloat32_ND, axis: None, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> NormaltestResult[np.float32]: ...
@overload  # ?d ~f32, axis=<given>  (default)
def normaltest(
    a: onp.ArrayND[np.float32, _JustAnyShape], axis: int = 0, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> NormaltestResult[np.float32 | Any]: ...
@overload  # 1d ~f32, axis=<given>  (default)
def normaltest(
    a: onp.ToJustFloat32Strict1D, axis: int = 0, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> NormaltestResult[np.float32]: ...
@overload  # 2d ~f32, axis=<given>  (default)
def normaltest(
    a: onp.ToJustFloat32Strict2D, axis: int = 0, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> NormaltestResult[onp.Array1D[np.float32]]: ...
@overload  # Nd ~f32, axis=<given>  (default)
def normaltest(
    a: onp.ToJustFloat32_ND, axis: int | tuple[int, ...] = 0, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> NormaltestResult[onp.ArrayND[np.float32] | Any]: ...
@overload  # Nd ~f32, keepdims=True
def normaltest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[np.float32, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> NormaltestResult[onp.ArrayND[np.float32, ShapeT]]: ...
@overload  # ?d ~f32, keepdims=True
def normaltest(
    a: onp.ToJustFloat32_ND, axis: int | tuple[int, ...] | None = 0, nan_policy: NanPolicy = "propagate", *, keepdims: L[True]
) -> NormaltestResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d floating, axis=None
def normaltest(
    a: onp.ToArrayND[npc.floating, npc.floating], axis: None, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> NormaltestResult[np.float64 | Any]: ...
@overload  # Nd floating, axis=<given>  (default)
def normaltest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> NormaltestResult[onp.ArrayND[np.float64 | Any] | Any]: ...
@overload  # Nd floating, keepdims=True
def normaltest[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.floating, ShapeT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> NormaltestResult[onp.ArrayND[np.float64 | Any, ShapeT]]: ...
@overload  # ?d floating, keepdims=True
def normaltest(
    a: onp.ToArrayND[npc.floating, npc.floating],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> NormaltestResult[onp.ArrayND[np.float64 | Any]]: ...

# keep in sync with `skewtest`, `kurtosistest`, and `normaltest` (but with axis=None instead of axis=0)
# NOTE: we assume that explicitly passing `axis` implies that the input is >1d; for 1d input this returns a scalar
@overload  # array API
def jarque_bera[ArrayT: XPArray](
    x: ArrayT, *, axis: int | tuple[int, ...] | None = None, nan_policy: NanPolicy = "propagate", keepdims: bool = False
) -> SignificanceResult[ArrayT]: ...
@overload  # ?d ~f64, axis=None (default)
def jarque_bera(
    x: onp.ToArrayND[float, npc.floating64 | npc.integer],
    *,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # ?d ~f64, axis=<given>
def jarque_bera(
    x: onp.ToArrayND[float, npc.floating64 | npc.integer],
    *,
    axis: int | tuple[int, ...],
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[onp.ArrayND[np.float64]]: ...
@overload  # Nd ~f64, keepdims=True
def jarque_bera[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[npc.floating64 | npc.integer, ShapeT],
    *,
    axis: int | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[np.float64, ShapeT]]: ...
@overload  # ?d ~f64, keepdims=True
def jarque_bera(
    x: onp.ToArrayND[float, npc.floating64 | npc.integer],
    *,
    axis: int | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None (default)
def jarque_bera(
    x: onp.ToJustFloat32_ND, *, axis: None = None, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> SignificanceResult[np.float32]: ...
@overload  # ?d ~f32, axis=<given>
def jarque_bera(
    x: onp.ToJustFloat32_ND, *, axis: int | tuple[int, ...], nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> SignificanceResult[onp.ArrayND[np.float32]]: ...
@overload  # Nd ~f32, keepdims=True
def jarque_bera[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[np.float32, ShapeT],
    *,
    axis: int | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[np.float32, ShapeT]]: ...
@overload  # ?d ~f32, keepdims=True
def jarque_bera(
    x: onp.ToJustFloat32_ND, *, axis: int | tuple[int, ...] | None = None, nan_policy: NanPolicy = "propagate", keepdims: L[True]
) -> SignificanceResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d floating, axis=None (default)
def jarque_bera(
    x: onp.ToArrayND[npc.floating, npc.floating],
    *,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[np.float64 | Any]: ...
@overload  # ?d floating, axis=<given>
def jarque_bera(
    x: onp.ToArrayND[npc.floating, npc.floating],
    *,
    axis: int | tuple[int, ...],
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # Nd floating, keepdims=True
def jarque_bera[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[npc.floating, ShapeT],
    *,
    axis: int | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[np.float64 | Any, ShapeT]]: ...
@overload  # ?d floating, keepdims=True
def jarque_bera(
    x: onp.ToArrayND[npc.floating, npc.floating],
    *,
    axis: int | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[np.float64 | Any]]: ...

# keep in sync with `percentileofscore`
@overload  # ?d, axis=<given>  (workaround)
def scoreatpercentile(
    a: _ToFloatStrictND,
    per: onp.ToFloat | onp.ToFloatND,
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    *,
    axis: int,
) -> onp.ArrayND[np.float64] | Any: ...
@overload
def scoreatpercentile(
    a: onp.ToFloatStrict1D,
    per: onp.ToFloat,
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    axis: int | None = None,
) -> np.float64: ...
@overload
def scoreatpercentile(
    a: onp.ToFloatND,
    per: onp.ToFloat,
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    axis: None = None,
) -> np.float64: ...
@overload
def scoreatpercentile(
    a: onp.ToFloatND,
    per: Sequence[onp.ToFloat],
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    axis: None = None,
) -> onp.Array1D[np.float64]: ...
@overload
def scoreatpercentile[ShapeT: tuple[int, ...]](
    a: onp.ToFloatND,
    per: onp.ArrayND[npc.floating | npc.integer, ShapeT],
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    axis: None = None,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload
def scoreatpercentile(
    a: onp.ToFloatND,
    per: onp.ToFloatND,
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    axis: None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def scoreatpercentile(
    a: onp.ToFloatStrict2D | onp.ToFloatStrict3D,
    per: onp.ToFloat | onp.ToFloatND,
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    *,
    axis: int,
) -> onp.ArrayND[np.float64]: ...
@overload
def scoreatpercentile(
    a: onp.ToFloatND,
    per: onp.ToFloat | onp.ToFloatND,
    limit: _RealRange | tuple[()] = (),
    interpolation_method: _QuantileInterpolation = "fraction",
    axis: int | None = None,
) -> onp.ArrayND[np.float64] | Any: ...

# keep in sync with `scoreatpercentile`
@overload
def percentileofscore(
    a: onp.ToFloat1D, score: onp.ToFloat, kind: _PercentileInterpolation = "rank", nan_policy: NanPolicy = "propagate"
) -> np.float64: ...
@overload
def percentileofscore(
    a: onp.ToFloat1D, score: Sequence[onp.ToFloat], kind: _PercentileInterpolation = "rank", nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64]: ...
@overload
def percentileofscore[ShapeT: tuple[int, ...]](
    a: onp.ToFloat1D,
    score: onp.ArrayND[npc.floating, ShapeT],
    kind: _PercentileInterpolation = "rank",
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload
def percentileofscore(
    a: onp.ToFloat1D, score: onp.ToFloatND, kind: _PercentileInterpolation = "rank", nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64]: ...

#
def cumfreq(
    a: onp.ToFloatND,
    numbins: onp.ToInt = 10,
    defaultreallimits: onp.ToFloat1D | None = None,
    weights: onp.ToFloatND | None = None,
) -> CumfreqResult: ...

#
def relfreq(
    a: onp.ToFloatND,
    numbins: onp.ToInt = 10,
    defaultreallimits: onp.ToFloat1D | None = None,
    weights: onp.ToFloatND | None = None,
) -> RelfreqResult: ...

#
@overload
def obrientransform(*, nan_policy: NanPolicy = "propagate") -> tuple[()]: ...
@overload  # array API
def obrientransform[ArrayT: XPArray](
    x0: ArrayT, /, *samples: XPArray, nan_policy: NanPolicy = "propagate"
) -> tuple[ArrayT, ...]: ...
@overload
def obrientransform(x0: onp.ToFloatND, /, *, nan_policy: NanPolicy = "propagate") -> tuple[onp.ArrayND[np.float64]]: ...
@overload
def obrientransform(
    x0: onp.ToFloatND, x1: onp.ToFloatND, /, *, nan_policy: NanPolicy = "propagate"
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def obrientransform(
    x0: onp.ToFloatND, x1: onp.ToFloatND, x2: onp.ToFloatND, /, *, nan_policy: NanPolicy = "propagate"
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def obrientransform(
    x0: onp.ToFloatND, x1: onp.ToFloatND, x2: onp.ToFloatND, x3: onp.ToFloatND, /, *, nan_policy: NanPolicy = "propagate"
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def obrientransform(*samples: onp.ToFloatND, nan_policy: NanPolicy = "propagate") -> tuple[onp.ArrayND[np.float64], ...]: ...

#
@overload  # array API
def sem[ArrayT: XPArray](
    a: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d ~inexact64 | ~inexact80 | +integer  (workaround)
def sem(
    a: onp.ArrayND[npc.inexact64 | npc.inexact80 | npc.integer | np.bool, _JustAnyShape],
    axis: L[0, -1] = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # ?d ~inexact32  (workaround)
def sem(  # type: ignore[overload-overlap,unused-ignore]
    a: onp.ArrayND[npc.inexact32, _JustAnyShape],
    axis: L[0, -1] = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float32 | Any: ...
@overload  # 1d ~inexact64 | +integer, keepdims=False (default)
def sem(
    a: onp.ToArrayStrict1D[complex, npc.inexact64 | npc.integer | np.bool],
    axis: L[0, -1] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # >1d ~inexact64 | +integer, axis: int (default)
def sem(  # type: ignore[overload-overlap]
    a: onp.CanArray[onp.AtLeast2D, np.dtype[npc.inexact64 | npc.integer | np.bool]] | Sequence[onp.SequenceND[complex]],
    axis: int = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d ~inexact64 | +integer, axis=None, keepdims=False (default)
def sem(
    a: onp.ToArrayND[complex, npc.inexact64 | npc.integer | np.bool],
    axis: None,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d ~inexact64 | +integer, keepdims=True
def sem(
    a: onp.ToArrayND[complex, npc.inexact64 | npc.integer | np.bool],
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # 1d ~inexact32, keepdims=False (default)
def sem(
    a: onp.ToArrayStrict1D[Never, npc.inexact32],
    axis: L[0, -1] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float32: ...
@overload  # >1d ~inexact32, axis: int (default)
def sem(
    a: onp.CanArray[onp.AtLeast2D, np.dtype[npc.inexact32]],
    axis: int = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> onp.ArrayND[np.float32]: ...
@overload  # ?d ~inexact32, axis=None, keepdims=False (default)
def sem(
    a: onp.ToArrayND[Never, npc.inexact32],
    axis: None,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float32: ...
@overload  # ?d ~inexact32, keepdims=True
def sem(
    a: onp.ToArrayND[Never, npc.inexact32],
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float32]: ...
@overload  # 1d +complex, keepdims=False (default)
def sem(
    a: onp.ToComplexStrict1D,
    axis: L[0, -1] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload  # >1d +complex, axis: int (default)
def sem(
    a: onp.CanArray[onp.AtLeast2D, np.dtype[npc.number]],
    axis: int = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # ?d +complex, axis=None, keepdims=False (default)
def sem(
    a: onp.ToComplexND, axis: None, ddof: int = 1, nan_policy: NanPolicy = "propagate", *, keepdims: L[False] = False
) -> np.float64 | Any: ...
@overload  # ?d +complex, keepdims=True
def sem(
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # ?d +complex
def sem(
    a: onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    ddof: int = 1,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...

# NOTE: keep in sync with `gzscore` and `zmap`
@overload  # array API
def zscore[ArrayT: XPArray](a: ArrayT, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate") -> ArrayT: ...
@overload  # +integer, known shape
def zscore[ShapeT: tuple[int, ...]](
    a: nptc.CanArray[ShapeT, np.dtype[npc.integer | np.bool]],
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # known inexact dtype, known shape
def zscore[ShapeT: tuple[int, ...], InexactT: npc.inexact](
    a: nptc.CanArray[ShapeT, np.dtype[InexactT]], axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # float 1d
def zscore(
    a: Sequence[float], axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64]: ...
@overload  # float 2d
def zscore(
    a: Sequence[Sequence[float]], axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array2D[np.float64]: ...
@overload  # float 3d
def zscore(
    a: Sequence[Sequence[Sequence[float]]], axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array3D[np.float64]: ...
@overload  # complex 1d
def zscore(
    a: Sequence[op.JustComplex], axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.complex128]: ...
@overload  # complex 2d
def zscore(
    a: Sequence[Sequence[op.JustComplex]], axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array2D[np.complex128]: ...
@overload  # complex 3d
def zscore(
    a: Sequence[Sequence[Sequence[op.JustComplex]]], axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array3D[np.complex128]: ...
@overload  # floating fallback
def zscore(  # the weird shape-type is a workaround for a bug in pyright's overlapping overload detection on numpy<2.1
    a: onp.ToFloatND, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]]: ...
@overload  # complex fallback
def zscore(
    a: onp.ToJustComplexND, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.complex128 | Any]: ...

# NOTE: keep in sync with `zscore` and `zmap`
@overload  # array API
def gzscore[ArrayT: XPArray](
    a: ArrayT, *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> ArrayT: ...
@overload  # +integer, known shape
def gzscore[ShapeT: tuple[int, ...]](
    a: nptc.CanArray[ShapeT, np.dtype[npc.integer | np.bool]],
    *,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # known inexact dtype, known shape
def gzscore[ShapeT: tuple[int, ...], InexactT: npc.inexact](
    a: nptc.CanArray[ShapeT, np.dtype[InexactT]], *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # float 1d
def gzscore(
    a: Sequence[float], *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64]: ...
@overload  # float 2d
def gzscore(
    a: Sequence[Sequence[float]], *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array2D[np.float64]: ...
@overload  # float 3d
def gzscore(
    a: Sequence[Sequence[Sequence[float]]], *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array3D[np.float64]: ...
@overload  # complex 1d
def gzscore(
    a: Sequence[op.JustComplex], *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.complex128]: ...
@overload  # complex 2d
def gzscore(
    a: Sequence[Sequence[op.JustComplex]], *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array2D[np.complex128]: ...
@overload  # complex 3d
def gzscore(
    a: Sequence[Sequence[Sequence[op.JustComplex]]], *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array3D[np.complex128]: ...
@overload  # floating fallback
def gzscore(  # the weird shape-type is a workaround for a bug in pyright's overlapping overload detection on numpy<2.1
    a: onp.ToFloatND, *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]]: ...
@overload  # complex fallback
def gzscore(
    a: onp.ToJustComplexND, *, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.complex128 | Any]: ...

# keep roughly in sync with `zscore` and `gzscore`
@overload  # array API
def zmap[ArrayT: XPArray](
    scores: _XPOrFloat, compare: ArrayT, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> ArrayT: ...
@overload  # +integer, known shape
def zmap[ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap]
    scores: nptc.CanArray[ShapeT, np.dtype[npc.floating64 | npc.integer | np.bool]],
    compare: nptc.CanArray[ShapeT, np.dtype[npc.floating64 | npc.integer | np.bool]],
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # known inexact dtype, known shape
def zmap[ShapeT: tuple[int, ...], InexactT: npc.inexact](
    scores: onp.ArrayND[InexactT, ShapeT],
    compare: op.Just[onp.ArrayND[InexactT, ShapeT]] | op.Just[onp.Array1D[InexactT]],
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # ?d, nd  (workaround)
def zmap(
    scores: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    compare: onp.ArrayND[npc.number | np.bool],
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[Any]: ...
@overload  # float 1d
def zmap(
    scores: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    compare: onp.ToFloat64Strict1D,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload  # float 1d
def zmap(
    scores: onp.ToFloat64Strict1D,
    compare: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload  # float 2d
def zmap(
    scores: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    compare: onp.ToFloat64Strict2D | onp.ToFloat64Strict1D,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float64]: ...
@overload  # float 2d
def zmap(
    scores: onp.ToFloat64Strict2D | onp.ToFloat64Strict1D,
    compare: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float64]: ...
@overload  # complex 1d
def zmap(
    scores: onp.ToJustComplex128Strict1D,
    compare: onp.ToComplex128Strict1D,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.complex128]: ...
@overload  # complex 1d
def zmap(
    scores: onp.ToComplex128Strict1D,
    compare: onp.ToJustComplex128Strict1D,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.complex128]: ...
@overload  # complex 2d
def zmap(
    scores: onp.ToJustComplex128Strict2D,
    compare: onp.ToComplex128Strict2D | onp.ToComplex128Strict1D,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.complex128]: ...
@overload  # complex 2d
def zmap(
    scores: onp.ToComplex128Strict2D | onp.ToComplex128Strict1D,
    compare: onp.ToJustComplex128Strict2D,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.complex128]: ...
@overload  # floating fallback
def zmap(  # the weird shape-type is a workaround for a bug in pyright's overlapping overload detection on numpy<2.1
    scores: onp.ToFloat | onp.ToFloatND,
    compare: onp.ToFloatND,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]]: ...
@overload  # complex fallback
def zmap(
    scores: onp.ToComplex | onp.ToComplexND,
    compare: onp.ToComplexND,
    axis: int | None = 0,
    ddof: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.complex128 | Any]: ...

# NOTE: we assume that explicitly passing `axis` implies that the input is >1d; for 1d input this returns a scalar
@overload  # array API
def iqr[ArrayT: XPArray](
    x: ArrayT,
    axis: int | Sequence[int] | None = None,
    rng: Sequence[float] = (25, 75),
    scale: L["normal"] | float | XPArray = 1.0,
    nan_policy: NanPolicy = "propagate",
    interpolation: _InterpolationMethod = "linear",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # T@floating, axis=None (default)
def iqr[FloatT: npc.floating](
    x: FloatT | onp.ToArrayND[FloatT, FloatT],
    axis: None = None,
    rng: Sequence[float] = (25, 75),
    scale: L["normal"] | onp.ToFloat | onp.ToFloatND = 1.0,
    nan_policy: NanPolicy = "propagate",
    interpolation: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # T@floating, keepdims=True
def iqr[FloatT: npc.floating](
    x: onp.ToArrayND[FloatT, FloatT],
    axis: int | Sequence[int] | None = None,
    rng: Sequence[float] = (25, 75),
    scale: L["normal"] | onp.ToFloat | onp.ToFloatND = 1.0,
    nan_policy: NanPolicy = "propagate",
    interpolation: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # T@floating, axis=<given>
def iqr[FloatT: npc.floating](
    x: onp.ToArrayND[FloatT, FloatT],
    axis: int | Sequence[int],
    rng: Sequence[float] = (25, 75),
    scale: L["normal"] | onp.ToFloat | onp.ToFloatND = 1.0,
    nan_policy: NanPolicy = "propagate",
    interpolation: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
) -> onp.ArrayND[FloatT]: ...
@overload  # +f64, axis=None (default)
def iqr(
    x: float | npc.integer | onp.ToArrayND[float, npc.integer],
    axis: None = None,
    rng: Sequence[float] = (25, 75),
    scale: L["normal"] | onp.ToFloat | onp.ToFloatND = 1.0,
    nan_policy: NanPolicy = "propagate",
    interpolation: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # +f64, keepdims=True
def iqr(
    x: onp.ToArrayND[float, npc.integer],
    axis: int | Sequence[int] | None = None,
    rng: Sequence[float] = (25, 75),
    scale: L["normal"] | onp.ToFloat | onp.ToFloatND = 1.0,
    nan_policy: NanPolicy = "propagate",
    interpolation: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # +f64, axis=<given>
def iqr(
    x: onp.ToArrayND[float, npc.integer],
    axis: int | Sequence[int],
    rng: Sequence[float] = (25, 75),
    scale: L["normal"] | onp.ToFloat | onp.ToFloatND = 1.0,
    nan_policy: NanPolicy = "propagate",
    interpolation: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64]: ...

#
@overload  # array API
def median_abs_deviation[ArrayT: XPArray](
    x: ArrayT,
    axis: int | tuple[int, ...] | None = 0,
    center: Callable[..., XPArray] | None = None,
    scale: L["normal"] | float | XPArray = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d T@floating  (workaround)
def median_abs_deviation[FloatT: npc.floating](
    x: onp.ArrayND[FloatT, _JustAnyShape],
    axis: int = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | _ToFloatOrND = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[FloatT] | Any: ...
@overload  # ?d +f64  (workaround)
def median_abs_deviation(
    x: onp.ArrayND[npc.integer | np.bool, _JustAnyShape],
    axis: int = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | _ToFloatOrND = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # +f64, 1d
def median_abs_deviation(
    x: onp.ToArrayStrict1D[float, npc.integer | np.bool],
    axis: int = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | onp.ToFloat = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # +f64, axis=None
def median_abs_deviation(
    x: onp.ToArrayND[float, npc.integer | np.bool],
    axis: None,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | onp.ToFloat = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # +f64, axis=<given>  (default)
def median_abs_deviation(
    x: onp.ToArrayND[float, npc.integer | np.bool],
    axis: int | tuple[int, ...] = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | _ToFloatOrND = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # +f64, keepdims=True
def median_abs_deviation(
    x: onp.ToArrayND[float, npc.integer | np.bool],
    axis: int | tuple[int, ...] | None = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | _ToFloatOrND = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # T@floating, 1d
def median_abs_deviation[FloatT: npc.floating](
    x: onp.ToArrayStrict1D[FloatT, FloatT],
    axis: int = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | onp.ToFloat = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # T@floating, axis=None
def median_abs_deviation[FloatT: npc.floating](
    x: onp.ToArrayND[FloatT, FloatT],
    axis: None,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | onp.ToFloat = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> FloatT: ...
@overload  # T@floating, axis=<given>  (default)
def median_abs_deviation[FloatT: npc.floating](
    x: onp.ToArrayND[FloatT, FloatT],
    axis: int | tuple[int, ...] = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | _ToFloatOrND = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[False] = False,
) -> onp.ArrayND[FloatT] | Any: ...
@overload  # T@floating, keepdims=True
def median_abs_deviation[FloatT: npc.floating](
    x: onp.ToArrayND[FloatT, FloatT],
    axis: int | tuple[int, ...] | None = 0,
    center: np.ufunc | _MADCenterFunc | None = None,
    scale: L["normal"] | _ToFloatOrND = 1.0,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: L[True],
) -> onp.ArrayND[FloatT]: ...

#
@overload
def sigmaclip[IntT: npc.integer](
    a: onp.ArrayND[IntT], low: onp.ToFloat64 = 4.0, high: onp.ToFloat64 = 4.0, *, nan_policy: NanPolicy = "propagate"
) -> SigmaclipResult[IntT, np.float64]: ...
@overload
def sigmaclip[FloatT: npc.floating](
    a: onp.ArrayND[FloatT],
    low: op.Just[float] | int = 4.0,
    high: op.Just[float] | int = 4.0,
    *,
    nan_policy: NanPolicy = "propagate",
) -> SigmaclipResult[FloatT, FloatT]: ...
@overload
def sigmaclip[RealT: npc.integer | npc.floating](
    a: onp.ArrayND[RealT], low: onp.ToFloat = 4.0, high: onp.ToFloat = 4.0, *, nan_policy: NanPolicy = "propagate"
) -> SigmaclipResult[RealT, np.float64 | Any]: ...
@overload
def sigmaclip(
    a: onp.SequenceND[int], low: onp.ToFloat64 = 4.0, high: onp.ToFloat64 = 4.0, *, nan_policy: NanPolicy = "propagate"
) -> SigmaclipResult[np.int_, np.float64]: ...
@overload
def sigmaclip(
    a: onp.SequenceND[list[float]] | list[float],
    low: onp.ToFloat64 = 4.0,
    high: onp.ToFloat64 = 4.0,
    *,
    nan_policy: NanPolicy = "propagate",
) -> SigmaclipResult[np.float64, np.float64]: ...
@overload
def sigmaclip(
    a: onp.ToFloatND, low: onp.ToFloat = 4.0, high: onp.ToFloat = 4.0, *, nan_policy: NanPolicy = "propagate"
) -> SigmaclipResult: ...

#
@overload  # T@+floating
def trimboth[ScalarT: npc.floating | npc.integer | np.bool](
    a: onp.ArrayND[ScalarT], proportiontocut: onp.ToFloat, axis: int | None = 0
) -> onp.ArrayND[ScalarT]: ...
@overload  # ~int
def trimboth(a: onp.SequenceND[int], proportiontocut: onp.ToFloat, axis: int | None = 0) -> onp.ArrayND[np.int_]: ...
@overload  # ~float
def trimboth(
    a: onp.SequenceND[list[float]] | list[float], proportiontocut: onp.ToFloat, axis: int | None = 0
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def trimboth(a: onp.ToFloatND, proportiontocut: onp.ToFloat, axis: int | None = 0) -> onp.ArrayND[Any]: ...

#
@overload  # T@+floating
def trim1[ScalarT: npc.floating | npc.integer | np.bool](
    a: onp.ArrayND[ScalarT], proportiontocut: onp.ToFloat, tail: _TrimTail = "right", axis: int | None = 0
) -> onp.ArrayND[ScalarT]: ...
@overload  # ~int
def trim1(
    a: onp.SequenceND[int], proportiontocut: onp.ToFloat, tail: _TrimTail = "right", axis: int | None = 0
) -> onp.ArrayND[np.int_]: ...
@overload  # ~float
def trim1(
    a: onp.SequenceND[list[float]] | list[float], proportiontocut: onp.ToFloat, tail: _TrimTail = "right", axis: int | None = 0
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def trim1(
    a: onp.ToFloatND, proportiontocut: onp.ToFloat, tail: _TrimTail = "right", axis: int | None = 0
) -> onp.ArrayND[Any]: ...

#
# NOTE: in practice, `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def trim_mean[ArrayT: XPArray](
    a: ArrayT,
    proportiontocut: onp.ToFloat,
    axis: int | tuple[int, ...] | None = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload
def trim_mean(
    a: _ToFloatStrictND,
    proportiontocut: onp.ToFloat,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64 | Any: ...
@overload
def trim_mean[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT],
    proportiontocut: onp.ToFloat,
    axis: None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload
def trim_mean[InexactT: npc.inexact](
    a: onp.ToArrayStrict1D[InexactT, InexactT],
    proportiontocut: onp.ToFloat,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> InexactT: ...
@overload
def trim_mean(
    a: onp.ToFloat64Strict1D,
    proportiontocut: onp.ToFloat,
    axis: int | None = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload
def trim_mean[InexactT: npc.inexact](
    a: onp.ToArrayStrict2D[InexactT, InexactT],
    proportiontocut: onp.ToFloat,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload
def trim_mean(
    a: onp.ToFloat64Strict2D,
    proportiontocut: onp.ToFloat,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload
def trim_mean(
    a: onp.ToFloatND, proportiontocut: onp.ToFloat, axis: None, *, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> np.float64: ...
@overload
def trim_mean(
    a: onp.ToFloatND,
    proportiontocut: onp.ToFloat,
    axis: int | tuple[int, ...] = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload
def trim_mean[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT],
    proportiontocut: onp.ToFloat,
    axis: int | tuple[int, ...] | None = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload
def trim_mean(
    a: onp.ToFloatND,
    proportiontocut: onp.ToFloat,
    axis: int | tuple[int, ...] | None = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...

#
@overload  # array API
def f_oneway[ArrayT: XPArray](
    sample1: ArrayT,
    sample2: XPArray,
    /,
    *samples: XPArray,
    axis: int | tuple[int, ...] | None = 0,
    equal_var: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> F_onewayResult[ArrayT]: ...
@overload  # ?d +f64, ?d|1d +f64
def f_oneway(
    sample1: _AsFloat64StrictND,
    sample2: _AsFloat64StrictND | _AsFloat64_1D,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[np.float64 | Any]: ...
@overload  # ?d|1d +f64, ?d +f64
def f_oneway(
    sample1: _AsFloat64StrictND | _AsFloat64_1D,
    sample2: _AsFloat64StrictND,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[np.float64 | Any]: ...
@overload  # ?d f32, ?d f32
def f_oneway(
    sample1: _AsFloat32StrictND,
    sample2: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    /,
    *samples: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[np.float32 | Any]: ...
@overload  # 1d +f64, 1d +f64
def f_oneway(
    sample1: _AsFloat64_1D,
    sample2: _AsFloat64_1D,
    /,
    *samples: _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[np.float64]: ...
@overload  # 1d ~f32, 1d ~f32
def f_oneway(
    sample1: onp.ToJustFloat32Strict1D,
    sample2: onp.ToJustFloat32Strict1D,
    /,
    *samples: onp.ToJustFloat32Strict1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[np.float32]: ...
@overload  # ?d +f64, 2d|3d +f64
def f_oneway(
    sample1: _AsFloat64StrictND,
    sample2: _AsFloat64_2D | _AsFloat64_3D,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.ArrayND[np.float64]]: ...
@overload  # 2d|3d +f64, ?d  +f64
def f_oneway(
    sample1: _AsFloat64_2D | _AsFloat64_3D,
    sample2: _AsFloat64StrictND,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, 2d|3d ~f32
def f_oneway(
    sample1: _AsFloat32StrictND,
    sample2: onp.ToJustFloat32Strict2D | onp.ToJustFloat32Strict3D,
    /,
    *samples: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.ArrayND[np.float32]]: ...
@overload  # 2d +f64, <=2d  +f64
def f_oneway(
    sample1: _AsFloat64_2D,
    sample2: _AsFloat64_2D | _AsFloat64_1D,
    /,
    *samples: _AsFloat64_2D | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.Array1D[np.float64]]: ...
@overload  # <=2d +f64, 2d +f64
def f_oneway(
    sample1: _AsFloat64_2D | _AsFloat64_1D,
    sample2: _AsFloat64_2D,
    /,
    *samples: _AsFloat64_2D | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.Array1D[np.float64]]: ...
@overload  # 2d ~f32, 2d ~f32
def f_oneway(
    sample1: onp.ToJustFloat32Strict2D,
    sample2: onp.ToJustFloat32Strict2D,
    /,
    *samples: onp.ToJustFloat32Strict2D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.Array1D[np.float32]]: ...
@overload  # 3d +f64, <=3d +f64
def f_oneway(
    sample1: _AsFloat64_3D,
    sample2: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    /,
    *samples: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.Array2D[np.float64]]: ...
@overload  # <=3d +f64, 3d +f64
def f_oneway(
    sample1: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    sample2: _AsFloat64_3D,
    /,
    *samples: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.Array2D[np.float64]]: ...
@overload  # 3d ~f32, 3d ~f32
def f_oneway(
    sample1: onp.ToJustFloat32Strict3D,
    sample2: onp.ToJustFloat32Strict3D,
    /,
    *samples: onp.ToJustFloat32Strict3D,
    equal_var: bool = True,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.Array2D[np.float32]]: ...
@overload  # Nd +f64, Nd +f64
def f_oneway(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    equal_var: bool = True,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~f32, Nd ~f32
def f_oneway(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    equal_var: bool = True,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[onp.ArrayND[np.float32] | Any]: ...
@overload  # ?d +f64, ?d +f64, axis=None
def f_oneway(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    equal_var: bool = True,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[np.float64]: ...
@overload  # ?d ~f32, ?d ~f32, axis=None
def f_oneway(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    equal_var: bool = True,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> F_onewayResult[np.float32]: ...
@overload  # ?d +f64, ?d +f64, keepdims=True
def f_oneway(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    equal_var: bool = True,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> F_onewayResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, ?d ~f32, keepdims=True
def f_oneway(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    equal_var: bool = True,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> F_onewayResult[onp.ArrayND[np.float32]]: ...
@overload  # fallback
def f_oneway(
    sample1: onp.ToFloatND,
    sample2: onp.ToFloatND,
    /,
    *samples: onp.ToFloatND,
    equal_var: bool = True,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> F_onewayResult[np.float64 | Any]: ...

#
@overload  # array API
def alexandergovern[ArrayT: XPArray](
    sample1: ArrayT,
    sample2: XPArray,
    /,
    *samples: XPArray,
    nan_policy: NanPolicy = "propagate",
    axis: int | tuple[int, ...] | None = 0,
    keepdims: bool = False,
) -> AlexanderGovernResult[ArrayT]: ...
@overload  # ?d ~f64 | +integer, axis=None
def alexandergovern(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[np.float64]: ...
@overload  # ?d ~f64 | +integer
def alexandergovern(
    sample1: _AsFloat64StrictND,
    sample2: _AsFloat64StrictND,
    /,
    *samples: _AsFloat64_ND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[np.float64 | Any]: ...
@overload  # 1d ~f64 | +integer
def alexandergovern(
    sample1: _AsFloat64_1D,
    sample2: _AsFloat64_1D,
    /,
    *samples: _AsFloat64_1D,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[np.float64]: ...
@overload  # 2d ~f64 | +integer
def alexandergovern(
    sample1: _AsFloat64_2D,
    sample2: _AsFloat64_2D,
    /,
    *samples: _AsFloat64_2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[onp.Array1D[np.float64]]: ...
@overload  # ?d ~f64 | +integer, keepdims=True
def alexandergovern(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> AlexanderGovernResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def alexandergovern(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[np.float32]: ...
@overload  # ?d ~f32
def alexandergovern(
    sample1: _AsFloat32StrictND,
    sample2: _AsFloat32StrictND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[np.float32 | Any]: ...
@overload  # 1d ~f32
def alexandergovern(
    sample1: onp.ToJustFloat32Strict1D,
    sample2: onp.ToJustFloat32Strict1D,
    /,
    *samples: onp.ToJustFloat32Strict1D,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[np.float32]: ...
@overload  # 2d ~f32
def alexandergovern(
    sample1: onp.ToJustFloat32Strict2D,
    sample2: onp.ToJustFloat32Strict2D,
    /,
    *samples: onp.ToJustFloat32Strict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[onp.Array1D[np.float32]]: ...
@overload  # ?d ~f32, keepdims=True
def alexandergovern(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> AlexanderGovernResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d ~f32, fallback
def alexandergovern(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> AlexanderGovernResult[np.float32 | Any]: ...
@overload  # ?d +floating
def alexandergovern(
    sample1: _ToFloatStrictND,
    sample2: _ToFloatStrictND,
    /,
    *samples: onp.ToFloatND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[np.float64 | Any]: ...
@overload  # 2d +floating
def alexandergovern(
    sample1: onp.ToFloatStrict2D,
    sample2: onp.ToFloatStrict2D,
    /,
    *samples: onp.ToFloatStrict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> AlexanderGovernResult[onp.Array1D[np.float64 | Any]]: ...
@overload  # ?d +floating, keepdims=True
def alexandergovern(
    sample1: onp.ToFloatND,
    sample2: onp.ToFloatND,
    /,
    *samples: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> AlexanderGovernResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # fallback
def alexandergovern(
    sample1: onp.ToFloatND,
    sample2: onp.ToFloatND,
    /,
    *samples: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> AlexanderGovernResult[np.float64 | Any]: ...

#
@overload  # array API
def pearsonr[ArrayT: XPArray](
    x: ArrayT, y: XPArray, *, alternative: Alternative = "two-sided", method: None = None, axis: int | None = 0
) -> PearsonRResult[ArrayT, ArrayT]: ...
@overload  # ?d +float, ?d|1d +float  (workaround)
def pearsonr(
    x: _ToFloatStrictND,
    y: _ToFloatStrictND | onp.ToFloatStrict1D,
    *,
    axis: int = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64 | Any, np.float64 | Any]: ...
@overload  # ?d|1d +float, ?d +float  (workaround)
def pearsonr(
    x: _ToFloatStrictND | onp.ToFloatStrict1D,
    y: _ToFloatStrictND,
    *,
    axis: int = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64 | Any, np.float64 | Any]: ...
@overload  # 1d ~float64, +floating
def pearsonr(
    x: _F64I32I64_1D,
    y: onp.ToFloatStrict1D,
    *,
    axis: L[0, -1] | None = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64, np.float64]: ...
@overload  # 1d +floating, ~float64
def pearsonr(
    x: onp.ToFloatStrict1D,
    y: _F64I32I64_1D,
    *,
    axis: L[0, -1] | None = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64, np.float64]: ...
@overload  # 1d +floating, +floating
def pearsonr(
    x: onp.ToFloatStrict1D,
    y: onp.ToFloatStrict1D,
    *,
    axis: L[0, -1] | None = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64 | Any, np.float64 | Any]: ...
@overload  # ?d ~float64, +floating, axis=None
def pearsonr(
    x: _F64I32I64_ND,
    y: onp.ToFloatND,
    *,
    axis: None,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64, np.float64]: ...
@overload  # ?d +floating, ~float64, axis=None
def pearsonr(
    x: onp.ToFloatND,
    y: _F64I32I64_ND,
    *,
    axis: None,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64, np.float64]: ...
@overload  # ?d +floating, +floating, axis=None
def pearsonr(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    *,
    axis: None,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64 | Any, np.float64 | Any]: ...
@overload  # >=2d ~float64, +floating
def pearsonr(
    x: onp.CanArray[onp.AtLeast2D, np.dtype[npc.integer | npc.floating]] | Sequence[onp.SequenceND[float]],
    y: onp.CanArray[onp.AtLeast2D, np.dtype[_F64I32I64]] | Sequence[onp.SequenceND[float]],
    *,
    axis: int = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload  # >=2d +floating, ~float64
def pearsonr(
    x: onp.CanArray[onp.AtLeast2D, np.dtype[_F64I32I64]] | Sequence[onp.SequenceND[float]],
    y: onp.CanArray[onp.AtLeast2D, np.dtype[npc.integer | npc.floating]] | Sequence[onp.SequenceND[float]],
    *,
    axis: int = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload  # >=2d +floating, +floating
def pearsonr(
    x: onp.CanArray[onp.AtLeast2D, np.dtype[npc.integer | npc.floating]] | Sequence[onp.SequenceND[float]],
    y: onp.CanArray[onp.AtLeast2D, np.dtype[npc.integer | npc.floating]] | Sequence[onp.SequenceND[float]],
    *,
    axis: int = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any]]: ...
@overload  # fallback
def pearsonr(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    *,
    axis: int | None = 0,
    alternative: Alternative = "two-sided",
    method: _MonteCarloOrPermutation | None = None,
) -> PearsonRResult[np.float64 | Any, np.float64 | Any]: ...

# NOTE: in practice, `spearmanr(a, b)` is mostly used with 1d input (0d result), and `spearmanr(a)` with >2 variables (2d result)
@overload  # ?d, ?d|1d  (workaround)
def spearmanr(
    a: _ToFloatStrictND,
    b: _ToFloatStrictND | onp.ToFloatStrict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
) -> _CorrelationResult[np.float64 | Any]: ...
@overload  # ?d|1d, ?d  (workaround)
def spearmanr(
    a: _ToFloatStrictND | onp.ToFloatStrict1D,
    b: _ToFloatStrictND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
) -> _CorrelationResult[np.float64 | Any]: ...
@overload  # 1d, 1d
def spearmanr(
    a: onp.ToFloatStrict1D,
    b: onp.ToFloatStrict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
) -> _CorrelationResult[np.float64]: ...
@overload  # 2d, 2d
def spearmanr(
    a: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
) -> _CorrelationResult[onp.Array2D[np.float64]]: ...
@overload  # axis=None
def spearmanr(
    a: onp.ToFloatND, b: onp.ToFloatND, axis: None, nan_policy: NanPolicy = "propagate", alternative: Alternative = "two-sided"
) -> _CorrelationResult[np.float64]: ...
@overload  # 2d, None
def spearmanr(
    a: onp.ToFloat2D, b: None = None, axis: int = 0, nan_policy: NanPolicy = "propagate", alternative: Alternative = "two-sided"
) -> _CorrelationResult[onp.Array2D[np.float64] | Any]: ...
@overload  # fallback
def spearmanr(
    a: onp.ToFloatND, b: onp.ToFloatND, axis: int = 0, nan_policy: NanPolicy = "propagate", alternative: Alternative = "two-sided"
) -> _CorrelationResult[onp.Array2D[np.float64] | Any]: ...

#
@overload  # array API
def pointbiserialr[ArrayT: XPArray](
    x: ArrayT, y: XPArray, *, axis: int | tuple[int, ...] | None = 0, nan_policy: NanPolicy = "propagate", keepdims: bool = False
) -> _CorrelationResult[ArrayT]: ...
@overload  # ?d +floating, ?d | 1d +floating  (workaround)
def pointbiserialr(
    x: _ToFloatStrictND,
    y: _ToFloatStrictND | onp.ToFloatStrict1D,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[np.float64 | Any]: ...
@overload  # 1d +floating, ?d +floating  (workaround)
def pointbiserialr(
    x: onp.ToFloatStrict1D, y: _ToFloatStrictND, *, axis: int = 0, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> _CorrelationResult[np.float64 | Any]: ...
@overload  # ?d +integer, +integer | ~f64, axis=None
def pointbiserialr(
    x: onp.ToIntND,
    y: onp.ToIntND | onp.ToJustFloat64_ND,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[np.float64]: ...
@overload  # 1d +integer, +integer | ~f64
def pointbiserialr(
    x: onp.ToIntStrict1D,
    y: onp.ToIntStrict1D | onp.ToJustFloat64Strict1D,
    *,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[np.float64]: ...
@overload  # 2d +integer, +integer | ~f64
def pointbiserialr(
    x: onp.ToIntStrict2D,
    y: onp.ToIntStrict2D | onp.ToJustFloat64Strict2D,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[onp.Array1D[np.float64]]: ...
@overload  # 3d +integer, +integer | ~f64
def pointbiserialr(
    x: onp.ToIntStrict3D,
    y: onp.ToIntStrict3D | onp.ToJustFloat64Strict3D,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[onp.Array2D[np.float64]]: ...
@overload  # ?d +integer, +integer | ~f64, keepdims=True
def pointbiserialr(
    x: onp.ToIntND,
    y: onp.ToIntND | onp.ToJustFloat64_ND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> _CorrelationResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d +bool, ~f32, axis=None
def pointbiserialr(
    x: onp.ToBoolND, y: onp.ToJustFloat32_ND, *, axis: None, nan_policy: NanPolicy = "propagate", keepdims: L[False] = False
) -> _CorrelationResult[np.float32]: ...
@overload  # 1d +bool, ~f32
def pointbiserialr(
    x: onp.ToBoolStrict1D,
    y: onp.ToJustFloat32Strict1D,
    *,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[np.float32]: ...
@overload  # 2d +bool, ~f32
def pointbiserialr(
    x: onp.ToBoolStrict2D,
    y: onp.ToJustFloat32Strict2D,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[onp.Array1D[np.float32]]: ...
@overload  # 3d +bool, ~f32
def pointbiserialr(
    x: onp.ToBoolStrict3D,
    y: onp.ToJustFloat32Strict3D,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[onp.Array2D[np.float32]]: ...
@overload  # ?d +bool, ~f32, keepdims=True
def pointbiserialr(
    x: onp.ToBoolND,
    y: onp.ToJustFloat32_ND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> _CorrelationResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d +bool, ~f32, fallback
def pointbiserialr(
    x: onp.ToBoolND,
    y: onp.ToJustFloat32_ND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> _CorrelationResult[np.float32 | Any]: ...
@overload  # 2d +floating, +floating
def pointbiserialr(
    x: onp.ToFloatStrict2D,
    y: onp.ToFloatStrict2D,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[onp.Array1D[np.float64 | Any]]: ...
@overload  # 3d +floating, +floating
def pointbiserialr(
    x: onp.ToFloatStrict3D,
    y: onp.ToFloatStrict3D,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _CorrelationResult[onp.Array2D[np.float64 | Any]]: ...
@overload  # ?d +floating, +floating, keepdims=True
def pointbiserialr(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> _CorrelationResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # fallback
def pointbiserialr(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> _CorrelationResult[np.float64 | Any]: ...

#
@overload  # array API
def kendalltau[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    *,
    nan_policy: NanPolicy = "propagate",
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> _CorrelationResult[ArrayT]: ...
@overload  # nd ~f64, nd +f64, axis=None  (default)
def kendalltau(
    x: _F64I32I64_ND,
    y: onp.ToFloat64_ND,
    *,
    axis: None = None,
    keepdims: L[False] = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[np.float64]: ...
@overload  # nd +f64, nd ~f64, axis=None  (default)
def kendalltau(
    x: onp.ToFloat64_ND,
    y: _F64I32I64_ND,
    *,
    axis: None = None,
    keepdims: L[False] = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[np.float64]: ...
@overload  # nd, nd, axis=None  (default)
def kendalltau(
    x: onp.ToComplexND,
    y: onp.ToComplexND,
    *,
    axis: None = None,
    keepdims: L[False] = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[np.float64 | Any]: ...
@overload  # ?d, axis: int
def kendalltau(
    x: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    y: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    *,
    axis: int,
    keepdims: L[False] = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.ArrayND[np.float64 | Any] | Any]: ...
@overload  # 1d, axis: int
def kendalltau(
    x: onp.ToComplexStrict1D,
    y: onp.ToComplexStrict1D,
    *,
    axis: int,
    keepdims: L[False] = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[np.float64 | Any]: ...
@overload  # 2d, axis: int
def kendalltau(
    x: onp.ToComplexStrict2D,
    y: onp.ToComplexStrict2D,
    *,
    axis: int,
    keepdims: L[False] = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.Array1D[np.float64 | Any]]: ...
@overload  # 3d, axis: int
def kendalltau(
    x: onp.ToComplexStrict3D,
    y: onp.ToComplexStrict3D,
    *,
    axis: int,
    keepdims: L[False] = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.Array2D[np.float64 | Any]]: ...
@overload  # ?d, keepdims=True
def kendalltau(
    x: onp.ToComplexND,
    y: onp.ToComplexND,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: L[True],
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # nd, axis: int
def kendalltau(
    x: onp.ToComplexND,
    y: onp.ToComplexND,
    *,
    axis: int | tuple[int, ...],
    keepdims: bool = False,
    method: _KendallTauMethod = "auto",
    variant: _KendallTauVariant = "b",
    alternative: Alternative = "two-sided",
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.ArrayND[np.float64 | Any] | Any]: ...

#
@overload
def weightedtau(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    rank: onp.ToInt | onp.ToFloatND | None = True,
    weigher: _Weigher | None = None,
    additive: bool = True,
    *,
    axis: None = None,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[np.float64]: ...
@overload  # ?d, ?d  (workaround)
def weightedtau(
    x: _ToFloatStrictND,
    y: _ToFloatStrictND,
    rank: onp.ToInt | onp.ToFloatND | None = True,
    weigher: _Weigher | None = None,
    additive: bool = True,
    *,
    axis: int,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[np.float64 | Any]: ...
@overload
def weightedtau(
    x: onp.ToFloatStrict2D,
    y: onp.ToFloatStrict2D,
    rank: onp.ToInt | onp.ToFloatND | None = True,
    weigher: _Weigher | None = None,
    additive: bool = True,
    *,
    axis: int,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.Array1D[np.float64]]: ...
@overload
def weightedtau(
    x: onp.ToFloatStrict3D,
    y: onp.ToFloatStrict3D,
    rank: onp.ToInt | onp.ToFloatND | None = True,
    weigher: _Weigher | None = None,
    additive: bool = True,
    *,
    axis: int,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.Array2D[np.float64]]: ...
@overload
def weightedtau(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    rank: onp.ToInt | onp.ToFloatND | None = True,
    weigher: _Weigher | None = None,
    additive: bool = True,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[onp.ArrayND[np.float64]]: ...
@overload
def weightedtau(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    rank: onp.ToInt | onp.ToFloatND | None = True,
    weigher: _Weigher | None = None,
    additive: bool = True,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> _CorrelationResult[np.float64 | Any]: ...

#
def pack_TtestResult[FloatOrArrayT: _ScalarOrND[npc.floating]](
    statistic: FloatOrArrayT,
    pvalue: FloatOrArrayT,
    df: FloatOrArrayT,
    alternative: Alternative,
    standard_error: FloatOrArrayT,
    estimate: FloatOrArrayT,
) -> TtestResult[FloatOrArrayT]: ...  # undocumented

#
def unpack_TtestResult[FloatOrArrayT: _ScalarOrND[npc.floating]](
    res: TtestResult[FloatOrArrayT], _: int
) -> tuple[
    FloatOrArrayT,  # statistic
    FloatOrArrayT,  # pvalue
    FloatOrArrayT,  # df
    Alternative,  # _alternative
    FloatOrArrayT,  # _standard_error
    FloatOrArrayT,  # _estimate
]: ...  # undocumented

# keep in sync with `ttest_rel`
@overload  # array API
def ttest_1samp[ArrayT: XPArray](
    a: ArrayT,
    popmean: _XPOrFloat,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: bool = False,
) -> TtestResult[ArrayT, ArrayT]: ...
@overload  # ?d ~f64
def ttest_1samp(
    a: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    popmean: _ToFloatOrND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any, np.int_ | Any]: ...
@overload  # ?d ~f32
def ttest_1samp[FloatT: np.float32](
    a: onp.ArrayND[FloatT, _JustAnyShape],
    popmean: _JustMaxND[FloatT],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[FloatT | Any, np.int_ | Any]: ...
@overload  # 1d ~f32
def ttest_1samp[FloatT: np.float32](
    a: onp.Array1D[FloatT],
    popmean: _JustMaxND[FloatT],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[FloatT, np.int_]: ...
@overload  # 1d ~f64
def ttest_1samp(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    popmean: _AsFloat64OrND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64, np.int_]: ...
@overload  # 1d | ?d +floating
def ttest_1samp(
    a: onp.ToFloatStrict1D,
    popmean: _ToFloatOrND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any, np.int_ | Any]: ...
@overload  # 2d ~f32
def ttest_1samp[FloatT: np.float32](
    a: onp.Array2D[FloatT],
    popmean: _JustMaxND[FloatT],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[FloatT], onp.Array1D[np.int_]]: ...
@overload  # 2d ~f64
def ttest_1samp(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    popmean: _AsFloat64OrND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[np.float64], onp.Array1D[np.int_]]: ...
@overload  # 2d +floating
def ttest_1samp(
    a: onp.ToFloatStrict2D,
    popmean: _ToFloatOrND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int_]]: ...
@overload  # 3d ~f32
def ttest_1samp[FloatT: np.float32](
    a: onp.Array3D[FloatT],
    popmean: _JustMaxND[FloatT],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[FloatT], onp.Array2D[np.int_]]: ...
@overload  # 3d ~f64
def ttest_1samp(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    popmean: _AsFloat64OrND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[np.float64], onp.Array2D[np.int_]]: ...
@overload  # 3d +floating
def ttest_1samp(
    a: onp.ToFloatStrict3D,
    popmean: _ToFloatOrND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int_]]: ...
@overload  # nd ~f64, axis=None
def ttest_1samp(  # type: ignore[overload-overlap]
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    popmean: _AsFloat64OrND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64, np.int_]: ...
@overload  # nd ~f64, keepdims=True
def ttest_1samp(  # type: ignore[overload-overlap]
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    popmean: _AsFloat64OrND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int_]]: ...
@overload  # nd ~f32, axis=None
def ttest_1samp[FloatT: np.float32](
    a: onp.ToArrayND[FloatT, FloatT],
    popmean: _JustMaxND[FloatT],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[FloatT, np.int_]: ...
@overload  # nd ~f32, keepdims=True
def ttest_1samp[FloatT: np.float32](
    a: onp.ToArrayND[FloatT, FloatT],
    popmean: _JustMaxND[FloatT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[FloatT], onp.ArrayND[np.int_]]: ...
@overload  # nd +floating, axis=None
def ttest_1samp(
    a: onp.ToFloatND,
    popmean: _ToFloatOrND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any, np.int_]: ...
@overload  # nd +floating, keepdims=True
def ttest_1samp(
    a: onp.ToFloatND,
    popmean: _ToFloatOrND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int_]]: ...
@overload  # nd +floating
def ttest_1samp(
    a: onp.ToFloatND,
    popmean: _ToFloatOrND,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int_]] | TtestResult[np.float64 | Any, np.int_]: ...

#
@overload  # array API
def ttest_ind_from_stats[ArrayT: XPArray](
    mean1: ArrayT,
    std1: _XPOrFloat,
    nobs1: _XPOrFloat,
    mean2: _XPOrFloat,
    std2: _XPOrFloat,
    nobs2: _XPOrFloat,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[ArrayT]: ...
@overload  # 0d, ~f64
def ttest_ind_from_stats(
    mean1: float | npc.floating64 | onp.ToInt,
    std1: float | npc.floating64 | onp.ToInt,
    nobs1: float | npc.floating64 | onp.ToInt,
    mean2: float | npc.floating64 | onp.ToInt,
    std2: float | npc.floating64 | onp.ToInt,
    nobs2: float | npc.floating64 | onp.ToInt,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[np.float64]: ...
@overload  # Nd mean1, ~f64
def ttest_ind_from_stats(
    mean1: onp.ToArrayND[float, npc.integer | np.bool],
    std1: _AsFloat64OrND,
    nobs1: _AsFloat64OrND,
    mean2: _AsFloat64OrND,
    std2: _AsFloat64OrND,
    nobs2: _AsFloat64OrND,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[onp.ArrayND[np.float64]]: ...
@overload  # Nd std1, ~f64
def ttest_ind_from_stats(
    mean1: _AsFloat64OrND,
    std1: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    nobs1: _AsFloat64OrND,
    mean2: _AsFloat64OrND,
    std2: _AsFloat64OrND,
    nobs2: _AsFloat64OrND,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[onp.ArrayND[np.float64]]: ...
@overload  # 0d, T:f32|f64 mean1
def ttest_ind_from_stats[FloatT: npc.floating64 | np.float32](
    mean1: FloatT,
    std1: _JustScalar[FloatT],
    nobs1: int,
    mean2: _JustScalar[FloatT],
    std2: _JustScalar[FloatT],
    nobs2: int,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[FloatT]: ...
@overload  # 0d, T:f32|f64 std1
def ttest_ind_from_stats[FloatT: npc.floating64 | np.float32](
    mean1: _JustScalar[FloatT],
    std1: FloatT,
    nobs1: int,
    mean2: _JustScalar[FloatT],
    std2: _JustScalar[FloatT],
    nobs2: int,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[FloatT]: ...
@overload  # Nd mean1, T:f32|f64
def ttest_ind_from_stats[FloatT: npc.floating64 | np.float32](
    mean1: onp.ArrayND[FloatT],
    std1: _JustOrND[FloatT],
    nobs1: int,
    mean2: _JustOrND[FloatT],
    std2: _JustOrND[FloatT],
    nobs2: int,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[onp.ArrayND[FloatT]]: ...
@overload  # Nd std1, T:f32|f64
def ttest_ind_from_stats[FloatT: npc.floating64 | np.float32](
    mean1: _JustOrND[FloatT],
    std1: onp.ArrayND[FloatT],
    nobs1: int,
    mean2: _JustOrND[FloatT],
    std2: _JustOrND[FloatT],
    nobs2: int,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[onp.ArrayND[FloatT]]: ...
@overload  # 0d  (fallback)
def ttest_ind_from_stats(
    mean1: onp.ToFloat,
    std1: onp.ToFloat,
    nobs1: onp.ToFloat,
    mean2: onp.ToFloat,
    std2: onp.ToFloat,
    nobs2: onp.ToFloat,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[np.float64 | Any]: ...
@overload  # Nd mean1  (fallback)
def ttest_ind_from_stats(
    mean1: onp.ToFloatND,
    std1: _ToFloatOrND,
    nobs1: _ToFloatOrND,
    mean2: _ToFloatOrND,
    std2: _ToFloatOrND,
    nobs2: _ToFloatOrND,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # Nd std1  (fallback)
def ttest_ind_from_stats(
    mean1: _ToFloatOrND,
    std1: onp.ToFloatND,
    nobs1: _ToFloatOrND,
    mean2: _ToFloatOrND,
    std2: _ToFloatOrND,
    nobs2: _ToFloatOrND,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # ?d  (fallback)
def ttest_ind_from_stats(
    mean1: _ToFloatOrND,
    std1: _ToFloatOrND,
    nobs1: _ToFloatOrND,
    mean2: _ToFloatOrND,
    std2: _ToFloatOrND,
    nobs2: _ToFloatOrND,
    equal_var: onp.ToBool = True,
    alternative: Alternative = "two-sided",
) -> Ttest_indResult[onp.ArrayND[np.float64 | Any] | Any]: ...

# keep in sync with `ttest_rel`
@overload  # array API
def ttest_ind[ArrayT: XPArray](
    a: ArrayT,
    b: XPArray,
    *,
    axis: int | tuple[int, ...] | None = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: bool = False,
) -> TtestResult[ArrayT, ArrayT]: ...
@overload  # ?d ~f16 | ~f64
def ttest_ind(
    a: onp.ArrayND[npc.floating64 | npc.floating16 | npc.integer | np.bool, _JustAnyShape],
    b: onp.ArrayND[npc.floating64 | npc.floating16 | npc.integer | np.bool, _JustAnyShape],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any]: ...
@overload  # ?d ~f32
def ttest_ind[FloatT: np.float32](
    a: onp.ArrayND[FloatT, _JustAnyShape],
    b: onp.ArrayND[FloatT, _JustAnyShape],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[FloatT | Any]: ...
@overload  # 1d ~f64
def ttest_ind(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[np.float64]: ...
@overload  # 1d ~f32
def ttest_ind[FloatT: np.float32](
    a: onp.ToArrayStrict1D[FloatT, FloatT],
    b: onp.ToArrayStrict1D[FloatT, FloatT],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[FloatT]: ...
@overload  # 1d +floating, 0d | 1d +floating
def ttest_ind(
    a: onp.ToFloatStrict1D,
    b: onp.ToFloat | onp.ToFloatStrict1D,
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any]: ...
@overload  # 2d ~f64
def ttest_ind(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[np.float64]]: ...
@overload  # 2d ~f32
def ttest_ind[FloatT: np.float32](
    a: onp.ToArrayStrict2D[FloatT, FloatT],
    b: onp.ToArrayStrict2D[FloatT, FloatT],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[FloatT]]: ...
@overload  # 2d +floating
def ttest_ind(
    a: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict2D,
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[np.float64 | Any]]: ...
@overload  # 3d ~f64
def ttest_ind(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[np.float64]]: ...
@overload  # 3d ~f32
def ttest_ind[FloatT: np.float32](
    a: onp.ToArrayStrict3D[FloatT, FloatT],
    b: onp.ToArrayStrict3D[FloatT, FloatT],
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[FloatT]]: ...
@overload  # 3d +floating
def ttest_ind(
    a: onp.ToFloatStrict3D,
    b: onp.ToFloatStrict3D,
    *,
    axis: int = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[np.float64 | Any]]: ...
@overload  # nd ~f64, axis=None
def ttest_ind(  # type: ignore[overload-overlap]
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    *,
    axis: None,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[np.float64]: ...
@overload  # nd ~f64, keepdims=True
def ttest_ind(  # type: ignore[overload-overlap]
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    *,
    axis: int | tuple[int, ...] | None = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[np.float64]]: ...
@overload  # nd ~f32, axis=None
def ttest_ind[FloatT: np.float32](
    a: onp.ToArrayND[FloatT, FloatT],
    b: onp.ToArrayND[FloatT, FloatT],
    *,
    axis: None,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[FloatT]: ...
@overload  # nd ~f32, keepdims=True
def ttest_ind[FloatT: np.float32](
    a: onp.ToArrayND[FloatT, FloatT],
    b: onp.ToArrayND[FloatT, FloatT],
    *,
    axis: int | tuple[int, ...] | None = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[FloatT]]: ...
@overload  # nd +floating, axis=None
def ttest_ind(
    a: onp.ToFloatND,
    b: onp.ToFloatND,
    *,
    axis: None,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any]: ...
@overload  # nd +floating, keepdims=True
def ttest_ind(
    a: onp.ToFloatND,
    b: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # nd +floating
def ttest_ind(
    a: onp.ToFloatND,
    b: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] = 0,
    equal_var: onp.ToBool = True,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    trim: onp.ToFloat = 0,
    method: _MonteCarloOrPermutation | None = None,
    keepdims: L[False] = False,
) -> TtestResult[onp.ArrayND[np.float64 | Any] | np.float64 | Any]: ...

# keep in sync with `ttest_ind`
@overload  # array API
def ttest_rel[ArrayT: XPArray](
    a: ArrayT,
    b: XPArray,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: bool = False,
) -> TtestResult[ArrayT, ArrayT]: ...
@overload  # ?d ~f16 | ~f64
def ttest_rel(
    a: onp.ArrayND[npc.floating64 | npc.floating16 | npc.integer | np.bool, _JustAnyShape],
    b: onp.ArrayND[npc.floating64 | npc.floating16 | npc.integer | np.bool, _JustAnyShape],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any, np.int_ | Any]: ...
@overload  # ?d ~f32
def ttest_rel[FloatT: np.float32](
    a: onp.ArrayND[FloatT, _JustAnyShape],
    b: onp.ArrayND[FloatT, _JustAnyShape],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[FloatT | Any, np.int_ | Any]: ...
@overload  # 1d ~f64
def ttest_rel(
    a: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64, np.int_]: ...
@overload  # 1d ~f32
def ttest_rel[FloatT: np.float32](
    a: onp.ToArrayStrict1D[FloatT, FloatT],
    b: onp.ToArrayStrict1D[FloatT, FloatT],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[FloatT, np.int_]: ...
@overload  # 1d +floating
def ttest_rel(
    a: onp.ToFloatStrict1D,
    b: onp.ToFloatStrict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any, np.int_]: ...
@overload  # 2d ~f64
def ttest_rel(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[np.float64], onp.Array1D[np.int_]]: ...
@overload  # 2d ~f32
def ttest_rel[FloatT: np.float32](
    a: onp.ToArrayStrict2D[FloatT, FloatT],
    b: onp.ToArrayStrict2D[FloatT, FloatT],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[FloatT], onp.Array1D[np.int_]]: ...
@overload  # 2d +floating
def ttest_rel(
    a: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int_]]: ...
@overload  # 3d ~f64
def ttest_rel(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[np.float64], onp.Array2D[np.int_]]: ...
@overload  # 3d ~f32
def ttest_rel[FloatT: np.float32](
    a: onp.ToArrayStrict3D[FloatT, FloatT],
    b: onp.ToArrayStrict3D[FloatT, FloatT],
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[FloatT], onp.Array2D[np.int_]]: ...
@overload  # 3d +floating
def ttest_rel(
    a: onp.ToFloatStrict3D,
    b: onp.ToFloatStrict3D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int_]]: ...
@overload  # nd ~f64, axis=None
def ttest_rel(  # type: ignore[overload-overlap]
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64, np.int_]: ...
@overload  # nd ~f64, keepdims=True
def ttest_rel(  # type: ignore[overload-overlap]
    a: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    b: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int_]]: ...
@overload  # nd ~f32, axis=None
def ttest_rel[FloatT: np.float32](
    a: onp.ToArrayND[FloatT, FloatT],
    b: onp.ToArrayND[FloatT, FloatT],
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[FloatT, np.int_]: ...
@overload  # nd ~f32, keepdims=True
def ttest_rel[FloatT: np.float32](
    a: onp.ToArrayND[FloatT, FloatT],
    b: onp.ToArrayND[FloatT, FloatT],
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[FloatT], onp.ArrayND[np.int_]]: ...
@overload  # nd +floating, axis=None
def ttest_rel(
    a: onp.ToFloatND,
    b: onp.ToFloatND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[np.float64 | Any, np.int_]: ...
@overload  # nd +floating, keepdims=True
def ttest_rel(
    a: onp.ToFloatND,
    b: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[True],
) -> TtestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int_]]: ...
@overload  # nd +floating
def ttest_rel(
    a: onp.ToFloatND,
    b: onp.ToFloatND,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    alternative: Alternative = "two-sided",
    *,
    keepdims: L[False] = False,
) -> TtestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int_]] | TtestResult[np.float64 | Any, np.int_]: ...

#
@overload  # array API
def power_divergence[ArrayT: XPArray](
    f_obs: ArrayT,
    f_exp: _XPOrFloat | None = None,
    ddof: onp.ToInt = 0,
    axis: int | tuple[int, ...] | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> Power_divergenceResult[ArrayT]: ...
@overload  # ?d +f64  (workaround)
def power_divergence(
    f_obs: _AsFloat64StrictND,
    f_exp: float | _AsFloat64_ND | None = None,
    ddof: onp.ToInt = 0,
    axis: int = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64 | Any]: ...
@overload  # ?d ~f32  (workaround)
def power_divergence(
    f_obs: _AsFloat32StrictND,
    f_exp: op.Just[float] | int | onp.ToJustFloat32_ND | None = None,
    ddof: int = 0,
    axis: int = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32 | Any]: ...
@overload  # 1d +f64
def power_divergence(
    f_obs: _AsFloat64_1D,
    f_exp: float | _AsFloat64_1D | None = None,
    ddof: onp.ToInt = 0,
    axis: int | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64]: ...
@overload  # 1d ~f32
def power_divergence(
    f_obs: onp.ToJustFloat32Strict1D,
    f_exp: op.Just[float] | int | onp.ToJustFloat32Strict1D | None = None,
    ddof: int = 0,
    axis: int | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32]: ...
@overload  # ?d +f64, axis=None
def power_divergence(
    f_obs: _AsFloat64_ND,
    f_exp: float | _AsFloat64_ND | None,
    ddof: onp.ToInt,
    axis: None,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64]: ...
@overload  # ?d +f64, axis=None (keyword)
def power_divergence(
    f_obs: _AsFloat64_ND,
    f_exp: float | _AsFloat64_ND | None = None,
    ddof: onp.ToInt = 0,
    *,
    axis: None,
    lambda_: PowerDivergenceStatistic | float | None = None,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64]: ...
@overload  # ?d +f64, keepdims=True
def power_divergence(
    f_obs: _AsFloat64_ND,
    f_exp: float | _AsFloat64_ND | None = None,
    ddof: onp.ToInt = 0,
    axis: int | tuple[int, ...] | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def power_divergence(
    f_obs: onp.ToJustFloat32_ND,
    f_exp: onp.ToJustFloat32_ND | None,
    ddof: int,
    axis: None,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32]: ...
@overload  # ?d ~f32, axis=None (keyword)
def power_divergence(
    f_obs: onp.ToJustFloat32_ND,
    f_exp: op.Just[float] | int | onp.ToJustFloat32_ND | None = None,
    ddof: int = 0,
    *,
    axis: None,
    lambda_: PowerDivergenceStatistic | float | None = None,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32]: ...
@overload  # ?d ~f32, keepdims=True
def power_divergence(
    f_obs: onp.ToJustFloat32_ND,
    f_exp: op.Just[float] | int | onp.ToJustFloat32_ND | None = None,
    ddof: int = 0,
    axis: int | tuple[int, ...] | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d, ddof: Nd
def power_divergence(
    f_obs: onp.ToFloatND,
    f_exp: _ToFloatOrND | None,
    ddof: onp.ToIntND,
    axis: int | tuple[int, ...] | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # ?d, ddof: Nd (keyword)
def power_divergence(
    f_obs: onp.ToFloatND,
    f_exp: _ToFloatOrND | None = None,
    *,
    ddof: onp.ToIntND,
    axis: int | tuple[int, ...] | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # fallback
def power_divergence(
    f_obs: onp.ToFloatND,
    f_exp: _ToFloatOrND | None = None,
    ddof: onp.ToInt = 0,
    axis: int | tuple[int, ...] | None = 0,
    lambda_: PowerDivergenceStatistic | float | None = None,
    *,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64 | Any]: ...

#
@overload  # array API
def chisquare[ArrayT: XPArray](
    f_obs: ArrayT,
    f_exp: _XPOrFloat | None = None,
    ddof: onp.ToInt = 0,
    axis: int | tuple[int, ...] | None = 0,
    *,
    sum_check: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> Power_divergenceResult[ArrayT]: ...
@overload  # ?d +f64  (workaround)
def chisquare(
    f_obs: _AsFloat64StrictND,
    f_exp: float | _AsFloat64_ND | None = None,
    ddof: onp.ToInt = 0,
    axis: int = 0,
    *,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64 | Any]: ...
@overload  # ?d ~f32  (workaround)
def chisquare(
    f_obs: _AsFloat32StrictND,
    f_exp: op.Just[float] | int | onp.ToJustFloat32_ND | None = None,
    ddof: int = 0,
    axis: int = 0,
    *,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32 | Any]: ...
@overload  # 1d +f64
def chisquare(
    f_obs: _AsFloat64_1D,
    f_exp: float | _AsFloat64_1D | None = None,
    ddof: onp.ToInt = 0,
    axis: int | None = 0,
    *,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64]: ...
@overload  # 1d ~f32
def chisquare(
    f_obs: onp.ToJustFloat32Strict1D,
    f_exp: op.Just[float] | int | onp.ToJustFloat32Strict1D | None = None,
    ddof: int = 0,
    axis: int | None = 0,
    *,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32]: ...
@overload  # ?d +f64, axis=None
def chisquare(
    f_obs: _AsFloat64_ND,
    f_exp: float | _AsFloat64_ND | None,
    ddof: onp.ToInt,
    axis: None,
    *,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64]: ...
@overload  # ?d +f64, axis=None (keyword)
def chisquare(
    f_obs: _AsFloat64_ND,
    f_exp: float | _AsFloat64_ND | None = None,
    ddof: onp.ToInt = 0,
    *,
    axis: None,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64]: ...
@overload  # ?d +f64, keepdims=True
def chisquare(
    f_obs: _AsFloat64_ND,
    f_exp: float | _AsFloat64_ND | None = None,
    ddof: onp.ToInt = 0,
    axis: int | tuple[int, ...] | None = 0,
    *,
    sum_check: bool = True,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def chisquare(
    f_obs: onp.ToJustFloat32_ND,
    f_exp: onp.ToJustFloat32_ND | None,
    ddof: int,
    axis: None,
    *,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32]: ...
@overload  # ?d ~f32, axis=None (keyword)
def chisquare(
    f_obs: onp.ToJustFloat32_ND,
    f_exp: op.Just[float] | int | onp.ToJustFloat32_ND | None = None,
    ddof: int = 0,
    *,
    axis: None,
    sum_check: bool = True,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float32]: ...
@overload  # ?d ~f32, keepdims=True
def chisquare(
    f_obs: onp.ToJustFloat32_ND,
    f_exp: op.Just[float] | int | onp.ToJustFloat32_ND | None = None,
    ddof: int = 0,
    axis: int | tuple[int, ...] | None = 0,
    *,
    sum_check: bool = True,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d, ddof: Nd
def chisquare(
    f_obs: onp.ToFloatND,
    f_exp: _ToFloatOrND | None,
    ddof: onp.ToIntND,
    axis: int | tuple[int, ...] | None = 0,
    *,
    sum_check: bool = True,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # ?d, ddof: Nd (keyword)
def chisquare(
    f_obs: onp.ToFloatND,
    f_exp: _ToFloatOrND | None = None,
    *,
    ddof: onp.ToIntND,
    axis: int | tuple[int, ...] | None = 0,
    sum_check: bool = True,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # fallback
def chisquare(
    f_obs: onp.ToFloatND,
    f_exp: _ToFloatOrND | None = None,
    ddof: onp.ToInt = 0,
    axis: int | tuple[int, ...] | None = 0,
    *,
    sum_check: bool = True,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64 | Any]: ...

#
@overload  # array API
def ks_1samp[ArrayT: XPArray](
    x: ArrayT,
    cdf: _ToXPCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> KstestResult[ArrayT, ArrayT]: ...
@overload  # ?d
def ks_1samp(
    x: _ToFloat64StrictND,
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # 1d ~f64
def ks_1samp(
    x: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # 1d +floating
def ks_1samp(
    x: onp.ToFloat64Strict1D,
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8]: ...
@overload  # 2d ~f64
def ks_1samp(
    x: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult1: ...
@overload  # 2d +floating
def ks_1samp(
    x: onp.ToFloat64Strict2D,
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]]: ...
@overload  # 3d ~f64
def ks_1samp(
    x: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult2: ...
@overload  # 3d +floating
def ks_1samp(
    x: onp.ToFloat64Strict3D,
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]]: ...
@overload  # nd ~f64, axis=None
def ks_1samp(
    x: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # nd +floating, axis=None
def ks_1samp(
    x: onp.ToFloat64_ND,
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8]: ...
@overload  # nd ~f64, keepdims=True
def ks_1samp(
    x: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> _KstestResultN: ...
@overload  # nd +floating, keepdims=True
def ks_1samp(
    x: onp.ToFloat64_ND,
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> KstestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int8]]: ...
@overload  # nd
def ks_1samp(
    x: onp.ToFloat64_ND,
    cdf: _ToCDF,
    args: Sequence[object] = (),
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...

#
@overload  # array API
def ks_2samp[ArrayT: XPArray](
    data1: ArrayT,
    data2: XPArray,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> KstestResult[ArrayT, ArrayT]: ...
@overload  # ?d +f64, ?d|1d +f64
def ks_2samp(
    data1: _AsFloat64StrictND,
    data2: _AsFloat64StrictND | _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32
def ks_2samp(
    data1: _AsFloat32StrictND,
    data2: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float32 | Any, np.int8 | Any]: ...
@overload  # ?d|1d +f64, ?d +f64
def ks_2samp(
    data1: _AsFloat64StrictND | _AsFloat64_1D,
    data2: _AsFloat64StrictND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # ?d +f64, 2d|3d +f64
def ks_2samp(
    data1: _AsFloat64StrictND,
    data2: _AsFloat64_2D | _AsFloat64_3D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResultN: ...
@overload  # ?d ~f32, 2d|3d ~f32
def ks_2samp(
    data1: _AsFloat32StrictND,
    data2: onp.ToJustFloat32Strict2D | onp.ToJustFloat32Strict3D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.ArrayND[np.float32], onp.ArrayND[np.int8]]: ...
@overload  # 2d|3d +f64, ?d +f64
def ks_2samp(
    data1: _AsFloat64_2D | _AsFloat64_3D,
    data2: _AsFloat64StrictND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResultN: ...
@overload  # 2d +f64, <=2d +f64
def ks_2samp(
    data1: _AsFloat64_2D,
    data2: _AsFloat64_2D | _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult1: ...
@overload  # <=2d +f64, 2d +f64
def ks_2samp(
    data1: _AsFloat64_2D | _AsFloat64_1D,
    data2: _AsFloat64_2D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult1: ...
@overload  # 2d ~f32, 2d ~f32
def ks_2samp(
    data1: onp.ToJustFloat32Strict2D,
    data2: onp.ToJustFloat32Strict2D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array1D[np.float32], onp.Array1D[np.int8]]: ...
@overload  # 1d +f64, 1d +f64
def ks_2samp(
    data1: _AsFloat64_1D,
    data2: _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # 1d ~f32, 1d ~f32
def ks_2samp(
    data1: onp.ToJustFloat32Strict1D,
    data2: onp.ToJustFloat32Strict1D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float32, np.int8]: ...
@overload  # 3d +f64, <=3d +f64
def ks_2samp(
    data1: _AsFloat64_3D,
    data2: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult2: ...
@overload  # <=3d +f64, 3d +f64
def ks_2samp(
    data1: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    data2: _AsFloat64_3D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult2: ...
@overload  # 3d ~f32, 3d ~f32
def ks_2samp(
    data1: onp.ToJustFloat32Strict3D,
    data2: onp.ToJustFloat32Strict3D,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array2D[np.float32], onp.Array2D[np.int8]]: ...
@overload  # Nd ~f32, Nd ~f32
def ks_2samp(
    data1: onp.ToJustFloat32_ND,
    data2: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float32 | Any, np.int8 | Any]: ...
@overload  # Nd, Nd
def ks_2samp(
    data1: onp.ToFloatND,
    data2: onp.ToFloatND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # ?d ~f32, ?d ~f32, keepdims=True
def ks_2samp(
    data1: onp.ToJustFloat32_ND,
    data2: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> KstestResult[onp.ArrayND[np.float32], onp.ArrayND[np.int8]]: ...
@overload  # ?d ~f32, ?d ~f32, axis=None
def ks_2samp(
    data1: onp.ToJustFloat32_ND,
    data2: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float32, np.int8]: ...
@overload  # fallback, axis=None
def ks_2samp(
    data1: onp.ToFloatND,
    data2: onp.ToFloatND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # fallback, keepdims=True
def ks_2samp(
    data1: onp.ToFloatND,
    data2: onp.ToFloatND,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> _KstestResultN: ...

# 1-sample iff `cdf` is a name or callable
@overload  # array API
def kstest[ArrayT: XPArray](
    rvs: ArrayT,
    cdf: XPArray | _ToXPCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> KstestResult[ArrayT, ArrayT]: ...
@overload  # 1-sample, ?d
def kstest(
    rvs: _ToFloat64StrictND,
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # 1-sample, 1d ~f64
def kstest(
    rvs: str | _RVSCallable | onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # 1-sample, 1d +floating
def kstest(
    rvs: onp.ToFloat64Strict1D,
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8]: ...
@overload  # 1-sample, 2d ~f64
def kstest(
    rvs: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult1: ...
@overload  # 1-sample, 2d +floating
def kstest(
    rvs: onp.ToFloat64Strict2D,
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]]: ...
@overload  # 1-sample, 3d ~f64
def kstest(
    rvs: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult2: ...
@overload  # 1-sample, 3d +floating
def kstest(
    rvs: onp.ToFloat64Strict3D,
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]]: ...
@overload  # 1-sample, nd ~f64, axis=None
def kstest(
    rvs: str | _RVSCallable | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # 1-sample, nd +floating, axis=None
def kstest(
    rvs: onp.ToFloat64_ND,
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8]: ...
@overload  # 1-sample, nd ~f64, keepdims=True
def kstest(
    rvs: str | _RVSCallable | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> _KstestResultN: ...
@overload  # 1-sample, nd +floating, keepdims=True
def kstest(
    rvs: onp.ToFloat64_ND,
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> KstestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int8]]: ...
@overload  # 1-sample, nd
def kstest(
    rvs: onp.ToFloat64_ND,
    cdf: str | _ToCDF,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS1TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # 2-sample, ?d, ?d|1d
def kstest(
    rvs: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape],
    cdf: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape] | onp.ToFloatStrict1D,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # 2-sample, ?d|1d, ?d
def kstest(
    rvs: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape] | onp.ToFloatStrict1D,
    cdf: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...
@overload  # 2-sample, ?d, 2d|3d
def kstest(
    rvs: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape],
    cdf: onp.ToFloatStrict2D | onp.ToFloatStrict3D,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResultN: ...
@overload  # 2-sample, 2d|3d, ?d
def kstest(
    rvs: onp.ToFloatStrict2D | onp.ToFloatStrict3D,
    cdf: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResultN: ...
@overload  # 2-sample, 1d, 1d ~f64
def kstest(
    rvs: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    cdf: onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # 2-sample, 1d, 1d ~T
def kstest[FloatT: np.float32 | np.float16](
    rvs: onp.ToArrayStrict1D[FloatT, FloatT],
    cdf: op.Just[onp.Array1D[FloatT]],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[FloatT, np.int8]: ...
@overload  # 2-sample, 1d, 1d +floating
def kstest(
    rvs: onp.ToFloatStrict1D,
    cdf: onp.ToFloatStrict1D,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8]: ...
@overload  # 2-sample, 2d, <=2d ~f64
def kstest(
    rvs: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    cdf: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool]
    | onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult1: ...
@overload  # 2-sample, <=2d, 2d ~f64
def kstest(
    rvs: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool]
    | onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    cdf: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult1: ...
@overload  # 2-sample, 2d, 2d ~T
def kstest[FloatT: np.float32 | np.float16](
    rvs: onp.ToArrayStrict2D[FloatT, FloatT],
    cdf: op.Just[onp.Array2D[FloatT]],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array1D[FloatT], onp.Array1D[np.int8]]: ...
@overload  # 2-sample, 2d, <=2d +floating
def kstest(
    rvs: onp.ToFloatStrict2D,
    cdf: onp.ToFloatStrict2D | onp.ToFloatStrict1D,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]]: ...
@overload  # 2-sample, <=2d, 2d +floating
def kstest(
    rvs: onp.ToFloatStrict2D | onp.ToFloatStrict1D,
    cdf: onp.ToFloatStrict2D,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]]: ...
@overload  # 2-sample, 3d, <=3d ~f64
def kstest(
    rvs: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    cdf: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool]
    | onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool]
    | onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult2: ...
@overload  # 2-sample, <=3d, 3d ~f64
def kstest(
    rvs: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool]
    | onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool]
    | onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool],
    cdf: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer | np.bool],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult2: ...
@overload  # 2-sample, 3d, 3d ~T
def kstest[FloatT: np.float32 | np.float16](
    rvs: onp.ToArrayStrict3D[FloatT, FloatT],
    cdf: op.Just[onp.Array3D[FloatT]],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array2D[FloatT], onp.Array2D[np.int8]]: ...
@overload  # 2-sample, 3d, <=3d +floating
def kstest(
    rvs: onp.ToFloatStrict3D,
    cdf: onp.ToFloatStrict3D | onp.ToFloatStrict2D | onp.ToFloatStrict1D,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]]: ...
@overload  # 2-sample, <=3d, 3d +floating
def kstest(
    rvs: onp.ToFloatStrict3D | onp.ToFloatStrict2D | onp.ToFloatStrict1D,
    cdf: onp.ToFloatStrict3D,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]]: ...
@overload  # 2-sample, nd ~f64, axis=None
def kstest(
    rvs: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    cdf: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> _KstestResult0: ...
@overload  # 2-sample, nd ~T, axis=None
def kstest[FloatT: np.float32 | np.float16](
    rvs: onp.ToArrayND[FloatT, FloatT],
    cdf: op.Just[onp.ArrayND[FloatT]],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[FloatT, np.int8]: ...
@overload  # 2-sample, nd +floating, axis=None
def kstest(
    rvs: onp.ToFloatND,
    cdf: onp.ToFloatND,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8]: ...
@overload  # 2-sample, nd ~f64, keepdims=True
def kstest(
    rvs: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    cdf: onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> _KstestResultN: ...
@overload  # 2-sample, nd ~T, keepdims=True
def kstest[FloatT: np.float32 | np.float16](
    rvs: onp.ToArrayND[FloatT, FloatT],
    cdf: op.Just[onp.ArrayND[FloatT]],
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> KstestResult[onp.ArrayND[FloatT], onp.ArrayND[np.int8]]: ...
@overload  # 2-sample, nd +floating, keepdims=True
def kstest(
    rvs: onp.ToFloatND,
    cdf: onp.ToFloatND,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> KstestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int8]]: ...
@overload  # 2-sample, nd
def kstest(
    rvs: onp.ToFloatND,
    cdf: onp.ToFloatND,
    args: Sequence[object] = (),
    N: int = 20,
    alternative: Alternative = "two-sided",
    method: _KS2TestMethod = "auto",
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KstestResult[np.float64 | Any, np.int8 | Any]: ...

#
@deprecated("This function is deprecated and will be removed in SciPy 2.2.0.")
def tiecorrect(rankvals: onp.ToFloatND) -> float: ...

#
@overload  # ?d, ?d|1d
def ranksums(
    x: _ToFloat64StrictND,
    y: _ToFloat64StrictND | onp.ToFloat64Strict1D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[np.float64 | Any]: ...
@overload  # ?d|1d, ?d
def ranksums(
    x: _ToFloat64StrictND | onp.ToFloat64Strict1D,
    y: _ToFloat64StrictND,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[np.float64 | Any]: ...
@overload  # ?d, 2d|3d
def ranksums(
    x: _ToFloat64StrictND,
    y: onp.ToFloat64Strict2D | onp.ToFloat64Strict3D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[onp.ArrayND[np.float64]]: ...
@overload  # 2d|3d, ?d
def ranksums(
    x: onp.ToFloat64Strict2D | onp.ToFloat64Strict3D,
    y: _ToFloat64StrictND,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[onp.ArrayND[np.float64]]: ...
@overload  # 1d, 1d
def ranksums(
    x: onp.ToFloat64Strict1D,
    y: onp.ToFloat64Strict1D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[np.float64]: ...
@overload  # 2d, <=2d
def ranksums(
    x: onp.ToFloat64Strict2D,
    y: onp.ToFloat64Strict2D | onp.ToFloat64Strict1D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[onp.Array1D[np.float64]]: ...
@overload  # <=2d, 2d
def ranksums(
    x: onp.ToFloat64Strict2D | onp.ToFloat64Strict1D,
    y: onp.ToFloat64Strict2D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[onp.Array1D[np.float64]]: ...
@overload  # 3d, <=3d
def ranksums(
    x: onp.ToFloat64Strict3D,
    y: onp.ToFloat64Strict3D | onp.ToFloat64Strict2D | onp.ToFloat64Strict1D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[onp.Array2D[np.float64]]: ...
@overload  # <=3d, 3d
def ranksums(
    x: onp.ToFloat64Strict3D | onp.ToFloat64Strict2D | onp.ToFloat64Strict1D,
    y: onp.ToFloat64Strict3D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[onp.Array2D[np.float64]]: ...
@overload  # Nd, Nd
def ranksums(
    x: onp.ToFloat64_ND,
    y: onp.ToFloat64_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[np.float64 | Any]: ...
@overload  # axis=None
def ranksums(
    x: onp.ToFloat64_ND,
    y: onp.ToFloat64_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> RanksumsResult[np.float64]: ...
@overload  # keepdims=True
def ranksums(
    x: onp.ToFloat64_ND,
    y: onp.ToFloat64_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> RanksumsResult[onp.ArrayND[np.float64]]: ...

#
@overload  # array API
def kruskal[ArrayT: XPArray](
    sample1: ArrayT,
    sample2: XPArray,
    /,
    *samples: XPArray,
    nan_policy: NanPolicy = "propagate",
    axis: int | tuple[int, ...] | None = 0,
    keepdims: bool = False,
) -> KruskalResult[ArrayT]: ...
@overload  # ?d +f64, ?d|1d +f64
def kruskal(
    sample1: _AsFloat64StrictND,
    sample2: _AsFloat64StrictND | _AsFloat64_1D,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[np.float64 | Any]: ...
@overload  # ?d|1d +f64, ?d +f64
def kruskal(
    sample1: _AsFloat64StrictND | _AsFloat64_1D,
    sample2: _AsFloat64StrictND,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32
def kruskal(
    sample1: _AsFloat32StrictND,
    sample2: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    /,
    *samples: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[np.float32 | Any]: ...
@overload  # 1d +f64, 1d +f64
def kruskal(
    sample1: _AsFloat64_1D,
    sample2: _AsFloat64_1D,
    /,
    *samples: _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[np.float64]: ...
@overload  # 1d ~f32, 1d ~f32
def kruskal(
    sample1: onp.ToJustFloat32Strict1D,
    sample2: onp.ToJustFloat32Strict1D,
    /,
    *samples: onp.ToJustFloat32Strict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[np.float32]: ...
@overload  # ?d +f64, 2d|3d +f64
def kruskal(
    sample1: _AsFloat64StrictND,
    sample2: _AsFloat64_2D | _AsFloat64_3D,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.ArrayND[np.float64]]: ...
@overload  # 2d|3d +f64, ?d +f64
def kruskal(
    sample1: _AsFloat64_2D | _AsFloat64_3D,
    sample2: _AsFloat64StrictND,
    /,
    *samples: _AsFloat64StrictND | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, 2d|3d ~f32
def kruskal(
    sample1: _AsFloat32StrictND,
    sample2: onp.ToJustFloat32Strict2D | onp.ToJustFloat32Strict3D,
    /,
    *samples: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.ArrayND[np.float32]]: ...
@overload  # 2d +f64, <=2d +f64
def kruskal(
    sample1: _AsFloat64_2D,
    sample2: _AsFloat64_2D | _AsFloat64_1D,
    /,
    *samples: _AsFloat64_2D | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.Array1D[np.float64]]: ...
@overload  # <=2d +f64, 2d +f64
def kruskal(
    sample1: _AsFloat64_2D | _AsFloat64_1D,
    sample2: _AsFloat64_2D,
    /,
    *samples: _AsFloat64_2D | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.Array1D[np.float64]]: ...
@overload  # 2d ~f32, 2d ~f32
def kruskal(
    sample1: onp.ToJustFloat32Strict2D,
    sample2: onp.ToJustFloat32Strict2D,
    /,
    *samples: onp.ToJustFloat32Strict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.Array1D[np.float32]]: ...
@overload  # 3d +f64, <=3d +f64
def kruskal(
    sample1: _AsFloat64_3D,
    sample2: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    /,
    *samples: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.Array2D[np.float64]]: ...
@overload  # <=3d +f64, 3d +f64
def kruskal(
    sample1: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    sample2: _AsFloat64_3D,
    /,
    *samples: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.Array2D[np.float64]]: ...
@overload  # 3d ~f32, 3d ~f32
def kruskal(
    sample1: onp.ToJustFloat32Strict3D,
    sample2: onp.ToJustFloat32Strict3D,
    /,
    *samples: onp.ToJustFloat32Strict3D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.Array2D[np.float32]]: ...
@overload  # Nd +f64, Nd +f64
def kruskal(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~f32, Nd ~f32
def kruskal(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[onp.ArrayND[np.float32] | Any]: ...
@overload  # ?d +f64, ?d +f64, axis=None
def kruskal(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[np.float64]: ...
@overload  # ?d ~f32, ?d ~f32, axis=None
def kruskal(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> KruskalResult[np.float32]: ...
@overload  # ?d +f64, ?d +f64, keepdims=True
def kruskal(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> KruskalResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, ?d ~f32, keepdims=True
def kruskal(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> KruskalResult[onp.ArrayND[np.float32]]: ...
@overload  # fallback
def kruskal(
    sample1: onp.ToFloatND,
    sample2: onp.ToFloatND,
    /,
    *samples: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> KruskalResult[np.float64 | Any]: ...

#
@overload  # array API
def friedmanchisquare[ArrayT: XPArray](
    sample1: ArrayT,
    sample2: XPArray,
    sample3: XPArray,
    /,
    *samples: XPArray,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> FriedmanchisquareResult[ArrayT]: ...
@overload  # ?d ~f64 | +integer, axis=None
def friedmanchisquare(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    sample3: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[np.float64]: ...
@overload  # ?d ~f64 | +integer
def friedmanchisquare(
    sample1: _AsFloat64StrictND,
    sample2: _AsFloat64StrictND,
    sample3: _AsFloat64StrictND,
    /,
    *samples: _AsFloat64_ND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[np.float64 | Any]: ...
@overload  # 1d ~f64 | +integer
def friedmanchisquare(
    sample1: _AsFloat64_1D,
    sample2: _AsFloat64_1D,
    sample3: _AsFloat64_1D,
    /,
    *samples: _AsFloat64_1D,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[np.float64]: ...
@overload  # 2d ~f64 | +integer
def friedmanchisquare(
    sample1: _AsFloat64_2D,
    sample2: _AsFloat64_2D,
    sample3: _AsFloat64_2D,
    /,
    *samples: _AsFloat64_2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[onp.Array1D[np.float64]]: ...
@overload  # 3d ~f64 | +integer
def friedmanchisquare(
    sample1: _AsFloat64_3D,
    sample2: _AsFloat64_3D,
    sample3: _AsFloat64_3D,
    /,
    *samples: _AsFloat64_3D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[onp.Array2D[np.float64]]: ...
@overload  # ?d ~f64 | +integer, keepdims=True
def friedmanchisquare(
    sample1: _AsFloat64_ND,
    sample2: _AsFloat64_ND,
    sample3: _AsFloat64_ND,
    /,
    *samples: _AsFloat64_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> FriedmanchisquareResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def friedmanchisquare(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    sample3: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[np.float32]: ...
@overload  # ?d ~f32
def friedmanchisquare(
    sample1: _AsFloat32StrictND,
    sample2: _AsFloat32StrictND,
    sample3: _AsFloat32StrictND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[np.float32 | Any]: ...
@overload  # 1d ~f32
def friedmanchisquare(
    sample1: onp.ToJustFloat32Strict1D,
    sample2: onp.ToJustFloat32Strict1D,
    sample3: onp.ToJustFloat32Strict1D,
    /,
    *samples: onp.ToJustFloat32Strict1D,
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[np.float32]: ...
@overload  # 2d ~f32
def friedmanchisquare(
    sample1: onp.ToJustFloat32Strict2D,
    sample2: onp.ToJustFloat32Strict2D,
    sample3: onp.ToJustFloat32Strict2D,
    /,
    *samples: onp.ToJustFloat32Strict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[onp.Array1D[np.float32]]: ...
@overload  # 3d ~f32
def friedmanchisquare(
    sample1: onp.ToJustFloat32Strict3D,
    sample2: onp.ToJustFloat32Strict3D,
    sample3: onp.ToJustFloat32Strict3D,
    /,
    *samples: onp.ToJustFloat32Strict3D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[onp.Array2D[np.float32]]: ...
@overload  # ?d ~f32, keepdims=True
def friedmanchisquare(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    sample3: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> FriedmanchisquareResult[onp.ArrayND[np.float32]]: ...
@overload  # ?d ~f32, fallback
def friedmanchisquare(
    sample1: onp.ToJustFloat32_ND,
    sample2: onp.ToJustFloat32_ND,
    sample3: onp.ToJustFloat32_ND,
    /,
    *samples: onp.ToJustFloat32_ND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> FriedmanchisquareResult[np.float32 | Any]: ...
@overload  # ?d +floating
def friedmanchisquare(
    sample1: _ToFloatStrictND,
    sample2: _ToFloatStrictND,
    sample3: _ToFloatStrictND,
    /,
    *samples: onp.ToFloatND,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[np.float64 | Any]: ...
@overload  # 2d +floating
def friedmanchisquare(
    sample1: onp.ToFloatStrict2D,
    sample2: onp.ToFloatStrict2D,
    sample3: onp.ToFloatStrict2D,
    /,
    *samples: onp.ToFloatStrict2D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[onp.Array1D[np.float64 | Any]]: ...
@overload  # 3d +floating
def friedmanchisquare(
    sample1: onp.ToFloatStrict3D,
    sample2: onp.ToFloatStrict3D,
    sample3: onp.ToFloatStrict3D,
    /,
    *samples: onp.ToFloatStrict3D,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> FriedmanchisquareResult[onp.Array2D[np.float64 | Any]]: ...
@overload  # ?d +floating, keepdims=True
def friedmanchisquare(
    sample1: onp.ToFloatND,
    sample2: onp.ToFloatND,
    sample3: onp.ToFloatND,
    /,
    *samples: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> FriedmanchisquareResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # fallback
def friedmanchisquare(
    sample1: onp.ToFloatND,
    sample2: onp.ToFloatND,
    sample3: onp.ToFloatND,
    /,
    *samples: onp.ToFloatND,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> FriedmanchisquareResult[np.float64 | Any]: ...

#
@overload  # array API
def brunnermunzel[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: bool = False,
) -> BrunnerMunzelResult[ArrayT]: ...
@overload  # ?d +f64, ?d|1d +f64
def brunnermunzel(
    x: _AsFloat64StrictND,
    y: _AsFloat64StrictND | _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[np.float64 | Any]: ...
@overload  # ?d|1d +f64, ?d +f64
def brunnermunzel(
    x: _AsFloat64StrictND | _AsFloat64_1D,
    y: _AsFloat64StrictND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32
def brunnermunzel(
    x: _AsFloat32StrictND,
    y: _AsFloat32StrictND | onp.ToJustFloat32Strict1D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[np.float32 | Any]: ...
@overload  # 1d +f64, 1d +f64
def brunnermunzel(
    x: _AsFloat64_1D,
    y: _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[np.float64]: ...
@overload  # 1d ~f32, 1d ~f32
def brunnermunzel(
    x: onp.ToJustFloat32Strict1D,
    y: onp.ToJustFloat32Strict1D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[np.float32]: ...
@overload  # ?d +f64, 2d|3d +f64
def brunnermunzel(
    x: _AsFloat64StrictND,
    y: _AsFloat64_2D | _AsFloat64_3D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.ArrayND[np.float64]]: ...
@overload  # 2d|3d +f64, ?d +f64
def brunnermunzel(
    x: _AsFloat64_2D | _AsFloat64_3D,
    y: _AsFloat64StrictND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, 2d|3d ~f32
def brunnermunzel(
    x: _AsFloat32StrictND,
    y: onp.ToJustFloat32Strict2D | onp.ToJustFloat32Strict3D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.ArrayND[np.float32]]: ...
@overload  # 2d +f64, <=2d +f64
def brunnermunzel(
    x: _AsFloat64_2D,
    y: _AsFloat64_2D | _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.Array1D[np.float64]]: ...
@overload  # <=2d +f64, 2d +f64
def brunnermunzel(
    x: _AsFloat64_2D | _AsFloat64_1D,
    y: _AsFloat64_2D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.Array1D[np.float64]]: ...
@overload  # 2d ~f32, 2d ~f32
def brunnermunzel(
    x: onp.ToJustFloat32Strict2D,
    y: onp.ToJustFloat32Strict2D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.Array1D[np.float32]]: ...
@overload  # 3d +f64, <=3d +f64
def brunnermunzel(
    x: _AsFloat64_3D,
    y: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.Array2D[np.float64]]: ...
@overload  # <=3d +f64, 3d +f64
def brunnermunzel(
    x: _AsFloat64_3D | _AsFloat64_2D | _AsFloat64_1D,
    y: _AsFloat64_3D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.Array2D[np.float64]]: ...
@overload  # 3d ~f32, 3d ~f32
def brunnermunzel(
    x: onp.ToJustFloat32Strict3D,
    y: onp.ToJustFloat32Strict3D,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.Array2D[np.float32]]: ...
@overload  # Nd +f64, Nd +f64
def brunnermunzel(
    x: _AsFloat64_ND,
    y: _AsFloat64_ND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int | tuple[int, ...] = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~f32, Nd ~f32
def brunnermunzel(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int | tuple[int, ...] = 0,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[onp.ArrayND[np.float32] | Any]: ...
@overload  # ?d +f64, ?d +f64, axis=None
def brunnermunzel(
    x: _AsFloat64_ND,
    y: _AsFloat64_ND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: None,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[np.float64]: ...
@overload  # ?d ~f32, ?d ~f32, axis=None
def brunnermunzel(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: None,
    keepdims: L[False] = False,
) -> BrunnerMunzelResult[np.float32]: ...
@overload  # ?d +f64, ?d +f64, keepdims=True
def brunnermunzel(
    x: _AsFloat64_ND,
    y: _AsFloat64_ND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[True],
) -> BrunnerMunzelResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d ~f32, ?d ~f32, keepdims=True
def brunnermunzel(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[True],
) -> BrunnerMunzelResult[onp.ArrayND[np.float32]]: ...
@overload  # fallback
def brunnermunzel(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    alternative: Alternative = "two-sided",
    distribution: L["t", "normal"] = "t",
    nan_policy: NanPolicy = "propagate",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: bool = False,
) -> BrunnerMunzelResult[np.float64 | Any]: ...

# NOTE: in practice, `?d` input is mostly 1d (0d result), and `Nd` is mostly >2d input or a tuple `axis` (>0d result)
@overload  # array API
def combine_pvalues[ArrayT: XPArray](
    pvalues: ArrayT,
    method: _CombinePValuesMethod = "fisher",
    weights: XPArray | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> SignificanceResult[ArrayT]: ...
@overload  # ?d T@floating
def combine_pvalues[FloatT: npc.floating](
    pvalues: onp.ArrayND[FloatT, _JustAnyShape],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[FloatT | Any]: ...
@overload  # 1d float
def combine_pvalues(
    pvalues: Sequence[float],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloat1D | None = None,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # 1d T@floating
def combine_pvalues[FloatT: npc.floating](
    pvalues: onp.Array1D[FloatT],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloat1D | None = None,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[FloatT]: ...
@overload  # 2d float
def combine_pvalues(
    pvalues: Sequence[Sequence[float]],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[onp.Array1D[np.float64]]: ...
@overload  # 2d T@floating
def combine_pvalues[FloatT: npc.floating](
    pvalues: onp.Array2D[FloatT],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloat1D | onp.ToFloat2D | None = None,
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[onp.Array1D[FloatT]]: ...
@overload  # Nd T@floating
def combine_pvalues[FloatT: npc.floating](
    pvalues: onp.ArrayND[FloatT],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[onp.ArrayND[FloatT] | Any]: ...
@overload  # Nd T@floating, axis=None
def combine_pvalues[FloatT: npc.floating](
    pvalues: onp.ArrayND[FloatT],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[FloatT]: ...
@overload  # Nd float, axis=None
def combine_pvalues(
    pvalues: onp.SequenceND[float],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # Nd floating
def combine_pvalues(
    pvalues: onp.ToFloatND,
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> SignificanceResult[np.float64 | Any]: ...
@overload  # Nd T@floating, keepdims=True
def combine_pvalues[FloatT: npc.floating, ShapeT: tuple[int, ...]](
    pvalues: onp.ArrayND[FloatT, ShapeT],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[FloatT, ShapeT]]: ...
@overload  # Nd float, keepdims=True
def combine_pvalues(
    pvalues: onp.SequenceND[float],
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[np.float64]]: ...
@overload  # ?d floating, keepdims=True
def combine_pvalues(
    pvalues: onp.ToFloatND,
    method: _CombinePValuesMethod = "fisher",
    weights: onp.ToFloatND | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> SignificanceResult[onp.ArrayND[np.float64 | Any]]: ...

#
def fisher_exact(
    table: onp.ToFloat2D, alternative: Alternative | None = None, *, method: ResamplingMethod | None = None
) -> SignificanceResult[float]: ...

# undocumented
def quantile_test_iv(
    x: onp.ToFloatND,
    q: float | _Real0D,
    p: float | npc.floating,
    alternative: Alternative,
    axis: int | None,
    keepdims: bool | None,
) -> tuple[onp.ArrayND[_Real0D], _Real0D, npc.floating, Alternative]: ...

#
@overload  # array API
def quantile_test[ArrayT: XPArray](
    x: ArrayT,
    *,
    q: float | XPArray = 0.0,
    p: float | XPArray = 0.5,
    alternative: Alternative = "two-sided",
    axis: int | None = 0,
    keepdims: bool | None = None,
) -> QuantileTestResult[ArrayT]: ...
@overload  # 1d T@floating
def quantile_test[FloatT: npc.floating](
    x: onp.Array1D[FloatT],
    *,
    q: float | _Real0D = 0.0,
    p: float | npc.floating = 0.5,
    alternative: Alternative = "two-sided",
    axis: int | None = 0,
    keepdims: L[False] | None = None,
) -> QuantileTestResult[FloatT]: ...
@overload  # 1d +integer | ~f64
def quantile_test(
    x: onp.ToIntStrict1D | onp.ToJustFloat64Strict1D,
    *,
    q: float | _Real0D = 0.0,
    p: float | npc.floating = 0.5,
    alternative: Alternative = "two-sided",
    axis: int | None = 0,
    keepdims: L[False] | None = None,
) -> QuantileTestResult[np.float64]: ...
@overload  # Nd T@floating, axis=None
def quantile_test[FloatT: npc.floating](
    x: onp.ArrayND[FloatT],
    *,
    q: float | _Real0D = 0.0,
    p: float | npc.floating = 0.5,
    alternative: Alternative = "two-sided",
    axis: None,
    keepdims: L[False] | None = None,
) -> QuantileTestResult[FloatT]: ...
@overload  # Nd +integer | ~f64, axis=None
def quantile_test(
    x: onp.ToIntND | onp.ToJustFloat64_ND,
    *,
    q: float | _Real0D = 0.0,
    p: float | npc.floating = 0.5,
    alternative: Alternative = "two-sided",
    axis: None,
    keepdims: L[False] | None = None,
) -> QuantileTestResult[np.float64]: ...
@overload  # fallback
def quantile_test(
    x: onp.ToFloatND,
    *,
    q: float | _Real0D | onp.ToArrayND[float, _Real0D] = 0.0,
    p: float | npc.floating | onp.ToArrayND[float, npc.floating] = 0.5,
    alternative: Alternative = "two-sided",
    axis: int | None = 0,
    keepdims: bool | None = None,
) -> QuantileTestResult[onp.ArrayND[np.float64 | Any] | Any]: ...

#
@overload  # 1d
def wasserstein_distance_nd(
    u_values: onp.ToFloatStrict1D,
    v_values: onp.ToFloatStrict1D,
    u_weights: onp.ToFloatND | None = None,
    v_weights: onp.ToFloatND | None = None,
) -> np.float64: ...
@overload  # Nd
def wasserstein_distance_nd(
    u_values: onp.ToFloatND,
    v_values: onp.ToFloatND,
    u_weights: onp.ToFloatND | None = None,
    v_weights: onp.ToFloatND | None = None,
) -> float | np.float64: ...

#
def wasserstein_distance(
    u_values: onp.ToFloat1D,
    v_values: onp.ToFloat1D,
    u_weights: onp.ToFloatND | None = None,
    v_weights: onp.ToFloatND | None = None,
) -> np.float64: ...

#
def energy_distance(
    u_values: onp.ToFloat1D,
    v_values: onp.ToFloat1D,
    u_weights: onp.ToFloatND | None = None,
    v_weights: onp.ToFloatND | None = None,
) -> np.float64: ...

#
@overload  # array API
def rankdata[ArrayT: XPArray](
    a: ArrayT, method: _RankMethod = "average", *, axis: int | None = None, nan_policy: NanPolicy = "propagate"
) -> ArrayT: ...
@overload  # T:inexact, axix: None (default)
def rankdata[InexactT: npc.inexact](
    a: onp.ArrayND[InexactT], method: _RankMethod = "average", *, axis: None = None, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[InexactT]: ...
@overload  # axix: None (default)
def rankdata(
    a: onp.ToFloatND, method: _RankMethod = "average", *, axis: None = None, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64]: ...
@overload  # shape: T, T:inexact, axis: int
def rankdata[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    a: onp.ArrayND[InexactT, ShapeT], method: _RankMethod = "average", *, axis: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # shape: T, axis: int
def rankdata[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.integer | np.bool, ShapeT],
    method: _RankMethod = "average",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # shape: T, axis: int
def rankdata[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.number | np.bool, ShapeT],
    method: _RankMethod = "average",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64 | Any, ShapeT]: ...
@overload  # shape: 1d, axis: int
def rankdata(
    a: Sequence[float], method: _RankMethod = "average", *, axis: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64]: ...
@overload  # shape: 2d, axis: int
def rankdata(
    a: Sequence[Sequence[float]], method: _RankMethod = "average", *, axis: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array2D[np.float64]: ...
@overload  # shape: 3d, axis: int
def rankdata(
    a: Sequence[Sequence[Sequence[float]]], method: _RankMethod = "average", *, axis: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.Array3D[np.float64]: ...
@overload  # shape: ?, axis: int | None
def rankdata(
    a: onp.ToComplexND, method: _RankMethod = "average", *, axis: int | None = None, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64 | Any]: ...

#
@overload  # array API
def expectile[ArrayT: XPArray](
    a: ArrayT,
    alpha: float | XPArray = 0.5,
    *,
    weights: XPArray | None = None,
    axis: int | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # Nd, axis=None
def expectile(
    a: onp.ToFloatND,
    alpha: onp.ToFloat64 = 0.5,
    *,
    weights: onp.ToFloatND | None = None,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # ?d  (workaround)
def expectile(
    a: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    alpha: onp.ToFloat64 = 0.5,
    *,
    weights: onp.ToFloatND | None = None,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> Any: ...
@overload  # 1d
def expectile(
    a: onp.ToFloatStrict1D,
    alpha: onp.ToFloat64 = 0.5,
    *,
    weights: onp.ToFloatND | None = None,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 2d
def expectile(
    a: onp.ToFloatStrict2D,
    alpha: onp.ToFloat64 = 0.5,
    *,
    weights: onp.ToFloatND | None = None,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # Nd
def expectile(
    a: onp.ToFloatND,
    alpha: onp.ToFloat64 = 0.5,
    *,
    weights: onp.ToFloatND | None = None,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[False] = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # known shape, keepdims=True
def expectile[ShapeT: tuple[int, ...]](
    a: onp.ArrayND[npc.floating | npc.integer, ShapeT],
    alpha: onp.ToFloat64 = 0.5,
    *,
    weights: onp.ToFloatND | None = None,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd, keepdims=True
def expectile(
    a: onp.ToFloatND,
    alpha: onp.ToFloat64 = 0.5,
    *,
    weights: onp.ToFloatND | None = None,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: L[True],
) -> onp.ArrayND[np.float64]: ...

#
@overload  # array API
def linregress[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    alternative: Alternative = "two-sided",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> LinregressResult[ArrayT]: ...
@overload  # ?d, ?d
def linregress(
    x: _ToFloatStrictND,
    y: _ToFloatStrictND,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[np.float64 | Any]: ...
@overload  # T:f32|f64 1d, 1d
def linregress[FloatT: np.float32 | np.float64](
    x: onp.Array1D[FloatT],
    y: op.Just[onp.Array1D[FloatT]],
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[FloatT]: ...
@overload  # 1d, 1d
def linregress(
    x: _AsFloat64_1D,
    y: _AsFloat64_1D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[np.float64]: ...
@overload  # T:f32|f64 2d, 2d
def linregress[FloatT: np.float32 | np.float64](
    x: onp.Array2D[FloatT],
    y: op.Just[onp.Array2D[FloatT]],
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.Array1D[FloatT]]: ...
@overload  # 2d, 2d
def linregress(
    x: _AsFloat64_2D,
    y: _AsFloat64_2D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.Array1D[np.float64]]: ...
@overload  # T:f32|f64 3d, 3d
def linregress[FloatT: np.float32 | np.float64](
    x: onp.Array3D[FloatT],
    y: op.Just[onp.Array3D[FloatT]],
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.Array2D[FloatT]]: ...
@overload  # 3d, 3d
def linregress(
    x: _AsFloat64_3D,
    y: _AsFloat64_3D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.Array2D[np.float64]]: ...
@overload  # 2d|3d, 2d|3d
def linregress(
    x: onp.ToFloatStrict2D | onp.ToFloatStrict3D,
    y: onp.ToFloatStrict2D | onp.ToFloatStrict3D,
    alternative: Alternative = "two-sided",
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # T:f32|f64 keepdims=True
def linregress[FloatT: np.float32 | np.float64](
    x: onp.ArrayND[FloatT],
    y: op.Just[onp.ArrayND[FloatT]],
    alternative: Alternative = "two-sided",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.ArrayND[FloatT]]: ...
@overload  # keepdims=True
def linregress(
    x: _AsFloat64_ND,
    y: _AsFloat64_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.ArrayND[np.float64]]: ...
@overload  # T:f32|f64 axis=None
def linregress[FloatT: np.float32 | np.float64](
    x: onp.ArrayND[FloatT],
    y: op.Just[onp.ArrayND[FloatT]],
    alternative: Alternative = "two-sided",
    *,
    axis: None,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[FloatT]: ...
@overload  # axis=None
def linregress(
    x: _AsFloat64_ND,
    y: _AsFloat64_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: None,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[np.float64]: ...
@overload  # nd, nd, keepdims=True
def linregress(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    alternative: Alternative = "two-sided",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[True],
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[onp.ArrayND[np.float64 | Any]]: ...
@overload  # nd, nd
def linregress(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    alternative: Alternative = "two-sided",
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> LinregressResult[np.float64 | Any]: ...

# NOTE: `lmoment` is currently numerically unstable after `order > 16`.
# See https://github.com/jorenham/Lmo/ for a more stable implementation that additionally supports generalized trimmed TL-moments,
# multivariate L- and TL-comoments, theoretical L- and TL-moments or `scipy.stats` distributions, and much more ;)

#
# NOTE: for scalar `order`, `?d` input is assumed to be 1d (0d result), and `Nd` to be >2d input or a tuple `axis` (>0d result)
@overload  # array API
def lmoment[ArrayT: XPArray](
    sample: ArrayT,
    order: onp.ToInt | onp.ToIntND | XPArray | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d f64, order: 1d
def lmoment(
    sample: onp.ArrayND[npc.floating64 | npc.integer, _JustAnyShape],
    order: onp.ToInt1D | None = None,
    *,
    axis: int = 0,
    keepdims: bool = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d f64, order: 0d
def lmoment(
    sample: onp.ArrayND[npc.floating64 | npc.integer, _JustAnyShape],
    order: onp.ToInt,
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> np.float64 | Any: ...
@overload  # ?d f64, order: 0d, keepdims=True
def lmoment(
    sample: onp.ArrayND[npc.floating64 | npc.integer, _JustAnyShape],
    order: onp.ToInt,
    *,
    axis: int = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d f32, order: 1d
def lmoment(
    sample: onp.ArrayND[np.float32 | np.float16, _JustAnyShape],
    order: onp.ToInt1D | None = None,
    *,
    axis: int = 0,
    keepdims: bool = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float32]: ...
@overload  # ?d f32, order: 0d
def lmoment(
    sample: onp.ArrayND[np.float32 | np.float16, _JustAnyShape],
    order: onp.ToInt,
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> np.float32 | Any: ...
@overload  # ?d f32, order: 0d, keepdims=True
def lmoment(
    sample: onp.ArrayND[np.float32 | np.float16, _JustAnyShape],
    order: onp.ToInt,
    *,
    axis: int = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float32]: ...
@overload  # 1d f64, order: 1d
def lmoment(
    sample: _AsFloat64_1D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | None = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload  # 1d f64, order: 1d, keepdims=True  # 8
def lmoment(
    sample: _AsFloat64_1D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float64]: ...
@overload  # 1d f64, order: 0d
def lmoment(
    sample: _AsFloat64_1D,
    order: onp.ToInt,
    *,
    axis: int | None = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload  # 1d f64, order: 0d, keepdims=True
def lmoment(
    sample: _AsFloat64_1D,
    order: onp.ToInt,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload  # 1d f32, order: 1d
def lmoment(
    sample: _AsFloat32_1D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | None = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float32]: ...
@overload  # 1d f32, order: 1d, keepdims=True
def lmoment(
    sample: _AsFloat32_1D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float32]: ...
@overload  # 1d f32, order: 0d
def lmoment(
    sample: _AsFloat32_1D,
    order: onp.ToInt,
    *,
    axis: int | None = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> np.float32: ...
@overload  # 1d f32, order: 0d, keepdims=True
def lmoment(
    sample: _AsFloat32_1D,
    order: onp.ToInt,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float32]: ...
@overload  # 2d f64, order: 1d
def lmoment(
    sample: _AsFloat64_2D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float64]: ...
@overload  # 2d f64, order: 1d, keepdims=True
def lmoment(
    sample: _AsFloat64_2D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array3D[np.float64]: ...
@overload  # 2d f64, order: 0d
def lmoment(
    sample: _AsFloat64_2D,
    order: onp.ToInt,
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload  # 2d f64, order: 0d, keepdims=True
def lmoment(
    sample: _AsFloat64_2D,
    order: onp.ToInt,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float64]: ...
@overload  # 2d f32, order: 1d
def lmoment(
    sample: _AsFloat32_2D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float32]: ...
@overload  # 2d f32, order: 1d, keepdims=True
def lmoment(
    sample: _AsFloat32_2D,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array3D[np.float32]: ...
@overload  # 2d f32, order: 0d
def lmoment(
    sample: _AsFloat32_2D,
    order: onp.ToInt,
    *,
    axis: int = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float32]: ...
@overload  # 2d f32, order: 0d, keepdims=True
def lmoment(
    sample: _AsFloat32_2D,
    order: onp.ToInt,
    *,
    axis: int | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array2D[np.float32]: ...
@overload  # nd f64, order: 1d, axis=None
def lmoment(  # type: ignore[overload-overlap]  # mypy false positive
    sample: _AsFloat64_ND,
    order: onp.ToInt1D | None = None,
    *,
    axis: None,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload  # nd f64, order: 1d
def lmoment(
    sample: _AsFloat64_ND,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: bool = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64]: ...
@overload  # nd f64, order: 0d
def lmoment(
    sample: _AsFloat64_ND,
    order: onp.ToInt,
    *,
    axis: int | tuple[int, ...] = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # nd f64, order: 0d, keepdims=True
def lmoment(
    sample: _AsFloat64_ND,
    order: onp.ToInt,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64]: ...
@overload  # nd f64, order: 0d, axis=None
def lmoment(
    sample: _AsFloat64_ND,
    order: onp.ToInt,
    *,
    axis: None,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload  # nd f32, order: 1d, axis=None
def lmoment(
    sample: _AsFloat32_ND,
    order: onp.ToInt1D | None = None,
    *,
    axis: None,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float32]: ...
@overload  # nd f32, order: 1d
def lmoment(
    sample: _AsFloat32_ND,
    order: onp.ToInt1D | None = None,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: bool = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float32]: ...
@overload  # nd f32, order: 0d
def lmoment(
    sample: _AsFloat32_ND,
    order: onp.ToInt,
    *,
    axis: int | tuple[int, ...] = 0,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float32] | Any: ...
@overload  # nd f32, order: 0d, keepdims=True
def lmoment(
    sample: _AsFloat32_ND,
    order: onp.ToInt,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: L[True],
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float32]: ...
@overload  # nd f32, order: 0d, axis=None
def lmoment(
    sample: _AsFloat32_ND,
    order: onp.ToInt,
    *,
    axis: None,
    keepdims: L[False] = False,
    sorted: bool = False,
    standardize: bool = True,
    nan_policy: NanPolicy = "propagate",
) -> np.float32: ...
