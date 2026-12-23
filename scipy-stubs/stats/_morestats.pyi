from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any, Generic, Literal, NamedTuple, Never, Protocol, Self, SupportsIndex, final, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._continuous_distns import gengamma_gen, invgamma_gen, norm_gen, t_gen
from ._distn_infrastructure import rv_continuous_frozen
from ._resampling import MonteCarloMethod, PermutationMethod
from ._stats_py import SignificanceResult
from ._typing import Alternative, BaseBunch, NanPolicy
from scipy.optimize import OptimizeResult

__all__ = [
    "anderson",
    "anderson_ksamp",
    "ansari",
    "bartlett",
    "bayes_mvs",
    "boxcox",
    "boxcox_llf",
    "boxcox_normmax",
    "boxcox_normplot",
    "circmean",
    "circstd",
    "circvar",
    "directional_stats",
    "false_discovery_control",
    "fligner",
    "kstat",
    "kstatvar",
    "levene",
    "median_test",
    "mood",
    "mvsdist",
    "ppcc_max",
    "ppcc_plot",
    "probplot",
    "shapiro",
    "wilcoxon",
    "yeojohnson",
    "yeojohnson_llf",
    "yeojohnson_normmax",
    "yeojohnson_normplot",
]

###

_NDT_co = TypeVar(
    "_NDT_co",
    covariant=True,
    bound=npc.floating | onp.ArrayND[npc.floating],
    default=np.float64 | onp.ArrayND[np.float64],
)  # fmt: skip

_DirectionT_co = TypeVar("_DirectionT_co", bound=onp.ArrayND[npc.inexact], default=onp.ArrayND[np.float64 | Any], covariant=True)
_LengthT_co = TypeVar(
    "_LengthT_co", bound=npc.floating | onp.ArrayND[npc.floating], default=onp.ArrayND[np.float64 | Any], covariant=True
)

type _AsF64 = float | npc.floating64 | onp.ToInt
type _AsF64_1D = onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool]
type _AsF64_2D = onp.ToArrayStrict2D[float, npc.floating64 | npc.integer | np.bool]
type _AsF64_ND = onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool]

type _JustAnyShape = tuple[Never, Never, Never, Never]  # workaround for https://github.com/microsoft/pyright/issues/10232
type _WorkaroundForPyright = tuple[int] | tuple[Any, ...]  # workaround for pyright on numpy<2.1
type _Tuple2[T] = tuple[T, T]
type _Tuple3[T] = tuple[T, T, T]

type _Float1D = onp.Array1D[np.float64]

type _KStatOrder = Literal[1, 2, 3, 4]
type _CenterMethod = Literal["mean", "median", "trimmed"]
type _RVCAnderson = Literal["norm", "expon", "logistic", "extreme1", "gumbel", "gumbel_l", "gumbel_r", "weibull_min"]
type _RVC0 = Literal[
    "anglit",
    "arcsine",
    "cauchy",
    "cosine",
    "expon",
    "gibrat",
    "gumbel_l",
    "gumbel_r",
    "halfcauchy",
    "halflogistic",
    "halfnorm",
    "hypsecant",
    "kstwobign",
    "laplace",
    "levy",
    "levy_l",
    "logistic",
    "maxwell",
    "moyal",
    "norm",
    "rayleigh",
    "semicircular",
    "uniform",
    "wald",
]
type _RVC1 = Literal[
    "alpha",
    "argus",
    "bradford",
    "chi",
    "chi2",
    "erlang",
    "exponnorm",
    "exponpow",
    "fatiguelife",
    "fisk",
    "gamma",
    "genextreme",
    "genlogistic",
    "gennorm",
    "genpareto",
    "gompertz",
    "invgamma",
    "invgauss",
    "invweibull",
    "loggamma",
    "loglaplace",
    "lognorm",
    "lomax",
    "nakagami",
    "pareto",
    "pearson3",
    "powerlaw",
    "powernorm",
    "rdist",
    "recipinvgauss",
    "rel_breitwigner",
    "rice",
    "skewcauchy",
    "skewnorm",
    "t",
    "triang",
    "tukeylambda",
    "vonmises",
    "vonmises_line",
    "weibull_max",
    "weibull_min",
    "wrapcauchy",
]
type _AndersonMethod = Literal["interpolate"] | MonteCarloMethod
type _AndersonVariant = Literal["midrank", "right", "continuous"]
type _AnsariMethod = Literal["auto", "asymptotic", "exact"] | PermutationMethod
type _WilcoxonMethod = Literal["auto", "exact", "asymptotic", "approx"] | PermutationMethod
type _ZeroMethod = Literal["wilcox", "pratt", "zsplit"]

type _ObjFun1D = Callable[[float], float | npc.floating]
type _MinFun1D = Callable[[_ObjFun1D], _HasX] | Callable[[_ObjFun1D], OptimizeResult]

@type_check_only
class _TestResult(NamedTuple, Generic[_NDT_co]):
    statistic: _NDT_co
    pvalue: _NDT_co

@type_check_only
class _ConfidenceInterval(NamedTuple):
    statistic: np.float64
    minmax: tuple[np.float64, np.float64]

# represents the e.g. `matplotlib.pyplot` module and a `matplotlib.axes.Axes` object with a `plot` and `text` method
@type_check_only
class _CanPlotText(Protocol):
    # NOTE: `Any` is required as return type because it's covariant, and not shouldn't be `Never`.
    def plot(self, /, *args: Any, **kwargs: Any) -> Any: ...
    def text(self, /, x: float, y: float, s: str, fontdict: dict[str, Any] | None = None, **kwargs: object) -> Any: ...

@type_check_only
class _CanPPF(Protocol):
    def ppf(self, q: onp.ArrayND[np.float64], /) -> onp.ArrayND[np.float64]: ...

@type_check_only
class _HasX(Protocol):
    x: float | npc.floating

###

@final
class _BigFloat: ...

@final
class DirectionalStats(Generic[_DirectionT_co, _LengthT_co]):
    mean_direction: _DirectionT_co
    mean_resultant_length: _LengthT_co

    def __init__(self, /, mean_direction: _DirectionT_co, mean_resultant_length: _LengthT_co) -> None: ...

class ShapiroResult(_TestResult[_NDT_co], Generic[_NDT_co]): ...
class AnsariResult(_TestResult[_NDT_co], Generic[_NDT_co]): ...
class BartlettResult(_TestResult[_NDT_co], Generic[_NDT_co]): ...
class LeveneResult(_TestResult[_NDT_co], Generic[_NDT_co]): ...
class FlignerResult(_TestResult[_NDT_co], Generic[_NDT_co]): ...

#
class Mean(_ConfidenceInterval): ...
class Variance(_ConfidenceInterval): ...
class Std_dev(_ConfidenceInterval): ...

class WilcoxonResult(BaseBunch[_NDT_co, _NDT_co], Generic[_NDT_co]):  # pyright: ignore[reportInvalidTypeArguments]  # zuban: ignore[type-var]
    zstatistic: _NDT_co  # might not be set (depends on `method`)

    @property
    def statistic(self, /) -> _NDT_co: ...
    @property
    def pvalue(self, /) -> _NDT_co: ...

    #
    def __new__(_cls, statistic: _NDT_co, pvalue: _NDT_co) -> Self: ...
    def __init__(self, /, statistic: _NDT_co, pvalue: _NDT_co) -> None: ...

class MedianTestResult[MedianT: npc.floating](BaseBunch[np.float64, np.float64, MedianT, onp.Array2D[np.int_]]):
    @property
    def statistic(self, /) -> np.float64: ...
    @property
    def pvalue(self, /) -> np.float64: ...
    @property
    def median(self, /) -> MedianT: ...
    @property
    def table(self, /) -> onp.Array2D[np.int_]: ...

    #
    def __new__(_cls, statistic: np.float64, pvalue: np.float64, median: MedianT, table: onp.Array2D[np.int_]) -> Self: ...
    def __init__(self, /, statistic: np.float64, pvalue: np.float64, median: MedianT, table: onp.Array2D[np.int_]) -> None: ...

def bayes_mvs(data: onp.ToFloatND, alpha: onp.ToFloat = 0.9) -> tuple[Mean, Variance, Std_dev]: ...

#
def mvsdist(
    data: onp.ToFloatND,
) -> (
    tuple[
        rv_continuous_frozen[norm_gen, np.float64],
        rv_continuous_frozen[norm_gen, np.float64],
        rv_continuous_frozen[norm_gen, np.float64],
    ]
    | tuple[
        rv_continuous_frozen[t_gen, np.float64],
        rv_continuous_frozen[invgamma_gen, np.float64],
        rv_continuous_frozen[gengamma_gen, np.float64],
    ]
): ...

#
@overload  # T:f32|f64, axis=None (default)
def kstat[FloatT: np.float32 | np.float64](
    data: onp.ArrayND[FloatT],
    n: _KStatOrder = 2,
    *,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def kstat[FloatT: np.float32 | np.float64](
    data: onp.ArrayND[FloatT],
    n: _KStatOrder = 2,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def kstat(
    data: _AsF64_ND,
    n: _KStatOrder = 2,
    *,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def kstat(
    data: _AsF64_ND,
    n: _KStatOrder = 2,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def kstat(
    data: onp.ToFloatND,
    n: _KStatOrder = 2,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> np.float64 | onp.ArrayND[np.float64] | Any: ...

#
@overload  # T:f32|f64, axis=None (default)
def kstatvar[FloatT: np.float32 | np.float64](
    data: onp.ArrayND[FloatT],
    n: _KStatOrder = 2,
    *,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def kstatvar[FloatT: np.float32 | np.float64](
    data: onp.ArrayND[FloatT],
    n: _KStatOrder = 2,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def kstatvar(
    data: _AsF64_ND,
    n: _KStatOrder = 2,
    *,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def kstatvar(
    data: _AsF64_ND,
    n: _KStatOrder = 2,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def kstatvar(
    data: onp.ToFloatND,
    n: _KStatOrder = 2,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> np.float64 | onp.ArrayND[np.float64] | Any: ...

#
@overload  # +f64
def probplot[ScalarT: npc.floating | npc.integer | np.bool](
    x: onp.ToArrayND[ScalarT, ScalarT],
    sparams: tuple[()] | None = (),
    dist: _RVC0 | _CanPPF = "norm",
    fit: Literal[True] = True,
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[tuple[onp.ArrayND[np.float64], onp.ArrayND[ScalarT]], _Tuple3[np.float64]]: ...
@overload  # +f64, fit=False
def probplot[ScalarT: npc.floating | npc.integer | np.bool](
    x: onp.ToArrayND[ScalarT, ScalarT],
    sparams: tuple[()] | None = (),
    dist: _RVC0 | _CanPPF = "norm",
    *,
    fit: Literal[False],
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[ScalarT]]: ...
@overload  # +f64, sparams
def probplot[ScalarT: npc.floating | npc.integer | np.bool](
    x: onp.ToArrayND[ScalarT, ScalarT],
    sparams: onp.ToFloat | Sequence[onp.ToFloat],
    dist: str | _CanPPF = "norm",
    fit: Literal[True] = True,
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[tuple[onp.ArrayND[np.float64], onp.ArrayND[ScalarT]], _Tuple3[np.float64]]: ...
@overload  # +f64, sparams, fit=False
def probplot[ScalarT: npc.floating | npc.integer | np.bool](
    x: onp.ToArrayND[ScalarT, ScalarT],
    sparams: onp.ToFloat | Sequence[onp.ToFloat],
    dist: str | _CanPPF = "norm",
    *,
    fit: Literal[False],
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[ScalarT]]: ...
@overload  # ~f64
def probplot(
    x: onp.ToJustFloat64_ND,
    sparams: tuple[()] | None = (),
    dist: _RVC0 | _CanPPF = "norm",
    fit: Literal[True] = True,
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[_Tuple2[onp.ArrayND[np.float64]], _Tuple3[np.float64]]: ...
@overload  # ~f64, fit=False
def probplot(
    x: onp.ToJustFloat64_ND,
    sparams: tuple[()] | None = (),
    dist: _RVC0 | _CanPPF = "norm",
    *,
    fit: Literal[False],
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # ~f64, sparams
def probplot(
    x: onp.ToJustFloat64_ND,
    sparams: onp.ToFloat | Sequence[onp.ToFloat],
    dist: str | _CanPPF = "norm",
    fit: Literal[True] = True,
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[_Tuple2[onp.ArrayND[np.float64]], _Tuple3[np.float64]]: ...
@overload  # ~f64, sparams, fit=False
def probplot(
    x: onp.ToJustFloat64_ND,
    sparams: onp.ToFloat | Sequence[onp.ToFloat],
    dist: str | _CanPPF = "norm",
    *,
    fit: Literal[False],
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # fallback
def probplot(
    x: onp.ToFloat | onp.ToFloatND,
    sparams: tuple[()] | None = (),
    dist: _RVC0 | _CanPPF = "norm",
    fit: Literal[True] = True,
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64 | Any]], _Tuple3[np.float64]]: ...
@overload  # fallback, fit=False
def probplot(
    x: onp.ToFloat | onp.ToFloatND,
    sparams: tuple[()] | None = (),
    dist: _RVC0 | _CanPPF = "norm",
    *,
    fit: Literal[False],
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64 | Any]]: ...
@overload  # fallback, sparams
def probplot(
    x: onp.ToFloat | onp.ToFloatND,
    sparams: onp.ToFloat | Sequence[onp.ToFloat],
    dist: str | _CanPPF = "norm",
    fit: Literal[True] = True,
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64 | Any]], _Tuple3[np.float64]]: ...
@overload  # fallback, sparams, fit=False
def probplot(
    x: onp.ToFloat | onp.ToFloatND,
    sparams: onp.ToFloat | Sequence[onp.ToFloat],
    dist: str | _CanPPF = "norm",
    *,
    fit: Literal[False],
    plot: _CanPlotText | ModuleType | None = None,
    rvalue: bool = False,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64 | Any]]: ...

#
def ppcc_max(
    x: onp.ToFloat | onp.ToFloatND,
    brack: _Tuple2[onp.ToFloat] | _Tuple3[onp.ToFloat] = (0.0, 1.0),
    dist: _RVC1 | _CanPPF = "tukeylambda",
) -> np.float64: ...

#
def ppcc_plot(
    x: onp.ToFloat | onp.ToFloatND,
    a: onp.ToFloat,
    b: onp.ToFloat,
    dist: _RVC1 | _CanPPF = "tukeylambda",
    plot: _CanPlotText | ModuleType | None = None,
    N: int = 80,
) -> _Tuple2[onp.ArrayND[np.float64]]: ...

# technically this also supports conplex data, but since boxcox is only for real data, we limit to real here as well
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ArrayND[npc.integer, _JustAnyShape],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64] | np.float64: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToArrayStrict1D[float, npc.integer],
    *,
    axis: int | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToArrayStrict2D[float, npc.integer],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToArrayND[float, npc.integer],
    *,
    axis: None,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToArrayND[float, npc.integer],
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[True],
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64]: ...
@overload
def boxcox_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ArrayND[FloatingT, _JustAnyShape],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[FloatingT] | FloatingT: ...
@overload
def boxcox_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayStrict1D[FloatingT, FloatingT],
    *,
    axis: int | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> FloatingT: ...
@overload
def boxcox_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayStrict2D[FloatingT, FloatingT],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[FloatingT]: ...
@overload
def boxcox_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayND[FloatingT, FloatingT],
    *,
    axis: None,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> FloatingT: ...
@overload
def boxcox_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayND[FloatingT, FloatingT],
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[True],
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[FloatingT]: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToFloatStrict1D,
    *,
    axis: int | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64 | Any: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToFloatND,
    *,
    axis: None,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64 | Any: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[True],
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64 | Any]: ...
@overload
def boxcox_llf(
    lmb: float | np.float64,
    data: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64 | Any] | Any: ...

# keep in sync with `boxcox_llf`
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ArrayND[npc.integer, _JustAnyShape],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64] | np.float64: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToArrayStrict1D[float, npc.integer],
    *,
    axis: int | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToArrayStrict2D[float, npc.integer],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToArrayND[float, npc.integer],
    *,
    axis: None,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToArrayND[float, npc.integer],
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[True],
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64]: ...
@overload
def yeojohnson_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ArrayND[FloatingT, _JustAnyShape],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[FloatingT] | FloatingT: ...
@overload
def yeojohnson_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayStrict1D[FloatingT, FloatingT],
    *,
    axis: int | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> FloatingT: ...
@overload
def yeojohnson_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayStrict2D[FloatingT, FloatingT],
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[FloatingT]: ...
@overload
def yeojohnson_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayND[FloatingT, FloatingT],
    *,
    axis: None,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> FloatingT: ...
@overload
def yeojohnson_llf[FloatingT: npc.floating](
    lmb: float | np.float64,
    data: onp.ToArrayND[FloatingT, FloatingT],
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[True],
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[FloatingT]: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToFloatStrict1D,
    *,
    axis: int | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64 | Any: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToFloatND,
    *,
    axis: None,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> np.float64 | Any: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[True],
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64 | Any]: ...
@overload
def yeojohnson_llf(
    lmb: float | np.float64,
    data: onp.ToFloatND,
    *,
    axis: int | tuple[int, ...] | None = 0,
    keepdims: Literal[False] = False,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64 | Any] | Any: ...

#
@overload
def boxcox(
    x: onp.ToFloat1D,
    lmbda: None = None,
    alpha: None = None,
    optimizer: _MinFun1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
) -> tuple[_Float1D, np.float64]: ...
@overload
def boxcox[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[np.float64 | npc.integer | np.bool, ShapeT],
    lmbda: onp.ToFloat,
    alpha: float | None = None,
    optimizer: _MinFun1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd ~f16|f32, lmbda=~f64
def boxcox[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[np.float32 | np.float16, ShapeT],
    lmbda: np.float64,
    alpha: float | None = None,
    optimizer: _MinFun1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload
def boxcox[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[np.float32 | np.float16, ShapeT],
    lmbda: onp.ToFloat,
    alpha: float | None = None,
    optimizer: _MinFun1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float32 | Any, ShapeT]: ...
@overload
def boxcox(  # the weird shape-type is a workaround for a bug in pyright's overlapping overload detection on numpy<2.1
    x: onp.ToFloatND,
    lmbda: onp.ToFloat,
    alpha: float | None = None,
    optimizer: _MinFun1D | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
) -> onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]]: ...
@overload
def boxcox(
    x: onp.ToFloat1D, lmbda: None, alpha: float, optimizer: _MinFun1D | None = None, *, nan_policy: NanPolicy = "propagate"
) -> tuple[_Float1D, np.float64, _Tuple2[float]]: ...
@overload
def boxcox(
    x: onp.ToFloat1D, lmbda: None = None, *, alpha: float, optimizer: _MinFun1D | None = None, nan_policy: NanPolicy = "propagate"
) -> tuple[_Float1D, np.float64, _Tuple2[float]]: ...

#
@overload  # +f64, lmbda=None
def yeojohnson(
    x: onp.ToFloat64_1D, lmbda: None = None, *, nan_policy: NanPolicy = "propagate"
) -> tuple[_Float1D, np.float64]: ...
@overload  # ~f80, lmbda=None
def yeojohnson(
    x: onp.ToJustLongDouble1D, lmbda: None = None, *, nan_policy: NanPolicy = "propagate"
) -> tuple[onp.Array1D[np.longdouble], np.longdouble]: ...
@overload  # 0d ~floating, lmbda=<given>
def yeojohnson[FloatingT: npc.floating](
    x: FloatingT, lmbda: onp.ToFloat, *, nan_policy: NanPolicy = "propagate"
) -> onp.Array0D[FloatingT]: ...
@overload  # 0d +f64, lmbda=<given>
def yeojohnson(x: float | npc.integer, lmbda: onp.ToFloat, *, nan_policy: NanPolicy = "propagate") -> onp.Array0D[np.float64]: ...
@overload  # Nd ~f16|f32, lmbda=~f64
def yeojohnson[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[np.float16 | np.float32, ShapeT], lmbda: np.float64, *, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd ~floating, lmbda=<given>
def yeojohnson[FloatingT: npc.floating, ShapeT: tuple[int, ...]](
    x: onp.ArrayND[FloatingT, ShapeT], lmbda: onp.ToFloat, *, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[FloatingT, ShapeT]: ...
@overload  # Nd +integer, lmbda=<given>
def yeojohnson[ShapeT: tuple[int, ...]](
    x: onp.ArrayND[npc.integer, ShapeT], lmbda: onp.ToFloat, *, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # ?d ~floating, lmbda=<given>
def yeojohnson[FloatingT: npc.floating](
    x: onp.ToArrayND[FloatingT, FloatingT], lmbda: onp.ToFloat, *, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[FloatingT, _WorkaroundForPyright]: ...
@overload  # ?d +f64, lmbda=<given>
def yeojohnson(
    x: onp.ToArrayND[float, npc.integer], lmbda: onp.ToFloat, *, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64, _WorkaroundForPyright]: ...

#
@overload
def boxcox_normmax(
    x: onp.ToFloat1D,
    brack: _Tuple2[float] | None = None,
    method: Literal["pearsonr", "mle"] = "pearsonr",
    optimizer: _MinFun1D | None = None,
    *,
    ymax: onp.ToFloat | _BigFloat = ...,
    nan_policy: NanPolicy = "propagate",
) -> np.float64: ...
@overload
def boxcox_normmax(
    x: onp.ToFloat1D,
    brack: _Tuple2[float] | None,
    method: Literal["all"],
    optimizer: _MinFun1D | None = None,
    *,
    ymax: onp.ToFloat | _BigFloat = ...,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...
@overload
def boxcox_normmax(
    x: onp.ToFloat1D,
    brack: _Tuple2[float] | None = None,
    *,
    method: Literal["all"],
    optimizer: _MinFun1D | None = None,
    ymax: onp.ToFloat | _BigFloat = ...,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64]: ...

#
@overload  # ?d +f64 (workaround)
def yeojohnson_normmax(
    x: onp.ArrayND[npc.floating64 | npc.floating32 | npc.floating16 | npc.integer, _JustAnyShape],
    brack: _Tuple2[onp.ToFloat] | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.float64] | np.float64: ...
@overload  # ?d ~f80 (workaround)
def yeojohnson_normmax(
    x: onp.ArrayND[npc.floating80, _JustAnyShape],
    brack: _Tuple2[onp.ToFloat] | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
) -> onp.Array1D[np.longdouble] | np.longdouble: ...
@overload  # +f64, 1d
def yeojohnson_normmax(
    x: onp.ToFloat64Strict1D, brack: _Tuple2[onp.ToFloat] | None = None, *, nan_policy: NanPolicy = "propagate"
) -> np.float64: ...
@overload  # ~f80, 1d
def yeojohnson_normmax(
    x: onp.ToJustLongDoubleStrict1D, brack: _Tuple2[onp.ToFloat] | None = None, *, nan_policy: NanPolicy = "propagate"
) -> np.longdouble: ...
@overload  # +f64, 2d
def yeojohnson_normmax(
    x: onp.ToFloat64Strict2D, brack: _Tuple2[onp.ToFloat] | None = None, *, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64]: ...
@overload  # ~f80, 2d
def yeojohnson_normmax(
    x: onp.ToJustLongDoubleStrict2D, brack: _Tuple2[onp.ToFloat] | None = None, *, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.longdouble]: ...
@overload  # +f64, ?d
def yeojohnson_normmax(
    x: onp.ToFloat64_ND, brack: _Tuple2[onp.ToFloat] | None = None, *, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.float64] | np.float64: ...
@overload  # ~f80, ?d
def yeojohnson_normmax(
    x: onp.ToJustLongDoubleND, brack: _Tuple2[onp.ToFloat] | None = None, *, nan_policy: NanPolicy = "propagate"
) -> onp.Array1D[np.longdouble] | np.longdouble: ...

#
def boxcox_normplot(
    x: onp.ToFloat1D, la: float, lb: float, plot: _CanPlotText | ModuleType | None = None, N: int = 80
) -> _Tuple2[onp.Array1D[np.float64]]: ...

#
def yeojohnson_normplot(
    x: onp.ToFloat1D, la: float, lb: float, plot: _CanPlotText | ModuleType | None = None, N: int = 80
) -> _Tuple2[onp.Array1D[np.float64]]: ...

#
@overload  # ?d  (workaround)
def anderson(
    x: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    dist: _RVCAnderson = "norm",
    *,
    method: _AndersonMethod = "interpolate",
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64 | Any]: ...
@overload  # 1d ~f64
def anderson(
    x: _AsF64_1D,
    dist: _RVCAnderson = "norm",
    *,
    method: _AndersonMethod = "interpolate",
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # 1d ~f32
def anderson(
    x: onp.ToJustFloat32Strict1D,
    dist: Literal["norm", "expon"] = "norm",
    *,
    method: Literal["interpolate"] = "interpolate",
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float32]: ...
@overload  # 1d ~f32, dist=<other>
def anderson(
    x: onp.ToJustFloat32Strict1D,
    dist: Literal["logistic", "extreme1", "gumbel", "gumbel_l", "gumbel_r", "weibull_min"],
    *,
    method: _AndersonMethod = "interpolate",
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # 1d ~f32, fallback
def anderson(
    x: onp.ToJustFloat32Strict1D,
    dist: _RVCAnderson = "norm",
    *,
    method: _AndersonMethod = "interpolate",
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64 | Any]: ...
@overload  # ~f64, axis=None
def anderson(
    x: _AsF64_ND,
    dist: _RVCAnderson = "norm",
    *,
    method: _AndersonMethod = "interpolate",
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # fallback
def anderson(
    x: onp.ToFloatND,
    dist: _RVCAnderson = "norm",
    *,
    method: _AndersonMethod = "interpolate",
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> SignificanceResult[onp.ArrayND[np.float64] | Any]: ...

#
@overload  # ?d  (workaround)
def anderson_ksamp(
    samples: (
        onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape]
        | Sequence[onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape]]
    ),
    *,
    variant: _AndersonVariant = "midrank",
    method: PermutationMethod | None = None,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64 | Any]: ...
@overload  # 2d ~f64
def anderson_ksamp(
    samples: _AsF64_2D,
    *,
    variant: _AndersonVariant = "midrank",
    method: PermutationMethod | None = None,
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # 2d ~f32
def anderson_ksamp(
    samples: onp.ToJustFloat32Strict2D,
    *,
    variant: _AndersonVariant = "midrank",
    method: PermutationMethod | None = None,
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float32]: ...
@overload  # ~f64, axis=None
def anderson_ksamp(
    samples: _AsF64_ND,
    *,
    variant: _AndersonVariant = "midrank",
    method: PermutationMethod | None = None,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # fallback
def anderson_ksamp(
    samples: onp.ToFloatND,
    *,
    variant: _AndersonVariant = "midrank",
    method: PermutationMethod | None = None,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> SignificanceResult[onp.ArrayND[np.float64] | Any]: ...

#
@overload  # T:f32|f64, axis=None (default)
def shapiro[FloatT: np.float32 | np.float64](
    x: onp.ArrayND[FloatT], *, axis: None = None, nan_policy: NanPolicy = "propagate", keepdims: Literal[False] = False
) -> ShapiroResult[FloatT]: ...
@overload  # T:f32|f64, keepdims=True
def shapiro[FloatT: np.float32 | np.float64](
    x: onp.ArrayND[FloatT],
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> ShapiroResult[onp.ArrayND[FloatT]]: ...
@overload  # ~f64, axis=None (default)
def shapiro(
    x: _AsF64_ND, *, axis: None = None, nan_policy: NanPolicy = "propagate", keepdims: Literal[False] = False
) -> ShapiroResult[np.float64]: ...
@overload  # ~f64, keepdims=True
def shapiro(
    x: _AsF64_ND,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> ShapiroResult[onp.ArrayND[np.float64]]: ...
@overload  # fallback
def shapiro(
    x: onp.ToFloatND,
    *,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ShapiroResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...

#
@overload  # ?d ~f64, ?d|1d ~f64  (workaround)
def ansari(
    x: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    y: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float64 | Any]: ...
@overload  # ?d|1d ~f64, ?d ~f64  (workaround)
def ansari(
    x: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    y: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32  (workaround)
def ansari(
    x: onp.ArrayND[np.float32, _JustAnyShape],
    y: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float32 | Any]: ...
@overload  # ?d|1d ~f32, ?d ~f32  (workaround)
def ansari(
    x: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    y: onp.ArrayND[np.float32, _JustAnyShape],
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float32 | Any]: ...
@overload  # ~f64, axis=None
def ansari(
    x: _AsF64 | _AsF64_ND,
    y: _AsF64 | _AsF64_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: None,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float64]: ...
@overload  # ~f64, keepdims=True
def ansari(
    x: _AsF64 | _AsF64_ND,
    y: _AsF64 | _AsF64_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> AnsariResult[onp.ArrayND[np.float64]]: ...
@overload  # 1d ~f64
def ansari(
    x: _AsF64_1D,
    y: _AsF64_1D,
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float64]: ...
@overload  # ~f32, axis=None
def ansari(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: None,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float32]: ...
@overload  # ~f32, keepdims=True
def ansari(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> AnsariResult[onp.ArrayND[np.float32]]: ...
@overload  # 1d ~f32
def ansari(
    x: onp.ToJustFloat32Strict1D,
    y: onp.ToJustFloat32Strict1D,
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> AnsariResult[np.float32]: ...
@overload  # fallback
def ansari(
    x: onp.ToFloat | onp.ToFloatND,
    y: onp.ToFloat | onp.ToFloatND,
    alternative: Alternative = "two-sided",
    *,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    method: _AnsariMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> AnsariResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...

#
@overload  # ?d ~f64, ?d|1d ~f64  (workaround)
def bartlett(
    sample1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    sample2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    /,
    *samples: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> BartlettResult[np.float64 | Any]: ...
@overload  # ?d|1d ~f64, ?d ~f64  (workaround)
def bartlett(
    sample1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    sample2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    /,
    *samples: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> BartlettResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32  (workaround)
def bartlett(
    sample1: onp.ArrayND[np.float32, _JustAnyShape],
    sample2: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    /,
    *samples: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> BartlettResult[np.float32 | Any]: ...
@overload  # ?d|1d ~f32, ?d ~f32  (workaround)
def bartlett(
    sample1: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    sample2: onp.ArrayND[np.float32, _JustAnyShape],
    /,
    *samples: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> BartlettResult[np.float32 | Any]: ...
@overload  # ~f64, axis=None
def bartlett(
    *samples: _AsF64_ND, axis: None, nan_policy: NanPolicy = "propagate", keepdims: Literal[False] = False
) -> BartlettResult[np.float64]: ...
@overload  # ~f64, keepdims=True
def bartlett(
    *samples: _AsF64_ND,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> BartlettResult[onp.ArrayND[np.float64]]: ...
@overload  # 1d ~f64
def bartlett(
    *samples: _AsF64_1D, axis: SupportsIndex = 0, nan_policy: NanPolicy = "propagate", keepdims: Literal[False] = False
) -> BartlettResult[np.float64]: ...
@overload  # ~f32, axis=None
def bartlett(
    *samples: onp.ToJustFloat32_ND, axis: None, nan_policy: NanPolicy = "propagate", keepdims: Literal[False] = False
) -> BartlettResult[np.float32]: ...
@overload  # ~f32, keepdims=True
def bartlett(
    *samples: onp.ToJustFloat32_ND,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> BartlettResult[onp.ArrayND[np.float32]]: ...
@overload  # 1d ~f32
def bartlett(
    *samples: onp.ToJustFloat32Strict1D,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> BartlettResult[np.float32]: ...
@overload  # fallback
def bartlett(
    *samples: onp.ToFloatND,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> BartlettResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...

#
@overload  # ?d ~f64, ?d|1d ~f64  (workaround)
def levene(
    sample1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    sample2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    /,
    *samples: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float64 | Any]: ...
@overload  # ?d|1d ~f64, ?d ~f64  (workaround)
def levene(
    sample1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    sample2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    /,
    *samples: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32  (workaround)
def levene(
    sample1: onp.ArrayND[np.float32, _JustAnyShape],
    sample2: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    /,
    *samples: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float32 | Any]: ...
@overload  # ?d|1d ~f32, ?d ~f32  (workaround)
def levene(
    sample1: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    sample2: onp.ArrayND[np.float32, _JustAnyShape],
    /,
    *samples: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float32 | Any]: ...
@overload  # ~f64, axis=None
def levene(
    *samples: _AsF64_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float64]: ...
@overload  # ~f64, keepdims=True
def levene(
    *samples: _AsF64_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> LeveneResult[onp.ArrayND[np.float64]]: ...
@overload  # 1d ~f64
def levene(
    *samples: _AsF64_1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float64]: ...
@overload  # ~f32, axis=None
def levene(
    *samples: onp.ToJustFloat32_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float32]: ...
@overload  # ~f32, keepdims=True
def levene(
    *samples: onp.ToJustFloat32_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> LeveneResult[onp.ArrayND[np.float32]]: ...
@overload  # 1d ~f32
def levene(
    *samples: onp.ToJustFloat32Strict1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> LeveneResult[np.float32]: ...
@overload  # fallback
def levene(
    *samples: onp.ToFloatND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> LeveneResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...

#
@overload  # ?d ~f64, ?d|1d ~f64  (workaround)
def fligner(
    sample1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    sample2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    /,
    *samples: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float64 | Any]: ...
@overload  # ?d|1d ~f64, ?d ~f64  (workaround)
def fligner(
    sample1: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    sample2: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    /,
    *samples: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32  (workaround)
def fligner(
    sample1: onp.ArrayND[np.float32, _JustAnyShape],
    sample2: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    /,
    *samples: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float32 | Any]: ...
@overload  # ?d|1d ~f32, ?d ~f32  (workaround)
def fligner(
    sample1: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    sample2: onp.ArrayND[np.float32, _JustAnyShape],
    /,
    *samples: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float32 | Any]: ...
@overload  # ~f64, axis=None
def fligner(
    *samples: _AsF64_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float64]: ...
@overload  # ~f64, keepdims=True
def fligner(
    *samples: _AsF64_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> FlignerResult[onp.ArrayND[np.float64]]: ...
@overload  # 1d ~f64
def fligner(
    *samples: _AsF64_1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float64]: ...
@overload  # ~f32, axis=None
def fligner(
    *samples: onp.ToJustFloat32_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float32]: ...
@overload  # ~f32, keepdims=True
def fligner(
    *samples: onp.ToJustFloat32_ND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> FlignerResult[onp.ArrayND[np.float32]]: ...
@overload  # 1d ~f32
def fligner(
    *samples: onp.ToJustFloat32Strict1D,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FlignerResult[np.float32]: ...
@overload  # fallback
def fligner(
    *samples: onp.ToFloatND,
    center: _CenterMethod = "median",
    proportiontocut: onp.ToFloat = 0.05,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> FlignerResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...

#
@overload  # ?d ~f64, ?d|1d ~f64  (workaround)
def mood(
    x: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    y: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    axis: SupportsIndex = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64 | Any]: ...
@overload  # ?d|1d ~f64, ?d ~f64  (workaround)
def mood(
    x: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape] | _AsF64_1D,
    y: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    axis: SupportsIndex = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32  (workaround)
def mood(
    x: onp.ArrayND[np.float32, _JustAnyShape],
    y: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    axis: SupportsIndex = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float32 | Any]: ...
@overload  # ?d|1d ~f32, ?d ~f32  (workaround)
def mood(
    x: onp.ArrayND[np.float32, _JustAnyShape] | onp.ToJustFloat32Strict1D,
    y: onp.ArrayND[np.float32, _JustAnyShape],
    axis: SupportsIndex = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float32 | Any]: ...
@overload  # ~f64, axis=None
def mood(
    x: _AsF64 | _AsF64_ND,
    y: _AsF64 | _AsF64_ND,
    axis: None,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # ~f64, keepdims=True
def mood(
    x: _AsF64 | _AsF64_ND,
    y: _AsF64 | _AsF64_ND,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> SignificanceResult[onp.ArrayND[np.float64]]: ...
@overload  # 1d ~f64
def mood(
    x: _AsF64_1D,
    y: _AsF64_1D,
    axis: SupportsIndex = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float64]: ...
@overload  # ~f32, axis=None
def mood(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    axis: None,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float32]: ...
@overload  # ~f32, keepdims=True
def mood(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> SignificanceResult[onp.ArrayND[np.float32]]: ...
@overload  # 1d ~f32
def mood(
    x: onp.ToJustFloat32Strict1D,
    y: onp.ToJustFloat32Strict1D,
    axis: SupportsIndex = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> SignificanceResult[np.float32]: ...
@overload  # fallback
def mood(
    x: onp.ToFloat | onp.ToFloatND,
    y: onp.ToFloat | onp.ToFloatND,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    alternative: Alternative = "two-sided",
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> SignificanceResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...

#
@overload  # ?d ~f64  (workaround)
def wilcoxon(
    x: onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape],
    y: _AsF64 | _AsF64_ND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[np.float64 | Any]: ...
@overload  # ?d ~f32  (workaround)
def wilcoxon(
    x: onp.ArrayND[np.float32, _JustAnyShape],
    y: onp.ToJustFloat32_ND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[np.float32 | Any]: ...
@overload  # ?d ~f64, axis=None
def wilcoxon(
    x: _AsF64 | _AsF64_ND,
    y: _AsF64 | _AsF64_ND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[np.float64]: ...
@overload  # ?d ~f64, keepdims=True
def wilcoxon(
    x: _AsF64 | _AsF64_ND,
    y: _AsF64 | _AsF64_ND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> WilcoxonResult[onp.ArrayND[np.float64]]: ...
@overload  # 1d ~f64
def wilcoxon(
    x: _AsF64_1D,
    y: _AsF64_1D | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[np.float64]: ...
@overload  # 2d ~f64
def wilcoxon(
    x: _AsF64_2D,
    y: _AsF64_2D | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[onp.Array1D[np.float64]]: ...
@overload  # ?d ~f32, axis=None
def wilcoxon(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[np.float32]: ...
@overload  # ?d ~f32, keepdims=True
def wilcoxon(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> WilcoxonResult[onp.ArrayND[np.float32]]: ...
@overload  # 1d ~f32
def wilcoxon(
    x: onp.ToJustFloat32Strict1D,
    y: onp.ToJustFloat32Strict1D | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[np.float32]: ...
@overload  # 2d ~f32
def wilcoxon(
    x: onp.ToJustFloat32Strict2D,
    y: onp.ToJustFloat32Strict2D | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[onp.Array1D[np.float32]]: ...
@overload  # ?d
def wilcoxon(
    x: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape],
    y: onp.ToFloat | onp.ToFloatND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> WilcoxonResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...
@overload  # fallback
def wilcoxon(
    x: onp.ToFloat | onp.ToFloatND,
    y: onp.ToFloat | onp.ToFloatND | None = None,
    zero_method: _ZeroMethod = "wilcox",
    correction: bool = False,
    alternative: Alternative = "two-sided",
    method: _WilcoxonMethod = "auto",
    *,
    axis: SupportsIndex | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> WilcoxonResult[np.float64 | onp.ArrayND[np.float64] | Any]: ...

#
def wilcoxon_result_object(
    statistic: np.float64, pvalue: np.float64, zstatistic: np.float64 | None = None
) -> WilcoxonResult: ...  # undocumented
def wilcoxon_result_unpacker(res: WilcoxonResult, _: int) -> _Tuple2[np.float64] | _Tuple3[np.float64]: ...  # undocumented
def wilcoxon_outputs(kwds: dict[str, str]) -> Literal[2, 3]: ...  # undocumented

#
@overload  # ~f64
def median_test(
    *samples: _AsF64_ND,
    ties: Literal["below", "above", "ignore"] = "below",
    correction: bool = True,
    lambda_: onp.ToFloat | str = 1,
    nan_policy: NanPolicy = "propagate",
) -> MedianTestResult[np.float64]: ...
@overload  # ~f32
def median_test(
    *samples: onp.ToJustFloat32_ND,
    ties: Literal["below", "above", "ignore"] = "below",
    correction: bool = True,
    lambda_: onp.ToFloat | str = 1,
    nan_policy: NanPolicy = "propagate",
) -> MedianTestResult[np.float32]: ...
@overload  # fallback
def median_test(
    *samples: onp.ToFloatND,
    ties: Literal["below", "above", "ignore"] = "below",
    correction: bool = True,
    lambda_: onp.ToFloat | str = 1,
    nan_policy: NanPolicy = "propagate",
) -> MedianTestResult[np.float64 | Any]: ...

#
@overload  # T:f32|f64, axis=None (default)
def circmean[FloatT: np.float32 | np.float64](
    samples: onp.ArrayND[FloatT],
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def circmean[FloatT: np.float32 | np.float64](
    samples: onp.ArrayND[FloatT],
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def circmean(
    samples: _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def circmean(
    samples: _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def circmean(
    samples: onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> np.float64 | onp.ArrayND[np.float64] | Any: ...

#
@overload  # T:f32|f64, axis=None (default)
def circvar[FloatT: np.float32 | np.float64](
    samples: onp.ArrayND[FloatT],
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def circvar[FloatT: np.float32 | np.float64](
    samples: onp.ArrayND[FloatT],
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def circvar(
    samples: _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def circvar(
    samples: _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def circvar(
    samples: onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> np.float64 | onp.ArrayND[np.float64] | Any: ...

#
@overload  # T:f32|f64, axis=None (default)
def circstd[FloatT: np.float32 | np.float64](
    samples: onp.ArrayND[FloatT],
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def circstd[FloatT: np.float32 | np.float64](
    samples: onp.ArrayND[FloatT],
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def circstd(
    samples: _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def circstd(
    samples: _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def circstd(
    samples: onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: bool = False,
) -> np.float64 | onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.ArrayND[ScalarT, _JustAnyShape], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[ScalarT], ScalarT | onp.ArrayND[ScalarT]]: ...
@overload  # ?d +integer
def directional_stats(
    samples: onp.ArrayND[npc.integer | np.bool, _JustAnyShape], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...
@overload  # ?d ~c128
def directional_stats(
    samples: onp.ArrayND[npc.complexfloating128, _JustAnyShape], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.complex128], np.float64 | onp.ArrayND[np.float64]]: ...
@overload  # ?d ~c64
def directional_stats(
    samples: onp.ArrayND[npc.complexfloating64, _JustAnyShape], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.complex64], np.float32 | onp.ArrayND[np.float32]]: ...
@overload  # ?d ~c160
def directional_stats(
    samples: onp.ArrayND[npc.complexfloating160, _JustAnyShape], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.clongdouble], np.longdouble | onp.ArrayND[np.longdouble]]: ...
@overload  # 2d +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.Array2D[ScalarT], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[ScalarT], ScalarT]: ...
@overload  # 2d +integer | +float
def directional_stats(
    samples: onp.ToArrayStrict2D[float, npc.integer | np.bool], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.float64], np.float64]: ...
@overload  # 2d ~c128
def directional_stats(
    samples: onp.ToJustComplex128Strict2D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.complex128], np.float64]: ...
@overload  # 2d ~c64
def directional_stats(
    samples: onp.ToJustComplex64Strict2D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.complex64], np.float32]: ...
@overload  # 2d ~c160
def directional_stats(
    samples: onp.ToJustCLongDoubleStrict2D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.clongdouble], np.longdouble]: ...
@overload  # 3d +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.Array3D[ScalarT], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[ScalarT], onp.Array1D[ScalarT]]: ...
@overload  # 3d +integer | +float
def directional_stats(
    samples: onp.ToArrayStrict3D[float, npc.integer | np.bool], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.float64], onp.Array1D[np.float64]]: ...
@overload  # 3d ~c128
def directional_stats(
    samples: onp.ToJustComplex128Strict3D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.complex128], onp.Array1D[np.float64]]: ...
@overload  # 3d ~c64
def directional_stats(
    samples: onp.ToJustComplex64Strict3D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.complex64], onp.Array1D[np.float32]]: ...
@overload  # 3d ~c160
def directional_stats(
    samples: onp.ToJustCLongDoubleStrict3D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.clongdouble], onp.Array1D[np.longdouble]]: ...
@overload  # Nd +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.ArrayND[ScalarT], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[ScalarT], ScalarT | onp.ArrayND[ScalarT]]: ...
@overload  # Nd +integer | +float
def directional_stats(
    samples: onp.ToArrayND[float, npc.integer | np.bool], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...
@overload  # Nd ~c128
def directional_stats(
    samples: onp.ToJustComplex128_ND, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.complex128], np.float64 | onp.ArrayND[np.float64]]: ...
@overload  # Nd ~c64
def directional_stats(
    samples: onp.ToJustComplex64_ND, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.complex64], np.float32 | onp.ArrayND[np.float32]]: ...
@overload  # Nd ~c160
def directional_stats(
    samples: onp.ToJustCLongDoubleND, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.clongdouble], np.longdouble | onp.ArrayND[np.longdouble]]: ...

#
@overload  # 0d
def false_discovery_control(
    ps: onp.ToFloat, *, axis: SupportsIndex | None = 0, method: Literal["bh", "by"] = "bh"
) -> np.float64: ...
@overload  # T:f32|f64
def false_discovery_control[FloatT: np.float32 | np.float64](
    ps: onp.ArrayND[FloatT], *, axis: SupportsIndex | None = 0, method: Literal["bh", "by"] = "bh"
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64
def false_discovery_control(
    ps: _AsF64_ND, *, axis: SupportsIndex | None = 0, method: Literal["bh", "by"] = "bh"
) -> onp.ArrayND[np.float64]: ...
@overload  # fallback
def false_discovery_control(
    ps: onp.ToFloatND, *, axis: SupportsIndex | None = 0, method: Literal["bh", "by"] = "bh"
) -> onp.ArrayND[np.float64] | Any: ...
