from collections.abc import Callable, Mapping
from typing import Any, Concatenate, Final, Generic, Literal, NamedTuple, Protocol, Self, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
from matplotlib.axes import Axes as _Axes

from ._distn_infrastructure import rv_continuous, rv_continuous_frozen, rv_discrete
from scipy.optimize import OptimizeResult

###

type _Params = Mapping[str, onp.ToFloat]
type _Bounds = Mapping[str, onp.ToFloat1D] | onp.ToFloat2D

type _GOFStatName = Literal["ad", "ks", "cvm", "filliben"]
type _FitMethod = Literal["mle", "mse"]
type _PlotType = Literal["hist", "qq", "pp", "cdf"]

# TODO(jorenham): make more specific
type _Optimizer = (
    Callable[Concatenate[Callable[..., Any], ...], OptimizeResult]
    | Callable[[Callable[..., Any]], OptimizeResult]  # workaround for https://github.com/python/mypy/issues/22723
)

@type_check_only
class _PXF1n(Protocol):
    @overload
    def __call__(self, x: onp.ToFloat, arg0: onp.ToFloat, /, *args: onp.ToFloat) -> np.float64: ...
    @overload
    def __call__(self, x: onp.ToFloatND, arg0: onp.ToFloat, /, *args: onp.ToFloat) -> onp.ArrayND[np.float64]: ...

@type_check_only
class _PXF2n(Protocol):
    @overload
    def __call__(self, x: onp.ToFloat, arg0: onp.ToFloat, arg1: onp.ToFloat, /, *args: onp.ToFloat) -> np.float64: ...
    @overload
    def __call__(
        self, x: onp.ToFloatND, arg0: onp.ToFloat, arg1: onp.ToFloat, /, *args: onp.ToFloat
    ) -> onp.ArrayND[np.float64]: ...

@type_check_only
class _GOFStatFunc(Protocol):
    def __call__(
        self, dist: rv_continuous_frozen, data: onp.ArrayND[np.float64], /, *, axis: int
    ) -> onp.ToFloat | onp.ToFloatND: ...

# tuple of at least size 1
@type_check_only
class _FitParams(tuple[np.float64, *tuple[np.float64, ...]]):
    loc: Final[np.float64]
    _fields: Final[tuple[str, ...]]

    def __getattr__(self, name: str, /) -> np.float64: ...
    def _asdict(self, /) -> dict[str, np.float64]: ...
    def _replace(self, /, **kwds: onp.ToFloat) -> Self: ...

_PXFT_co = TypeVar("_PXFT_co", bound=Callable[Concatenate[onp.ToFloat, ...], np.float64], default=_PXF1n | _PXF2n, covariant=True)

###

class FitResult(Generic[_PXFT_co]):
    pxf: _PXFT_co
    params: _FitParams
    success: bool | None
    message: str | None
    discrete: bool

    @overload
    def __init__(
        self: FitResult[_PXF1n], /, dist: rv_discrete, data: onp.ToFloatND, discrete: bool, res: OptimizeResult
    ) -> None: ...
    @overload
    def __init__(
        self: FitResult[_PXF2n], /, dist: rv_continuous, data: onp.ToFloatND, discrete: bool, res: OptimizeResult
    ) -> None: ...

    #
    def nllf(self, /, params: tuple[onp.ToFloat, ...] | None = None, data: onp.ToFloatND | None = None) -> np.float64: ...
    def plot(self, /, ax: _Axes | None = None, *, plot_type: _PlotType = "hist") -> _Axes: ...

class GoodnessOfFitResult(NamedTuple):
    fit_result: FitResult[_PXF2n]  # always continuous
    statistic: np.float64 | Any
    pvalue: np.float64
    null_distribution: onp.Array1D[np.float64]

@overload
def fit(
    dist: rv_discrete,
    data: onp.ToFloat1D,
    bounds: _Bounds | None = None,
    *,
    guess: _Params | onp.ToFloat1D | None = None,
    method: _FitMethod = "mle",
    optimizer: _Optimizer | None = None,
) -> FitResult[_PXF1n]: ...
@overload
def fit(
    dist: rv_continuous,
    data: onp.ToFloat1D,
    bounds: _Bounds | None = None,
    *,
    guess: _Params | onp.ToFloat1D | None = None,
    method: _FitMethod = "mle",
    optimizer: _Optimizer | None = None,
) -> FitResult[_PXF2n]: ...

#
def goodness_of_fit(
    dist: rv_continuous,
    data: onp.ToFloat1D,
    *,
    known_params: _Params | None = None,
    fit_params: _Params | None = None,
    guessed_params: _Params | None = None,
    statistic: _GOFStatName | _GOFStatFunc = "ad",
    n_mc_samples: onp.ToJustInt = 9_999,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> GoodnessOfFitResult: ...
