from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, Literal, Never, Protocol, TypeVar, overload, type_check_only
from typing_extensions import deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from numpy._globals import _NoValueType

from ._common import ConfidenceInterval
from ._typing import Alternative
from scipy._typing import XPArray

__all__ = ["bootstrap", "monte_carlo_test", "permutation_test"]

###

type _BootstrapMethod = Literal["percentile", "basic", "bca", "BCa"]
type _PermutationType = Literal["independent", "samples", "pairings"]

type _Statistic = Callable[..., onp.ToFloat | onp.ToFloatND]
type _XPCallable = Callable[..., XPArray]
type _PowerRVS = Callable[..., npc.floating | npc.integer | onp.ArrayND[npc.floating | npc.integer] | XPArray]

type _JustAnyShape = tuple[Never, Never, Never, Never]
type _ToFloatArray2ND = onp.ArrayND[npc.floating | npc.integer | np.bool, tuple[int, int, *tuple[Any, ...]]]

_FloatNDT = TypeVar("_FloatNDT", bound=float | npc.floating | onp.ArrayND[npc.floating] | XPArray, default=Any)
_DistT = TypeVar("_DistT", bound=onp.ArrayND[npc.floating] | XPArray, default=onp.ArrayND[np.float64])

@type_check_only
class _RVSCallable(Protocol):
    def __call__(self, /, *, size: tuple[int, ...]) -> onp.ToFloat | onp.ToFloatND: ...

@type_check_only
class _HasPValue(Protocol):
    @property
    def pvalue(self, /) -> onp.ToFloat | onp.ToFloatND | XPArray: ...

###

@dataclass
class PowerResult(Generic[_FloatNDT]):
    power: _FloatNDT
    pvalues: _FloatNDT

@dataclass
class BootstrapResult(Generic[_FloatNDT, _DistT]):
    confidence_interval: ConfidenceInterval[_FloatNDT]
    bootstrap_distribution: _DistT
    standard_error: _FloatNDT

@dataclass
class PermutationTestResult(Generic[_FloatNDT, _DistT]):
    statistic: _FloatNDT
    pvalue: _FloatNDT
    null_distribution: _DistT

# . Updated the class to use two generics.
@dataclass
class MonteCarloTestResult(Generic[_FloatNDT, _DistT]):
    statistic: _FloatNDT
    pvalue: _FloatNDT
    null_distribution: _DistT

@dataclass
class ResamplingMethod:
    n_resamples: int = 9_999
    batch: int | None = None

@dataclass
class MonteCarloMethod(ResamplingMethod):
    rvs: _RVSCallable | Sequence[_RVSCallable] | None = None
    rng: onp.random.ToRNG | None = None

    def __init__(
        self,
        /,
        n_resamples: int = 9_999,
        batch: int | None = None,
        rvs: _RVSCallable | Sequence[_RVSCallable] | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> None: ...

@dataclass
class PermutationMethod(ResamplingMethod):
    # this is a workaround for the horrible way in which `rng` is declared at runtime
    __match_args__: ClassVar[tuple[str, ...]] = "n_resamples", "batch", "rng"  # pyright:ignore[reportIncompatibleVariableOverride] # pyrefly:ignore[bad-override] # ty:ignore[incompatible-attribute-override]

    @property
    def rng(self, /) -> onp.random.ToRNG | None: ...
    #
    @property
    @deprecated("The `random_state` attribute is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
    def random_state(self, /) -> onp.random.ToRNG | None: ...
    @random_state.setter
    @deprecated("The `random_state` attribute is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
    def random_state(self, rng: onp.random.ToRNG | None, /) -> None: ...
    #
    @overload
    def __init__(
        self, /, n_resamples: float = 9_999, batch: int | None = None, *, rng: onp.random.ToRNG | _NoValueType | None = ...
    ) -> None: ...
    @overload
    @deprecated("The `random_state` argument is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
    def __init__(
        self, /, n_resamples: float = 9_999, batch: int | None = None, random_state: onp.random.ToRNG | _NoValueType | None = ...
    ) -> None: ...

@dataclass(match_args=False)
class BootstrapMethod(ResamplingMethod):
    # this is a workaround for the horrible way in which `rng` is declared at runtime
    __match_args__: ClassVar[tuple[str, ...]] = "n_resamples", "batch", "rng", "method"  # pyright:ignore[reportIncompatibleVariableOverride] # pyrefly:ignore[bad-override] # ty:ignore[incompatible-attribute-override]

    method: _BootstrapMethod = "BCa"

    @property
    def rng(self, /) -> onp.random.ToRNG | None: ...
    #
    @property
    @deprecated("The `random_state` attribute is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
    def random_state(self, /) -> onp.random.ToRNG | None: ...
    @random_state.setter
    @deprecated("The `random_state` attribute is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
    def random_state(self, rng: onp.random.ToRNG | None, /) -> None: ...
    #
    @overload
    def __init__(
        self,
        /,
        n_resamples: int = 9_999,
        batch: int | None = None,
        *,
        method: _BootstrapMethod = "BCa",
        rng: onp.random.ToRNG | _NoValueType | None = ...,
    ) -> None: ...
    @overload
    @deprecated("The `random_state` argument is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
    def __init__(
        self,
        /,
        n_resamples: int = 9_999,
        batch: int | None = None,
        random_state: onp.random.ToRNG | _NoValueType | None = ...,
        method: _BootstrapMethod = "BCa",
    ) -> None: ...

#
@overload  # array API
def power[ArrayT: XPArray](
    test: Callable[..., XPArray | _HasPValue],
    rvs: _XPCallable | Sequence[_XPCallable],
    n_observations: ArrayT,
    *,
    significance: onp.ToFloat | XPArray = 0.01,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 10_000,
    batch: onp.ToInt | None = None,
    kwargs: Mapping[str, object] | None = None,
) -> PowerResult[ArrayT]: ...
@overload
def power(
    test: Callable[..., onp.ToFloat | onp.ToFloatND | XPArray | _HasPValue],
    rvs: _PowerRVS | Sequence[_PowerRVS],
    n_observations: onp.ToJustInt | onp.ToJustInt1D | onp.ToJustInt2D,
    *,
    significance: onp.ToFloat | onp.ToFloatND = 0.01,
    kwargs: Mapping[str, object] | None = None,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 10_000,
    batch: onp.ToInt | None = None,
) -> PowerResult[onp.ArrayND[np.float64] | Any]: ...  # undocumented

###

# NOTE: `?d` input can be 1d (0d result), but `Nd` input is mostly >3d (>0d result)
@overload  # array API
def bootstrap[ArrayT: XPArray](
    data: Sequence[ArrayT],
    statistic: _XPCallable,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: int = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[ArrayT, ArrayT]: ...
@overload  # ?d +f64
def bootstrap(
    data: Sequence[onp.ArrayND[npc.integer, _JustAnyShape]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: int = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[np.float64 | Any, onp.ArrayND[np.float64]]: ...
@overload  # ?d floating
def bootstrap[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ArrayND[FloatT, _JustAnyShape]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: int = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[FloatT | Any, onp.ArrayND[FloatT]]: ...
@overload  # 1d +f64
def bootstrap(
    data: Sequence[onp.ToArrayStrict1D[float, npc.integer]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: Literal[0, -1] = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[np.float64, onp.Array1D[np.float64]]: ...
@overload  # 1d floating
def bootstrap[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayStrict1D[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: Literal[0, -1] = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[FloatT, onp.Array1D[FloatT]]: ...
@overload  # 2d +f64
def bootstrap(
    data: Sequence[onp.ToArrayStrict2D[float, npc.integer]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: Literal[0, 1, -1, -2] = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[onp.Array1D[np.float64], onp.Array2D[np.float64]]: ...
@overload  # 2d floating
def bootstrap[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayStrict2D[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: Literal[0, 1, -1, -2] = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[onp.Array1D[FloatT], onp.Array2D[FloatT]]: ...
@overload  # 3d +f64
def bootstrap(
    data: Sequence[onp.ToArrayStrict3D[float, npc.integer]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: Literal[0, 1, 2, -1, -2, -3] = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[onp.Array2D[np.float64], onp.Array3D[np.float64]]: ...
@overload  # 3d floating
def bootstrap[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayStrict3D[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: Literal[0, 1, 2, -1, -2, -3] = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[onp.Array2D[FloatT], onp.Array3D[FloatT]]: ...
@overload  # Nd +f64
def bootstrap(
    data: Sequence[onp.ToArrayND[float, npc.integer]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: int = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]]: ...
@overload  # Nd floating
def bootstrap[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayND[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: int = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[onp.ArrayND[FloatT] | Any, onp.ArrayND[FloatT]]: ...
@overload  # fallback
def bootstrap(
    data: Sequence[onp.ToFloatND] | _ToFloatArray2ND,
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: int = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    rng: onp.random.ToRNG | None = None,
) -> BootstrapResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]]: ...
@overload  # random_state=<given>
@deprecated("The `random_state` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def bootstrap(
    data: Sequence[onp.ToFloatND],
    statistic: _Statistic,
    *,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    vectorized: bool | None = None,
    paired: bool = False,
    axis: int = 0,
    confidence_level: float = 0.95,
    alternative: Alternative = "two-sided",
    method: _BootstrapMethod = "BCa",
    bootstrap_result: BootstrapResult[Any, Any] | None = None,
    random_state: onp.random.ToRNG | None,
) -> BootstrapResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]]: ...

# NOTE: `?d` input can be 1d (0d result), but `Nd` input is mostly >3d (>0d result)
@overload  # array API
def permutation_test[ArrayT: XPArray](
    data: Sequence[ArrayT],
    statistic: _XPCallable,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[ArrayT, ArrayT]: ...
@overload  # ?d +f64
def permutation_test(
    data: Sequence[onp.ArrayND[npc.integer, _JustAnyShape]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[np.float64 | Any, onp.ArrayND[np.float64]]: ...
@overload  # ?d floating
def permutation_test[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ArrayND[FloatT, _JustAnyShape]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[FloatT | Any, onp.ArrayND[FloatT]]: ...
@overload  # 1d +f64
def permutation_test(
    data: Sequence[onp.ToArrayStrict1D[float, npc.integer]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, -1] = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[np.float64, onp.Array1D[np.float64]]: ...
@overload  # 1d floating
def permutation_test[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayStrict1D[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, -1] = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[FloatT, onp.Array1D[FloatT]]: ...
@overload  # 2d +f64
def permutation_test(
    data: Sequence[onp.ToArrayStrict2D[float, npc.integer]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, -1, -2] = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]]: ...
@overload  # 2d floating
def permutation_test[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayStrict2D[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, -1, -2] = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[onp.Array1D[FloatT], onp.Array2D[FloatT]]: ...
@overload  # 3d +f64
def permutation_test(
    data: Sequence[onp.ToArrayStrict3D[float, npc.integer]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, 2, -1, -2, -3] = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]]: ...
@overload  # 3d floating
def permutation_test[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayStrict3D[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, 2, -1, -2, -3] = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[onp.Array2D[FloatT], onp.Array3D[FloatT]]: ...
@overload  # Nd +f64
def permutation_test(
    data: Sequence[onp.ToArrayND[float, npc.integer]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]]: ...
@overload  # Nd floating
def permutation_test[FloatT: (np.float64, np.float32, np.float16)](
    data: Sequence[onp.ToArrayND[FloatT, FloatT]],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[onp.ArrayND[FloatT] | Any, onp.ArrayND[FloatT]]: ...
@overload  # fallback
def permutation_test(
    data: Sequence[onp.ToFloatND] | _ToFloatArray2ND,
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
    rng: onp.random.ToRNG | None = None,
) -> PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]]: ...
@overload  # random_state=<given>
@deprecated("The `random_state` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def permutation_test(
    data: Sequence[onp.ToFloatND],
    statistic: _Statistic,
    *,
    permutation_type: _PermutationType = "independent",
    vectorized: bool | None = None,
    n_resamples: onp.ToFloat = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
    random_state: onp.random.ToRNG | None,
) -> PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]]: ...

# NOTE: `?d` input can be 1d (0d result), but `Nd` input is mostly >3d (>0d result)
@overload  # array API
def monte_carlo_test[ArrayT: XPArray](
    data: ArrayT | Sequence[ArrayT],
    rvs: _XPCallable | Sequence[_XPCallable],
    statistic: _XPCallable,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
) -> MonteCarloTestResult[ArrayT, ArrayT]: ...
@overload  # ?d ~floating  (workaround)
def monte_carlo_test[FloatT: npc.floating](
    data: onp.ArrayND[FloatT, _JustAnyShape],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
) -> MonteCarloTestResult[FloatT | Any, onp.ArrayND[np.float64]]: ...
@overload  # ?d +f64  (workaround)
def monte_carlo_test(
    data: onp.ArrayND[npc.integer, _JustAnyShape],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
) -> MonteCarloTestResult[np.float64 | Any, onp.ArrayND[np.float64]]: ...
@overload  # 1d ~floating
def monte_carlo_test[FloatT: npc.floating](
    data: onp.ToArrayStrict1D[FloatT, FloatT],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, -1] = 0,
) -> MonteCarloTestResult[FloatT, onp.Array1D[np.float64]]: ...
@overload  # 1d +f64
def monte_carlo_test(
    data: onp.ToArrayStrict1D[float, npc.integer],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, -1] = 0,
) -> MonteCarloTestResult[np.float64, onp.Array1D[np.float64]]: ...
@overload  # 2d ~floating
def monte_carlo_test[FloatT: npc.floating](
    data: onp.ToArrayStrict2D[FloatT, FloatT],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, -1, -2] = 0,
) -> MonteCarloTestResult[onp.Array1D[FloatT], onp.Array2D[np.float64]]: ...
@overload  # 2d +f64
def monte_carlo_test(
    data: onp.ToArrayStrict2D[float, npc.integer],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, -1, -2] = 0,
) -> MonteCarloTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]]: ...
@overload  # 3d ~floating
def monte_carlo_test[FloatT: npc.floating](
    data: onp.ToArrayStrict3D[FloatT, FloatT],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, 2, -1, -2, -3] = 0,
) -> MonteCarloTestResult[onp.Array2D[FloatT], onp.Array3D[np.float64]]: ...
@overload  # 3d +f64
def monte_carlo_test(
    data: onp.ToArrayStrict3D[float, npc.integer],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: Literal[0, 1, 2, -1, -2, -3] = 0,
) -> MonteCarloTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]]: ...
@overload  # nd ~floating
def monte_carlo_test[FloatT: npc.floating](
    data: onp.ToArrayND[FloatT, FloatT],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
) -> MonteCarloTestResult[onp.ArrayND[FloatT] | Any, onp.ArrayND[np.float64]]: ...
@overload  # nd +f64
def monte_carlo_test(
    data: onp.ToArrayND[float, npc.integer],
    rvs: _RVSCallable,
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
) -> MonteCarloTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]]: ...
@overload  # k samples  (separate for mypy)
def monte_carlo_test(
    data: onp.ToFloatND,
    rvs: Sequence[_RVSCallable],
    statistic: _Statistic,
    *,
    vectorized: bool | None = None,
    n_resamples: onp.ToInt = 9_999,
    batch: onp.ToInt | None = None,
    alternative: Alternative = "two-sided",
    axis: int = 0,
) -> MonteCarloTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]]: ...
