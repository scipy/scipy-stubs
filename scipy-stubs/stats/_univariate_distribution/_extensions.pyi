from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, Never, Protocol, final, overload, override, type_check_only
from typing_extensions import ParamSpec, TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._core import (
    ContinuousDistribution,
    DiscreteDistribution,
    MonotonicTransformedDistribution,
    OrderStatisticDistribution,
    UnivariateDistribution,
    _BaseDistribution,
    _CachePolicy,
    _FoldDist,
    _Null,
    _PXFMethod,
    _SMomentMethod,
    _ToFloat0ND,
    _ToFloatMax1D,
    _ToFloatMax2D,
    _ToFloatMax3D,
    _ToJustIntMax1D,
    _ToJustIntMax2D,
    _ToJustIntMax3D,
    _ToJustIntMaxND,
    _TruncDist,
    _ValidationPolicy,
)
from ._docs import _LMomentMethod
from scipy._typing import ShapeND
from scipy.stats._distn_infrastructure import rv_continuous, rv_discrete

__all__ = ["Mixture", "abs", "exp", "log", "make_distribution", "order_statistic", "truncate"]

###

type _0D = tuple[()]  # ruff: ignore[snake-case-type-alias]
type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _3D = tuple[int, int, int]  # ruff: ignore[snake-case-type-alias]

type _ParameterEndpoint = onp.ToFloat | Callable[..., onp.ToFloat] | str
type _ParameterTuple = tuple[_ParameterEndpoint, _ParameterEndpoint]

# NOTE: `TypedDict` with `NotRequired` cannot be used, because `NotRequired` does not
# mean "not required": Other `TypedDict` MUST also include them to be assignable,
# so a `NotRequired` value is REQUIRED. Absolutely ridiculous...
# https://typing.python.org/en/latest/spec/typeddict.html#id4
type _ParameterDict = Mapping[str, tuple[Any, ...]]
type _ParameterSpec = _ParameterDict | _ParameterTuple

type _Dist[ShapeT: tuple[int, ...]] = UnivariateDistribution[Any, ShapeT]
type _CDist0[FloatT: npc.floating] = ContinuousDistribution[FloatT, _0D]

_Tss = ParamSpec("_Tss", default=...)
_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=np.float64, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)

###

class Mixture(_BaseDistribution[_FloatT_co, _0D], Generic[_FloatT_co]):
    _shape: _0D
    _dtype: np.dtype[_FloatT_co]
    _components: Sequence[_CDist0[_FloatT_co]]
    _weights: onp.Array1D[_FloatT_co]
    validation_policy: None

    @property
    def components[FloatT: npc.floating](self: Mixture[FloatT], /) -> list[_CDist0[FloatT]]: ...
    @property
    def weights(self, /) -> onp.Array1D[_FloatT_co]: ...

    #
    def __init__(self, /, components: Sequence[_CDist0[_FloatT_co]], *, weights: onp.ToFloat1D | None = None) -> None: ...

    #
    @override
    def kurtosis(self, /, *, method: _SMomentMethod | None = None) -> np.float64: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]

    # always raises NotImplementedError`
    @override
    def lmoment(self, order: int = 1, *, standardize: bool = True, method: _LMomentMethod | None = None) -> Never: ...

# still waiting on the intersection type PEP...

@overload
def truncate[DistT0: _Dist[_0D]](X: DistT0, lb: onp.ToFloat = ..., ub: onp.ToFloat = ...) -> _TruncDist[DistT0, _0D]: ...
@overload
def truncate[DistT1: _Dist[_1D]](X: DistT1, lb: _ToFloatMax1D = ..., ub: _ToFloatMax1D = ...) -> _TruncDist[DistT1, _1D]: ...
@overload
def truncate[DistT2: _Dist[_2D]](X: DistT2, lb: _ToFloatMax2D = ..., ub: _ToFloatMax2D = ...) -> _TruncDist[DistT2, _2D]: ...
@overload
def truncate[DistT3: _Dist[_3D]](X: DistT3, lb: _ToFloatMax3D = ..., ub: _ToFloatMax3D = ...) -> _TruncDist[DistT3, _3D]: ...
@overload
def truncate[DistT: _Dist[tuple[int, ...]]](
    X: DistT, lb: _ToFloat0ND = ..., ub: _ToFloat0ND = ...
) -> _TruncDist[DistT, tuple[Any, ...]]: ...

#
@overload
def order_statistic[DistT0: _Dist[_0D]](
    X: DistT0, /, *, r: onp.ToJustInt, n: onp.ToJustInt
) -> OrderStatisticDistribution[DistT0, _0D]: ...
@overload
def order_statistic[DistT1: _Dist[_1D]](
    X: DistT1, /, *, r: _ToJustIntMax1D, n: _ToJustIntMax1D
) -> OrderStatisticDistribution[DistT1, _1D]: ...
@overload
def order_statistic[DistT2: _Dist[_2D]](
    X: DistT2, /, *, r: _ToJustIntMax2D, n: _ToJustIntMax2D
) -> OrderStatisticDistribution[DistT2, _2D]: ...
@overload
def order_statistic[DistT3: _Dist[_3D]](
    X: DistT3, /, *, r: _ToJustIntMax3D, n: _ToJustIntMax3D
) -> OrderStatisticDistribution[DistT3, _3D]: ...
@overload
def order_statistic[DistT: _Dist[tuple[int, ...]]](
    X: DistT, /, *, r: _ToJustIntMaxND, n: _ToJustIntMaxND
) -> OrderStatisticDistribution[DistT, tuple[Any, ...]]: ...

#
@overload
def abs[DistT0: _Dist[_0D]](X: DistT0, /) -> _FoldDist[DistT0, np.float64, _0D]: ...
@overload
def abs[DistT1: _Dist[_1D]](X: DistT1, /) -> _FoldDist[DistT1, np.float64, _1D]: ...
@overload
def abs[DistT2: _Dist[_2D]](X: DistT2, /) -> _FoldDist[DistT2, np.float64, _2D]: ...
@overload
def abs[DistT3: _Dist[_3D]](X: DistT3, /) -> _FoldDist[DistT3, np.float64, _3D]: ...
@overload
def abs[DistT: _Dist[tuple[int, ...]]](X: DistT, /) -> _FoldDist[DistT, np.float64, tuple[Any, ...]]: ...

#
@overload
def exp[DistT0: _Dist[_0D]](X: DistT0, /) -> MonotonicTransformedDistribution[DistT0, _0D]: ...
@overload
def exp[DistT1: _Dist[_1D]](X: DistT1, /) -> MonotonicTransformedDistribution[DistT1, _1D]: ...
@overload
def exp[DistT2: _Dist[_2D]](X: DistT2, /) -> MonotonicTransformedDistribution[DistT2, _2D]: ...
@overload
def exp[DistT3: _Dist[_3D]](X: DistT3, /) -> MonotonicTransformedDistribution[DistT3, _3D]: ...
@overload
def exp[DistT: _Dist[tuple[int, ...]]](X: DistT, /) -> MonotonicTransformedDistribution[DistT, tuple[Any, ...]]: ...

#
@overload
def log[DistT0: _Dist[_0D]](X: DistT0, /) -> MonotonicTransformedDistribution[DistT0, _0D]: ...
@overload
def log[DistT1: _Dist[_1D]](X: DistT1, /) -> MonotonicTransformedDistribution[DistT1, _1D]: ...
@overload
def log[DistT2: _Dist[_2D]](X: DistT2, /) -> MonotonicTransformedDistribution[DistT2, _2D]: ...
@overload
def log[DistT3: _Dist[_3D]](X: DistT3, /) -> MonotonicTransformedDistribution[DistT3, _3D]: ...
@overload
def log[DistT: _Dist[tuple[int, ...]]](X: DistT, /) -> MonotonicTransformedDistribution[DistT, tuple[Any, ...]]: ...

###
# make_distribution

@type_check_only
class _DuckDistributionBase(Protocol[_Tss]):
    # NOTE: The dummy `ParamSpec` ensures that `pdf` implementations with required parameter kwargs are assignable.
    @property
    def __make_distribution_version__(self, /) -> str: ...
    @property
    def support(self, /) -> _ParameterSpec: ...
    def pdf(self, x: float, /, *do_not_use_these: _Tss.args, **parameters: _Tss.kwargs) -> float | np.float64: ...

@final
@type_check_only
class _DuckDistributionSingle(_DuckDistributionBase, Protocol):
    @property
    def parameters(self, /) -> Mapping[str, _ParameterSpec]: ...

@final
@type_check_only
class _DuckDistributionMulti(_DuckDistributionBase, Protocol):
    @property
    def parameters(self, /) -> tuple[Mapping[str, _ParameterSpec], ...]: ...
    def process_parameters(self, /) -> Mapping[str, onp.ToFloat]: ...

@type_check_only
class _CustomDistributionMixin:
    def __init__(
        self,
        *,
        tol: float | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloat | onp.ToFloatND | None,
    ) -> None: ...

    # NOTE: The signatures of `pdf`, `logpdf`, `pmf`, and `logpmf` are equivalent
    @overload  # x: 0-d
    def pdf(self, x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64 | onp.ArrayND[np.float64]: ...
    @overload  # x: >0-d
    def pdf(self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None) -> onp.ArrayND[np.float64]: ...

    #
    @overload  # x: 0-d
    def logpdf(self, x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64 | onp.ArrayND[np.float64]: ...
    @overload  # x: >0-d
    def logpdf(self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None) -> onp.ArrayND[np.float64]: ...

    #
    @overload  # x: 0-d
    def pmf(self, x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64 | onp.ArrayND[np.float64]: ...
    @overload  # x: >0-d
    def pmf(self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None) -> onp.ArrayND[np.float64]: ...

    #
    @overload  # x: 0-d
    def logpmf(self, x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64 | onp.ArrayND[np.float64]: ...
    @overload  # x: >0-d
    def logpmf(self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None) -> onp.ArrayND[np.float64]: ...

@type_check_only
class _CustomContinuousDistribution(ContinuousDistribution[np.float64, _ShapeT_co]): ...

@type_check_only
class _CustomDiscreteDistribution(DiscreteDistribution[np.float64, _ShapeT_co]): ...

# Workarounds for the lack of higher-kinded typing (HKT) support in Python.
# See https://github.com/python/typing/issues/548 and https://github.com/jorenham/hkt-survey for details.

# TODO(@jorenham): use a `TypedDict` with `extra_items` (PEP 728) for these keywords once mypy supports it
@type_check_only
class _CustomContinuousDistributionKind(Protocol):
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloat,
    ) -> _CustomContinuousDistribution[tuple[()]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ArrayND[npc.floating | npc.integer, tuple[Never, Never, Never]],
    ) -> _CustomContinuousDistribution[ShapeND]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloatStrict1D,
    ) -> _CustomContinuousDistribution[tuple[int]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloatStrict2D,
    ) -> _CustomContinuousDistribution[tuple[int, int]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloatND,
    ) -> _CustomContinuousDistribution[tuple[int, *tuple[Any, ...]]]: ...

# TODO(@jorenham): use a `TypedDict` with `extra_items` (PEP 728) for these keywords once mypy supports it
@type_check_only
class _CustomDiscreteDistributionKind(Protocol):
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloat,
    ) -> _CustomDiscreteDistribution[tuple[()]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ArrayND[npc.floating | npc.integer, tuple[Never, Never, Never]],
    ) -> _CustomDiscreteDistribution[ShapeND]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloatStrict1D,
    ) -> _CustomDiscreteDistribution[tuple[int]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloatStrict2D,
    ) -> _CustomDiscreteDistribution[tuple[int, int]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        **parameters: onp.ToFloatND,
    ) -> _CustomDiscreteDistribution[tuple[int, *tuple[Any, ...]]]: ...

@overload
def make_distribution(
    dist: _DuckDistributionSingle | _DuckDistributionMulti,
) -> type[_CustomContinuousDistribution[tuple[()]]]: ...
@overload
def make_distribution(dist: rv_continuous) -> _CustomContinuousDistributionKind: ...
@overload
def make_distribution(dist: rv_discrete) -> _CustomDiscreteDistributionKind: ...
