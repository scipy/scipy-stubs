from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import Any, ClassVar, Generic, Never, Protocol, Unpack, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._core import (
    ContinuousDistribution,
    DiscreteDistribution,
    FoldedDistribution,
    MonotonicTransformedDistribution,
    TransformedDistribution,
    UnivariateDistribution,
    _BaseDistribution,
    _CachePolicy,
    _DistOpts,
    _JustAtLeast1D,
    _Null,
    _PXFMethod,
    _ParamField,
    _SMomentMethod,
    _ValidationPolicy,
)
from ._docs import _LMomentMethod
from ._util import _IntegerInterval, _RealInterval, _RealParameter
from scipy._typing import ToFloatMaxND, ToJustIntMaxND
from scipy.stats._distn_infrastructure import rv_continuous, rv_discrete
from scipy.stats._typing import ToFloatStrictMax1D, ToFloatStrictMax2D, ToFloatStrictMax3D

__all__ = ["Mixture", "abs", "exp", "log", "make_distribution", "order_statistic", "truncate"]

###

type _0D = tuple[()]  # ruff: ignore[snake-case-type-alias]
type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _3D = tuple[int, int, int]  # ruff: ignore[snake-case-type-alias]

type _ToJustIntMax1D = onp.ToJustIntStrict1D | onp.ToJustInt
type _ToJustIntMax2D = onp.ToJustIntStrict2D | _ToJustIntMax1D
type _ToJustIntMax3D = onp.ToJustIntStrict3D | _ToJustIntMax2D

type _ParameterEndpoint = onp.ToFloat | _DuckMethod | str
type _ParameterTuple = tuple[_ParameterEndpoint, _ParameterEndpoint]

# NOTE: `TypedDict` with `NotRequired` cannot be used, because `NotRequired` does not
# mean "not required": Other `TypedDict` MUST also include them to be assignable,
# so a `NotRequired` value is REQUIRED. Absolutely ridiculous...
# https://typing.python.org/en/latest/spec/typeddict.html#id4
type _ParameterDict = Mapping[str, object]
type _ParameterSpec = _ParameterDict | _ParameterTuple

type _DuckMethod = Callable[..., onp.ToFloat | onp.ToFloatND]

type _Dist[ShapeT: tuple[int, ...]] = UnivariateDistribution[Any, ShapeT]
type _TruncDist[DistT: _Dist[tuple[int, ...]], ShapeT: tuple[int, ...]] = TruncatedDistribution[DistT, ShapeT]
type _Dist0[FloatT: npc.floating] = UnivariateDistribution[FloatT, _0D]

_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=np.float64, covariant=True)
_DistT_co = TypeVar("_DistT_co", bound=_Dist[tuple[int, ...]], default=UnivariateDistribution, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)

###

class Mixture(_BaseDistribution[_FloatT_co, _0D], Generic[_FloatT_co]):
    _shape: _0D
    _dtype: np.dtype[_FloatT_co]
    _components: Sequence[_Dist0[_FloatT_co]]
    _weights: onp.Array1D[_FloatT_co]
    validation_policy: None

    @property
    def components[FloatT: npc.floating](self: Mixture[FloatT], /) -> list[_Dist0[FloatT]]: ...
    @property
    def weights(self, /) -> onp.Array1D[_FloatT_co]: ...

    #
    def __init__(self, /, components: Sequence[_Dist0[_FloatT_co]], *, weights: onp.ToFloat1D | None = None) -> None: ...

    #
    @override
    def kurtosis(self, /, *, method: _SMomentMethod | None = None) -> np.float64: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]

    # always raises NotImplementedError`
    @override
    def lmoment(self, order: onp.ToInt = 1, *, standardize: bool = True, method: _LMomentMethod | None = None) -> Never: ...

class TruncatedDistribution(TransformedDistribution[_DistT_co, np.float64, _ShapeT_co], Generic[_DistT_co, _ShapeT_co]):
    _lb_domain: ClassVar[_RealInterval] = ...
    _lb_param: ClassVar[_RealParameter] = ...
    _ub_domain: ClassVar[_RealInterval] = ...
    _ub_param: ClassVar[_RealParameter] = ...

    lb: _ParamField[np.float64, _ShapeT_co]
    ub: _ParamField[np.float64, _ShapeT_co]

    @overload
    def __init__[DistT0: _Dist[_0D]](
        self: _TruncDist[DistT0, _0D],
        X: DistT0,
        /,
        *args: Never,
        lb: onp.ToFloat = ...,
        ub: onp.ToFloat = ...,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT1: _Dist[_1D]](
        self: _TruncDist[DistT1, _1D],
        X: DistT1,
        /,
        *args: Never,
        lb: ToFloatStrictMax1D = ...,
        ub: ToFloatStrictMax1D = ...,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT2: _Dist[_2D]](
        self: _TruncDist[DistT2, _2D],
        X: DistT2,
        /,
        *args: Never,
        lb: ToFloatStrictMax2D = ...,
        ub: ToFloatStrictMax2D = ...,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT3: _Dist[_3D]](
        self: _TruncDist[DistT3, _3D],
        X: DistT3,
        /,
        *args: Never,
        lb: ToFloatStrictMax3D = ...,
        ub: ToFloatStrictMax3D = ...,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT: _Dist[tuple[int, ...]]](
        self: _TruncDist[DistT, tuple[int, ...]],
        X: DistT,
        /,
        *args: Never,
        lb: ToFloatMaxND = ...,
        ub: ToFloatMaxND = ...,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...

# always float64 or longdouble
class OrderStatisticDistribution(TransformedDistribution[_DistT_co, np.float64, _ShapeT_co], Generic[_DistT_co, _ShapeT_co]):
    _r_domain: ClassVar[_IntegerInterval] = ...
    _r_param: ClassVar[_RealParameter] = ...

    _n_domain: ClassVar[_IntegerInterval] = ...
    _n_param: ClassVar[_RealParameter] = ...

    r: _ParamField[np.float64, _ShapeT_co]
    n: _ParamField[np.float64, _ShapeT_co]

    @overload
    def __init__[DistT0: _Dist[_0D]](
        self: OrderStatisticDistribution[DistT0, _0D],
        dist: DistT0,
        /,
        *args: Never,
        r: onp.ToJustInt,
        n: onp.ToJustInt,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT1: _Dist[_1D]](
        self: OrderStatisticDistribution[DistT1, _1D],
        dist: DistT1,
        /,
        *args: Never,
        r: _ToJustIntMax1D,
        n: _ToJustIntMax1D,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT2: _Dist[_2D]](
        self: OrderStatisticDistribution[DistT2, _2D],
        dist: DistT2,
        /,
        *args: Never,
        r: _ToJustIntMax2D,
        n: _ToJustIntMax2D,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT3: _Dist[_3D]](
        self: OrderStatisticDistribution[DistT3, _3D],
        dist: DistT3,
        /,
        *args: Never,
        r: _ToJustIntMax3D,
        n: _ToJustIntMax3D,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
    @overload
    def __init__[DistT: _Dist[tuple[int, ...]]](
        self: OrderStatisticDistribution[DistT, tuple[int, ...]],
        X: DistT,
        /,
        *args: Never,
        r: ToJustIntMaxND,
        n: ToJustIntMaxND,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...

# still waiting on the intersection type PEP...

@overload  # X: ?-d | >=1-d  (workaround)
def truncate[DistT: _Dist[_JustAtLeast1D]](
    X: DistT, lb: ToFloatMaxND = ..., ub: ToFloatMaxND = ...
) -> _TruncDist[DistT, tuple[Any, ...]]: ...
@overload
def truncate[DistT0: _Dist[_0D]](X: DistT0, lb: onp.ToFloat = ..., ub: onp.ToFloat = ...) -> _TruncDist[DistT0, _0D]: ...
@overload
def truncate[DistT1: _Dist[_1D]](
    X: DistT1, lb: ToFloatStrictMax1D = ..., ub: ToFloatStrictMax1D = ...
) -> _TruncDist[DistT1, _1D]: ...
@overload
def truncate[DistT2: _Dist[_2D]](
    X: DistT2, lb: ToFloatStrictMax2D = ..., ub: ToFloatStrictMax2D = ...
) -> _TruncDist[DistT2, _2D]: ...
@overload
def truncate[DistT3: _Dist[_3D]](
    X: DistT3, lb: ToFloatStrictMax3D = ..., ub: ToFloatStrictMax3D = ...
) -> _TruncDist[DistT3, _3D]: ...
@overload
def truncate[DistT: _Dist[tuple[int, ...]]](
    X: DistT, lb: ToFloatMaxND = ..., ub: ToFloatMaxND = ...
) -> _TruncDist[DistT, tuple[int, *tuple[Any, ...]]] | Any: ...

#
@overload  # X: ?-d | >=1-d  (workaround)
def order_statistic[DistT: _Dist[_JustAtLeast1D]](
    X: DistT, /, *, r: ToJustIntMaxND, n: ToJustIntMaxND
) -> OrderStatisticDistribution[DistT, tuple[Any, ...]]: ...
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
    X: DistT, /, *, r: ToJustIntMaxND, n: ToJustIntMaxND
) -> OrderStatisticDistribution[DistT, tuple[int, *tuple[Any, ...]]] | Any: ...

#
def abs[T: FoldedDistribution[Any, Any, Any]](X: op.CanAbs[T], /) -> T: ...

#
@overload  # X: ?-d | >=1-d  (workaround)
def exp[DistT: _Dist[_JustAtLeast1D]](X: DistT, /) -> MonotonicTransformedDistribution[DistT, tuple[Any, ...]]: ...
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
@overload  # X: ?-d | >=1-d  (workaround)
def log[DistT: _Dist[_JustAtLeast1D]](X: DistT, /) -> MonotonicTransformedDistribution[DistT, tuple[Any, ...]]: ...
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
class _DuckDistribution(Protocol):
    @property
    def __make_distribution_version__(self, /) -> str: ...
    @property
    def parameters(self, /) -> Mapping[str, _ParameterSpec] | tuple[Mapping[str, _ParameterSpec], ...]: ...
    @property
    def support(self, /) -> _ParameterSpec: ...

@type_check_only
class _DuckPDF(_DuckDistribution, Protocol):
    @property
    def pdf(self, /) -> _DuckMethod: ...

@type_check_only
class _DuckCDF(_DuckDistribution, Protocol):
    @property
    def cdf(self, /) -> _DuckMethod: ...

@type_check_only
class _DuckCCDF(_DuckDistribution, Protocol):
    @property
    def ccdf(self, /) -> _DuckMethod: ...

@type_check_only
class _DuckICDF(_DuckDistribution, Protocol):
    @property
    def icdf(self, /) -> _DuckMethod: ...

@type_check_only
class _DuckICCDF(_DuckDistribution, Protocol):
    @property
    def iccdf(self, /) -> _DuckMethod: ...

@type_check_only
class _DuckPMF(_DuckDistribution, Protocol):
    @property
    def pmf(self, /) -> _DuckMethod: ...

@type_check_only
class _CustomDistributionMixin:
    def __init__(
        self,
        *,
        tol: float | npc.floating | _Null | None = ...,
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
class _CustomContinuousDistribution(ContinuousDistribution[np.float64, _ShapeT_co]):
    def __getattr__(self, name: str, /) -> Any: ...

@type_check_only
class _CustomDiscreteDistribution(DiscreteDistribution[np.float64, _ShapeT_co]):
    def __getattr__(self, name: str, /) -> Any: ...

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
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
        **parameters: onp.ToFloat | None,
    ) -> _CustomContinuousDistribution[tuple[()]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
        **parameters: onp.ArrayND[npc.floating | npc.integer, tuple[Never, Never, Never]],
    ) -> _CustomContinuousDistribution[tuple[int, *tuple[Any, ...]]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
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
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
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
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
        **parameters: onp.ToFloat | onp.ToFloatND | None,
    ) -> _CustomContinuousDistribution[tuple[int, *tuple[Any, ...]]] | Any: ...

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
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
        **parameters: onp.ToFloat | None,
    ) -> _CustomDiscreteDistribution[tuple[()]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
        **parameters: onp.ArrayND[npc.floating | npc.integer, tuple[Never, Never, Never]],
    ) -> _CustomDiscreteDistribution[tuple[int, *tuple[Any, ...]]]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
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
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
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
        xp: ModuleType | None = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
        **parameters: onp.ToFloat | onp.ToFloatND | None,
    ) -> _CustomDiscreteDistribution[tuple[int, *tuple[Any, ...]]] | Any: ...

@overload
def make_distribution(dist: _DuckPMF | rv_discrete) -> _CustomDiscreteDistributionKind: ...
@overload
def make_distribution(
    dist: _DuckPDF | _DuckCDF | _DuckCCDF | _DuckICDF | _DuckICCDF | rv_continuous,
) -> _CustomContinuousDistributionKind: ...
