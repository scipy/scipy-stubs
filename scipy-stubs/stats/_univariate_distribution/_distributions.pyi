from types import ModuleType
from typing import Any, ClassVar, Generic, Never, Protocol, Unpack, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._core import (
    CircularDistribution,
    ContinuousDistribution,
    DiscreteDistribution,
    _CachePolicy,
    _DistOpts,
    _DistOptsNoDType,
    _ValidationPolicy,
)
from ._util import _IntegerInterval, _RealInterval, _RealParameter

__all__ = ["Binomial", "Logistic", "Normal", "Uniform", "VonMises"]

###

type _0D = tuple[()]  # ruff: ignore[snake-case-type-alias]
type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _3D = tuple[int, int, int]  # ruff: ignore[snake-case-type-alias]

type _ToFloat_1D = onp.ToFloatStrict1D | onp.ToFloat
type _ToFloat_2D = onp.ToFloatStrict2D | _ToFloat_1D
type _ToFloat_3D = onp.ToFloatStrict3D | _ToFloat_2D
type _ToFloat_ND = onp.ToFloatND | onp.ToFloat

_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=npc.floating, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)

###

# Type-check-only "phantom" helper types to work around `@property` not being `@overload`able in Python, by effectively emulating
# a type constructor / type mapping / overloaded type alias.

@type_check_only
class __HasPhantomParam[T](Protocol):
    def __phantom_param__(self, /) -> T: ...

@type_check_only
class __PhantomParamMixin(Generic[_ShapeT_co, _FloatT_co]):
    # Overloads cannot overlap, because currently none of the mature type-checkers have a powerful enough constraint set solver
    # that's able to unify the constraint sets that overlapping overloads will inevitably lead to.
    @type_check_only
    @overload
    def __phantom_param__[ScalarT: npc.floating](self: __PhantomParamMixin[tuple[()], ScalarT], /) -> ScalarT: ...
    @overload
    def __phantom_param__[ShapeT: tuple[int, *tuple[int, ...]], ScalarT: npc.floating](
        self: __PhantomParamMixin[ShapeT, ScalarT], /
    ) -> onp.Array[ShapeT, ScalarT]: ...

###

class Normal(
    ContinuousDistribution[_FloatT_co, _ShapeT_co],
    __PhantomParamMixin[_ShapeT_co, _FloatT_co],
    Generic[_ShapeT_co, _FloatT_co],
):  # fmt: skip
    _mu_domain: ClassVar[_RealInterval] = ...
    _mu_param: ClassVar[_RealParameter] = ...
    _sigma_domain: ClassVar[_RealInterval] = ...
    _sigma_param: ClassVar[_RealParameter] = ...
    _x_support: ClassVar[_RealInterval] = ...
    _x_param: ClassVar[_RealParameter] = ...
    _normalization: ClassVar[float] = ...
    _log_normalization: ClassVar[float] = ...

    @property
    def mu[T](self: __HasPhantomParam[T], /) -> T: ...
    @property
    def sigma[T](self: __HasPhantomParam[T], /) -> T: ...

    #
    @overload
    def __new__(cls, mu: None = None, sigma: None = None) -> StandardNormal: ...
    @overload  # default
    def __new__(
        cls, /, *, dtype: onp.ToDType[np.float64] | None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> Normal[_0D, np.float64]: ...
    @overload  # mu: N-d <known shape, dtype>
    def __new__[FloatT: npc.floating, ShapeT: tuple[int, ...]](  # pyright: ignore[reportOverlappingOverload]
        cls,
        /,
        *,
        mu: onp.CanArrayND[FloatT, ShapeT],
        sigma: onp.CanArrayND[FloatT | npc.integer | np.bool, ShapeT] | onp.ToInt,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> Normal[ShapeT, FloatT]: ...
    @overload  # sigma: N-d <known shape, dtype>
    def __new__[FloatT: npc.floating, ShapeT: tuple[int, ...]](  # pyright: ignore[reportOverlappingOverload]
        cls,
        /,
        *,
        mu: onp.CanArrayND[FloatT | npc.integer | np.bool, ShapeT] | onp.ToInt,
        sigma: onp.CanArrayND[FloatT, ShapeT],
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> Normal[ShapeT, FloatT]: ...
    @overload  # mu, sigma: 0-d float
    def __new__(
        cls,
        /,
        *,
        mu: float | onp.ToInt,
        sigma: float | onp.ToInt,
        dtype: onp.ToDType[np.float64] | None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> Normal[_0D, np.float64]: ...
    @overload  # mu: 0-d <known dtype>, sigma: 0-d
    def __new__[FloatT: npc.floating](
        cls, /, *, mu: FloatT, sigma: op.Just[FloatT] | onp.ToInt, dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> Normal[_0D, FloatT]: ...
    @overload  # a, sigma: 0-d <known dtype>
    def __new__[FloatT: npc.floating](
        cls, /, *, mu: onp.ToInt, sigma: FloatT, dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> Normal[_0D, FloatT]: ...
    @overload  # a, sigma: 0-d
    def __new__(
        cls, /, *, mu: onp.ToFloat = 0.0, sigma: onp.ToFloat = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_0D, np.float64 | Any]: ...
    @overload  # mu: 1-d
    def __new__(
        cls, /, *, mu: onp.ToFloatStrict1D, sigma: _ToFloat_1D = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_1D, np.float64 | Any]: ...
    @overload  # sigma: 1-d
    def __new__(
        cls, /, *, mu: _ToFloat_1D = 0.0, sigma: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]
    ) -> Normal[_1D, np.float64 | Any]: ...
    @overload  # mu: 2-d
    def __new__(
        cls, /, *, mu: onp.ToFloatStrict2D, sigma: _ToFloat_2D = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_2D, np.float64 | Any]: ...
    @overload  # sigma: 2-d
    def __new__(
        cls, /, *, mu: _ToFloat_2D = 0.0, sigma: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]
    ) -> Normal[_2D, np.float64 | Any]: ...
    @overload  # mu: 3-d
    def __new__(
        cls, /, *, mu: onp.ToFloatStrict3D, sigma: _ToFloat_3D = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_3D, np.float64 | Any]: ...
    @overload  # sigma: 3-d
    def __new__(
        cls, /, *, mu: _ToFloat_3D = 0.0, sigma: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]
    ) -> Normal[_3D, np.float64 | Any]: ...
    @overload  # mu: >=1-d
    def __new__(
        cls, /, *, mu: onp.ToFloatND, sigma: _ToFloat_ND = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[onp.AtLeast1D[Any], np.float64 | Any]: ...
    @overload  # sigma: >=1-d
    def __new__(
        cls, /, *, mu: _ToFloat_ND = 0.0, sigma: onp.ToFloatND, **kw: Unpack[_DistOpts]
    ) -> Normal[onp.AtLeast1D[Any], np.float64 | Any]: ...

    #
    @overload  # default
    def __init__(
        self: Normal[_0D, np.float64], /, *, dtype: onp.ToDType[np.float64] | None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> None: ...
    @overload  # mu: N-d <known shape, dtype>
    def __init__[FloatT: npc.floating, ShapeT: tuple[int, ...]](
        self: Normal[ShapeT, FloatT],
        /,
        *,
        mu: onp.CanArrayND[FloatT, ShapeT],
        sigma: onp.CanArrayND[FloatT | npc.integer | np.bool, ShapeT] | onp.ToInt,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # sigma: N-d <known shape, dtype>
    def __init__[FloatT: npc.floating, ShapeT: tuple[int, ...]](
        self: Normal[ShapeT, FloatT],
        /,
        *,
        mu: onp.CanArrayND[FloatT | npc.integer | np.bool, ShapeT] | onp.ToInt,
        sigma: onp.CanArrayND[FloatT, ShapeT],
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # mu, sigma: 0-d float
    def __init__(
        self: Normal[_0D, np.float64],
        /,
        *,
        mu: float | onp.ToInt,
        sigma: float | onp.ToInt,
        dtype: onp.ToDType[np.float64] | None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # mu: 0-d <known dtype>, sigma: 0-d
    def __init__[FloatT: npc.floating](
        self: Normal[_0D, FloatT],
        /,
        *,
        mu: FloatT,
        sigma: op.Just[FloatT] | onp.ToInt,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # a, sigma: 0-d <known dtype>
    def __init__[FloatT: npc.floating](
        self: Normal[_0D, FloatT], /, *, mu: onp.ToInt, sigma: FloatT, dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> None: ...
    @overload  # a, sigma: 0-d
    def __init__(
        self: Normal[_0D, np.float64 | Any], /, *, mu: onp.ToFloat = 0.0, sigma: onp.ToFloat = 1.0, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 1-d
    def __init__(
        self: Normal[_1D, np.float64 | Any], /, *, mu: onp.ToFloatStrict1D, sigma: _ToFloat_1D = 1.0, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # sigma: 1-d
    def __init__(
        self: Normal[_1D, np.float64 | Any], /, *, mu: _ToFloat_1D = 0.0, sigma: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 2-d
    def __init__(
        self: Normal[_2D, np.float64 | Any], /, *, mu: onp.ToFloatStrict2D, sigma: _ToFloat_2D = 1.0, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # sigma: 2-d
    def __init__(
        self: Normal[_2D, np.float64 | Any], /, *, mu: _ToFloat_2D = 0.0, sigma: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 3-d
    def __init__(
        self: Normal[_3D, np.float64 | Any], /, *, mu: onp.ToFloatStrict3D, sigma: _ToFloat_3D = 1.0, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # sigma: 3-d
    def __init__(
        self: Normal[_3D, np.float64 | Any], /, *, mu: _ToFloat_3D = 0.0, sigma: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: >=1-d
    def __init__(
        self: Normal[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: onp.ToFloatND,
        sigma: _ToFloat_ND = 1.0,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # sigma: >=1-d
    def __init__(
        self: Normal[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: _ToFloat_ND = 0.0,
        sigma: onp.ToFloatND,
        **kw: Unpack[_DistOpts],
    ) -> None: ...

    #
    def __getnewargs__(self, /) -> tuple[float] | tuple[()]: ...

class StandardNormal(Normal[tuple[()], np.float64]):  # undocumented
    mu: ClassVar[float] = ...  # type: ignore[assignment] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    sigma: ClassVar[float] = ...  # type: ignore[assignment] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]

    def __init__(
        self,
        /,
        xp: ModuleType = ...,
        *,
        tol: float = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        dtype: onp.ToDType[npc.floating] | None = None,
        device: object = None,
    ) -> None: ...

class Logistic(ContinuousDistribution[np.float64, tuple[()]]):
    _x_support: ClassVar[_RealInterval] = ...
    _x_param: ClassVar[_RealParameter] = ...
    _scale: ClassVar[float] = ...

class Uniform(
    ContinuousDistribution[_FloatT_co, _ShapeT_co],
    __PhantomParamMixin[_ShapeT_co, _FloatT_co],
    Generic[_ShapeT_co, _FloatT_co],
):  # fmt: skip
    _a_domain: ClassVar[_RealInterval] = ...
    _a_param: ClassVar[_RealParameter] = ...
    _b_domain: ClassVar[_RealInterval] = ...
    _b_param: ClassVar[_RealParameter] = ...
    _x_support: ClassVar[_RealInterval] = ...
    _x_param: ClassVar[_RealParameter] = ...

    @property
    def a[T](self: __HasPhantomParam[T], /) -> T: ...
    @property
    def b[T](self: __HasPhantomParam[T], /) -> T: ...
    @property
    def ab[T](self: __HasPhantomParam[T], /) -> T: ...  # b - a

    # NOTE: `a` and `b` are both required; the defaults are just there to confuse you or something...
    @overload  # a, b: 0-d float
    def __init__(
        self: Uniform[_0D, np.float64],
        /,
        *,
        a: float | onp.ToInt,
        b: float | onp.ToInt,
        dtype: onp.ToDType[np.float64] | None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # a: 0-d <known dtype>, b: 0-d
    def __init__[FloatT: npc.floating](
        self: Uniform[_0D, FloatT],
        /,
        *,
        a: FloatT,
        b: op.Just[FloatT] | onp.ToInt,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # a, b: 0-d <known dtype>
    def __init__[FloatT: npc.floating](
        self: Uniform[_0D, FloatT], /, *, a: onp.ToInt, b: FloatT, dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> None: ...
    @overload  # a, b: 0-d
    def __init__(self: Uniform[_0D, np.float64 | Any], /, *, a: onp.ToFloat, b: onp.ToFloat, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: 1-d
    def __init__(
        self: Uniform[_1D, np.float64 | Any], /, *, a: onp.ToFloatStrict1D, b: _ToFloat_1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # b: 1-d
    def __init__(
        self: Uniform[_1D, np.float64 | Any], /, *, a: _ToFloat_1D, b: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a: 2-d
    def __init__(
        self: Uniform[_2D, np.float64 | Any], /, *, a: onp.ToFloatStrict2D, b: _ToFloat_2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # b: 2-d
    def __init__(
        self: Uniform[_2D, np.float64 | Any], /, *, a: _ToFloat_2D, b: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a: 3-d
    def __init__(
        self: Uniform[_3D, np.float64 | Any], /, *, a: onp.ToFloatStrict3D, b: _ToFloat_3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # b: 3-d
    def __init__(
        self: Uniform[_3D, np.float64 | Any], /, *, a: _ToFloat_3D, b: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a: >=1-d
    def __init__(
        self: Uniform[onp.AtLeast1D[Any], np.float64 | Any], /, *, a: onp.ToFloatND, b: _ToFloat_ND, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # b: >=1-d
    def __init__(
        self: Uniform[onp.AtLeast1D[Any], np.float64 | Any], /, *, a: _ToFloat_ND, b: onp.ToFloatND, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a: None -> ValueError
    def __init__(self, /, *, a: None = None, b: _ToFloat_ND | None = None, **kw: Unpack[_DistOpts]) -> Never: ...
    @overload  # b: None -> ValueError
    def __init__(self, /, *, a: _ToFloat_ND | None = None, b: None = None, **kw: Unpack[_DistOpts]) -> Never: ...

class Binomial(DiscreteDistribution[np.float64, _ShapeT_co], __PhantomParamMixin[_ShapeT_co, np.float64], Generic[_ShapeT_co]):
    _n_domain: ClassVar[_IntegerInterval] = ...
    _p_domain: ClassVar[_RealInterval] = ...
    _x_support: ClassVar[_IntegerInterval] = ...

    _n_param: ClassVar[_RealParameter] = ...
    _p_param: ClassVar[_RealParameter] = ...
    _x_param: ClassVar[_RealParameter] = ...

    #
    @property
    def n[T](self: __HasPhantomParam[T], /) -> T: ...
    @property
    def p[T](self: __HasPhantomParam[T], /) -> T: ...

    #
    @overload  # a, b: 0-d
    def __init__(self: Binomial[_0D], /, *, n: onp.ToFloat, p: onp.ToFloat, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: 1-d
    def __init__(self: Binomial[_1D], /, *, n: onp.ToFloatStrict1D, p: _ToFloat_1D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # b: 1-d
    def __init__(self: Binomial[_1D], /, *, n: _ToFloat_1D, p: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: 2-d
    def __init__(self: Binomial[_2D], /, *, n: onp.ToFloatStrict2D, p: _ToFloat_2D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # b: 2-d
    def __init__(self: Binomial[_2D], /, *, n: _ToFloat_2D, p: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: 3-d
    def __init__(self: Binomial[_3D], /, *, n: onp.ToFloatStrict3D, p: _ToFloat_3D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # b: 3-d
    def __init__(self: Binomial[_3D], /, *, n: _ToFloat_3D, p: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: >=1-d
    def __init__(self: Binomial[onp.AtLeast1D[Any]], /, *, n: onp.ToFloatND, p: _ToFloat_ND, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # b: >=1-d
    def __init__(self: Binomial[onp.AtLeast1D[Any]], /, *, n: _ToFloat_ND, p: onp.ToFloatND, **kw: Unpack[_DistOpts]) -> None: ...

class VonMises(
    ContinuousDistribution[_FloatT_co, _ShapeT_co],
    CircularDistribution[_FloatT_co, _ShapeT_co],
    __PhantomParamMixin[_ShapeT_co, _FloatT_co],
    Generic[_ShapeT_co, _FloatT_co],
):
    _mu_domain: ClassVar[_RealInterval] = ...
    _mu_param: ClassVar[_RealParameter] = ...
    _kappa_domain: ClassVar[_RealInterval] = ...
    _kappa_param: ClassVar[_RealParameter] = ...
    _x_support: ClassVar[_RealInterval] = ...
    _x_param: ClassVar[_RealParameter] = ...

    @property
    def mu[T](self: __HasPhantomParam[T], /) -> T: ...
    @property
    def kappa[T](self: __HasPhantomParam[T], /) -> T: ...

    #
    @overload  # mu, kappa: 0-d float64
    def __init__(
        self: VonMises[_0D, np.float64],
        /,
        *,
        mu: float | onp.ToInt,
        kappa: float | onp.ToInt,
        dtype: onp.ToDType[np.float64] | None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # mu: 0-d <known dtype>, kappa: 0-d
    def __init__[FloatT: npc.floating](
        self: VonMises[_0D, FloatT],
        /,
        *,
        mu: FloatT,
        kappa: op.Just[FloatT] | int,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # mu: 0-d, kappa: 0-d <known dtype>
    def __init__[FloatT: npc.floating](
        self: VonMises[_0D, FloatT], /, *, mu: int, kappa: FloatT, dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> None: ...
    @overload  # mu, kappa: 0-d
    def __init__(
        self: VonMises[_0D, np.float64 | Any], /, *, mu: onp.ToFloat, kappa: onp.ToFloat, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 1-d
    def __init__(
        self: VonMises[_1D, np.float64 | Any], /, *, mu: onp.ToFloatStrict1D, kappa: _ToFloat_1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # kappa: 1-d
    def __init__(
        self: VonMises[_1D, np.float64 | Any], /, *, mu: _ToFloat_1D, kappa: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 2-d
    def __init__(
        self: VonMises[_2D, np.float64 | Any], /, *, mu: onp.ToFloatStrict2D, kappa: _ToFloat_2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # kappa: 2-d
    def __init__(
        self: VonMises[_2D, np.float64 | Any], /, *, mu: _ToFloat_2D, kappa: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 3-d
    def __init__(
        self: VonMises[_3D, np.float64 | Any], /, *, mu: onp.ToFloatStrict3D, kappa: _ToFloat_3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # kappa: 3-d
    def __init__(
        self: VonMises[_3D, np.float64 | Any], /, *, mu: _ToFloat_3D, kappa: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: >=1-d
    def __init__(
        self: VonMises[onp.AtLeast1D[Any], np.float64 | Any], /, *, mu: onp.ToFloatND, kappa: _ToFloat_ND, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # kappa: >=1-d
    def __init__(
        self: VonMises[onp.AtLeast1D[Any], np.float64 | Any], /, *, mu: _ToFloat_ND, kappa: onp.ToFloatND, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: None -> ValueError
    def __init__(self, /, *, mu: None = None, kappa: _ToFloat_ND | None = None, **kw: Unpack[_DistOpts]) -> Never: ...
    @overload  # kappa: None -> ValueError
    def __init__(self, /, *, mu: _ToFloat_ND | None = None, kappa: None = None, **kw: Unpack[_DistOpts]) -> Never: ...
