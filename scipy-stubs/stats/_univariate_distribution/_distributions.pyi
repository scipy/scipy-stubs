from types import ModuleType
from typing import Any, ClassVar, Generic, Never, Unpack, overload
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
    _HasPhantomParam,
    _ValidationPolicy,
)
from ._util import _IntegerInterval, _RealInterval, _RealParameter
from scipy._typing import JustAnyShape, ToFloatMaxND
from scipy.stats._typing import ToFloatStrictMax1D, ToFloatStrictMax2D, ToFloatStrictMax3D

__all__ = ["Binomial", "Logistic", "Normal", "Uniform", "VonMises"]

###

type _0D = tuple[()]  # ruff: ignore[snake-case-type-alias]
type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _3D = tuple[int, int, int]  # ruff: ignore[snake-case-type-alias]

_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=npc.floating, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)

###

class Normal(ContinuousDistribution[_FloatT_co, _ShapeT_co], Generic[_ShapeT_co, _FloatT_co]):
    _mu_domain: ClassVar[_RealInterval] = ...
    _mu_param: ClassVar[_RealParameter] = ...
    _sigma_domain: ClassVar[_RealInterval] = ...
    _sigma_param: ClassVar[_RealParameter] = ...
    _x_support: ClassVar[_RealInterval] = ...
    _x_param: ClassVar[_RealParameter] = ...
    _normalization: ClassVar[float] = ...
    _log_normalization: ClassVar[float] = ...

    @property
    def mu[T](self: _HasPhantomParam[T], /) -> T: ...
    @property
    def sigma[T](self: _HasPhantomParam[T], /) -> T: ...

    #
    @overload
    def __new__(cls, mu: None = None, sigma: None = None) -> StandardNormal: ...
    @overload  # mu: 0-d <known dtype>, sigma: 0-d
    def __new__[FloatT: npc.floating](
        cls, /, *, mu: op.Just[FloatT], sigma: op.Just[FloatT] | int = 1, dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> Normal[_0D, FloatT]: ...
    @overload  # a, sigma: 0-d <known dtype>
    def __new__[FloatT: npc.floating](
        cls, /, *, mu: op.Just[FloatT] | int = 0, sigma: op.Just[FloatT], dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> Normal[_0D, FloatT]: ...
    @overload  # mu, sigma: 0-d float
    def __new__(
        cls,
        /,
        *,
        mu: float | onp.ToInt = 0.0,
        sigma: float | onp.ToInt = 1.0,
        dtype: onp.ToDType[np.float64] | None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> Normal[_0D, np.float64]: ...
    @overload  # a, sigma: 0-d
    def __new__(
        cls, /, *, mu: onp.ToFloat = 0.0, sigma: onp.ToFloat = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_0D, np.float64 | Any]: ...
    @overload  # mu: ?-d  (workaround)
    def __new__(
        cls,
        /,
        *,
        mu: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        sigma: ToFloatMaxND = 1.0,
        **kw: Unpack[_DistOpts],
    ) -> Normal[onp.AtLeast1D[Any], np.float64 | Any]: ...
    @overload  # sigma: ?-d  (workaround)
    def __new__(
        cls,
        /,
        *,
        mu: ToFloatMaxND = 0.0,
        sigma: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        **kw: Unpack[_DistOpts],
    ) -> Normal[onp.AtLeast1D[Any], np.float64 | Any]: ...
    @overload  # mu: N-d <known shape, dtype>
    def __new__[FloatT: npc.floating, ShapeT: tuple[int, ...]](  # pyright: ignore[reportOverlappingOverload]
        cls,
        /,
        *,
        mu: onp.ArrayND[FloatT, ShapeT],
        sigma: op.Just[onp.ArrayND[FloatT, ShapeT]] | int,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> Normal[ShapeT, FloatT]: ...
    @overload  # sigma: N-d <known shape, dtype>
    def __new__[FloatT: npc.floating, ShapeT: tuple[int, ...]](  # pyright: ignore[reportOverlappingOverload]
        cls, /, *, mu: int, sigma: onp.CanArrayND[FloatT, ShapeT], dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> Normal[ShapeT, FloatT]: ...
    @overload  # mu: 1-d
    def __new__(
        cls, /, *, mu: onp.ToFloatStrict1D, sigma: ToFloatStrictMax1D = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_1D, np.float64 | Any]: ...
    @overload  # sigma: 1-d
    def __new__(
        cls, /, *, mu: ToFloatStrictMax1D = 0.0, sigma: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]
    ) -> Normal[_1D, np.float64 | Any]: ...
    @overload  # mu: 2-d
    def __new__(
        cls, /, *, mu: onp.ToFloatStrict2D, sigma: ToFloatStrictMax2D = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_2D, np.float64 | Any]: ...
    @overload  # sigma: 2-d
    def __new__(
        cls, /, *, mu: ToFloatStrictMax2D = 0.0, sigma: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]
    ) -> Normal[_2D, np.float64 | Any]: ...
    @overload  # mu: 3-d
    def __new__(
        cls, /, *, mu: onp.ToFloatStrict3D, sigma: ToFloatStrictMax3D = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[_3D, np.float64 | Any]: ...
    @overload  # sigma: 3-d
    def __new__(
        cls, /, *, mu: ToFloatStrictMax3D = 0.0, sigma: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]
    ) -> Normal[_3D, np.float64 | Any]: ...
    @overload  # mu: >=1-d
    def __new__(
        cls, /, *, mu: onp.ToFloatND, sigma: ToFloatMaxND = 1.0, **kw: Unpack[_DistOpts]
    ) -> Normal[onp.AtLeast1D[Any], np.float64 | Any]: ...
    @overload  # sigma: >=1-d
    def __new__(
        cls, /, *, mu: ToFloatMaxND = 0.0, sigma: onp.ToFloatND, **kw: Unpack[_DistOpts]
    ) -> Normal[onp.AtLeast1D[Any], np.float64 | Any]: ...

    #
    @overload  # mu: 0-d <known dtype>, sigma: 0-d
    def __init__[FloatT: npc.floating](
        self: Normal[_0D, FloatT],
        /,
        *,
        mu: op.Just[FloatT],
        sigma: op.Just[FloatT] | int = 1,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # a, sigma: 0-d <known dtype>
    def __init__[FloatT: npc.floating](
        self: Normal[_0D, FloatT],
        /,
        *,
        mu: op.Just[FloatT] | int = 0,
        sigma: op.Just[FloatT],
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # mu, sigma: 0-d float
    def __init__(
        self: Normal[_0D, np.float64],
        /,
        *,
        mu: float | onp.ToInt = 0.0,
        sigma: float | onp.ToInt = 1.0,
        dtype: onp.ToDType[np.float64] | None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # a, sigma: 0-d
    def __init__(
        self: Normal[_0D, np.float64 | Any], /, *, mu: onp.ToFloat = 0.0, sigma: onp.ToFloat = 1.0, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: ?-d  (workaround)
    def __init__(
        self: Normal[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        sigma: ToFloatMaxND = 1.0,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # sigma: ?-d  (workaround)
    def __init__(
        self: Normal[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: ToFloatMaxND = 0.0,
        sigma: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # mu: N-d <known shape, dtype>
    def __init__[FloatT: npc.floating, ShapeT: tuple[int, ...]](
        self: Normal[ShapeT, FloatT],
        /,
        *,
        mu: onp.ArrayND[FloatT, ShapeT],
        sigma: op.Just[onp.ArrayND[FloatT, ShapeT]] | int,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # sigma: N-d <known shape, dtype>
    def __init__[FloatT: npc.floating, ShapeT: tuple[int, ...]](
        self: Normal[ShapeT, FloatT],
        /,
        *,
        mu: int,
        sigma: onp.CanArrayND[FloatT, ShapeT],
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # mu: 1-d
    def __init__(
        self: Normal[_1D, np.float64 | Any],
        /,
        *,
        mu: onp.ToFloatStrict1D,
        sigma: ToFloatStrictMax1D = 1.0,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # sigma: 1-d
    def __init__(
        self: Normal[_1D, np.float64 | Any],
        /,
        *,
        mu: ToFloatStrictMax1D = 0.0,
        sigma: onp.ToFloatStrict1D,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # mu: 2-d
    def __init__(
        self: Normal[_2D, np.float64 | Any],
        /,
        *,
        mu: onp.ToFloatStrict2D,
        sigma: ToFloatStrictMax2D = 1.0,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # sigma: 2-d
    def __init__(
        self: Normal[_2D, np.float64 | Any],
        /,
        *,
        mu: ToFloatStrictMax2D = 0.0,
        sigma: onp.ToFloatStrict2D,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # mu: 3-d
    def __init__(
        self: Normal[_3D, np.float64 | Any],
        /,
        *,
        mu: onp.ToFloatStrict3D,
        sigma: ToFloatStrictMax3D = 1.0,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # sigma: 3-d
    def __init__(
        self: Normal[_3D, np.float64 | Any],
        /,
        *,
        mu: ToFloatStrictMax3D = 0.0,
        sigma: onp.ToFloatStrict3D,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # mu: >=1-d
    def __init__(
        self: Normal[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: onp.ToFloatND,
        sigma: ToFloatMaxND = 1.0,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # sigma: >=1-d
    def __init__(
        self: Normal[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: ToFloatMaxND = 0.0,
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

    def __init__(self, /, *, dtype: onp.ToDType[np.float64] | None = None, **kw: Unpack[_DistOptsNoDType]) -> None: ...

class Uniform(ContinuousDistribution[_FloatT_co, _ShapeT_co], Generic[_ShapeT_co, _FloatT_co]):
    _a_domain: ClassVar[_RealInterval] = ...
    _a_param: ClassVar[_RealParameter] = ...
    _b_domain: ClassVar[_RealInterval] = ...
    _b_param: ClassVar[_RealParameter] = ...
    _x_support: ClassVar[_RealInterval] = ...
    _x_param: ClassVar[_RealParameter] = ...

    @property
    def a[T](self: _HasPhantomParam[T], /) -> T: ...
    @property
    def b[T](self: _HasPhantomParam[T], /) -> T: ...
    @property
    def ab[T](self: _HasPhantomParam[T], /) -> T: ...  # b - a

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
        a: op.Just[FloatT],
        b: op.Just[FloatT] | int,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # a, b: 0-d <known dtype>
    def __init__[FloatT: npc.floating](
        self: Uniform[_0D, FloatT], /, *, a: int, b: op.Just[FloatT], dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> None: ...
    @overload  # a, b: 0-d
    def __init__(self: Uniform[_0D, np.float64 | Any], /, *, a: onp.ToFloat, b: onp.ToFloat, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: ?-d  (workaround)
    def __init__(
        self: Uniform[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        a: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        b: ToFloatMaxND,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # b: ?-d  (workaround)
    def __init__(
        self: Uniform[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        a: ToFloatMaxND,
        b: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # a: 1-d
    def __init__(
        self: Uniform[_1D, np.float64 | Any], /, *, a: onp.ToFloatStrict1D, b: ToFloatStrictMax1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # b: 1-d
    def __init__(
        self: Uniform[_1D, np.float64 | Any], /, *, a: ToFloatStrictMax1D, b: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a: 2-d
    def __init__(
        self: Uniform[_2D, np.float64 | Any], /, *, a: onp.ToFloatStrict2D, b: ToFloatStrictMax2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # b: 2-d
    def __init__(
        self: Uniform[_2D, np.float64 | Any], /, *, a: ToFloatStrictMax2D, b: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a: 3-d
    def __init__(
        self: Uniform[_3D, np.float64 | Any], /, *, a: onp.ToFloatStrict3D, b: ToFloatStrictMax3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # b: 3-d
    def __init__(
        self: Uniform[_3D, np.float64 | Any], /, *, a: ToFloatStrictMax3D, b: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a, b: >=1-d
    def __init__(
        self: Uniform[onp.AtLeast1D[Any], np.float64 | Any], /, *, a: ToFloatMaxND, b: ToFloatMaxND, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # a: None -> ValueError
    def __init__(self, /, *, a: None = None, b: ToFloatMaxND | None = None, **kw: Unpack[_DistOpts]) -> Never: ...
    @overload  # b: None -> ValueError
    def __init__(self, /, *, a: ToFloatMaxND | None = None, b: None = None, **kw: Unpack[_DistOpts]) -> Never: ...

class Binomial(DiscreteDistribution[np.float64, _ShapeT_co], Generic[_ShapeT_co]):
    _n_domain: ClassVar[_IntegerInterval] = ...
    _p_domain: ClassVar[_RealInterval] = ...
    _x_support: ClassVar[_IntegerInterval] = ...

    _n_param: ClassVar[_RealParameter] = ...
    _p_param: ClassVar[_RealParameter] = ...
    _x_param: ClassVar[_RealParameter] = ...

    #
    @property
    def n[T](self: _HasPhantomParam[T], /) -> T: ...
    @property
    def p[T](self: _HasPhantomParam[T], /) -> T: ...

    #
    @overload  # a, b: 0-d
    def __init__(self: Binomial[_0D], /, *, n: onp.ToFloat, p: onp.ToFloat, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # n: ?-d  (workaround)
    def __init__(
        self: Binomial[onp.AtLeast1D[Any]],
        /,
        *,
        n: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        p: ToFloatMaxND,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # p: ?-d  (workaround)
    def __init__(
        self: Binomial[onp.AtLeast1D[Any]],
        /,
        *,
        n: ToFloatMaxND,
        p: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # a: 1-d
    def __init__(self: Binomial[_1D], /, *, n: onp.ToFloatStrict1D, p: ToFloatStrictMax1D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # b: 1-d
    def __init__(self: Binomial[_1D], /, *, n: ToFloatStrictMax1D, p: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: 2-d
    def __init__(self: Binomial[_2D], /, *, n: onp.ToFloatStrict2D, p: ToFloatStrictMax2D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # b: 2-d
    def __init__(self: Binomial[_2D], /, *, n: ToFloatStrictMax2D, p: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # a: 3-d
    def __init__(self: Binomial[_3D], /, *, n: onp.ToFloatStrict3D, p: ToFloatStrictMax3D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # b: 3-d
    def __init__(self: Binomial[_3D], /, *, n: ToFloatStrictMax3D, p: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]) -> None: ...
    @overload  # n, p: >=1-d
    def __init__(self: Binomial[onp.AtLeast1D[Any]], /, *, n: ToFloatMaxND, p: ToFloatMaxND, **kw: Unpack[_DistOpts]) -> None: ...

class VonMises(  # zuban: ignore[misc]
    ContinuousDistribution[_FloatT_co, _ShapeT_co], CircularDistribution[_FloatT_co, _ShapeT_co], Generic[_ShapeT_co, _FloatT_co]
):
    _mu_domain: ClassVar[_RealInterval] = ...
    _mu_param: ClassVar[_RealParameter] = ...
    _kappa_domain: ClassVar[_RealInterval] = ...
    _kappa_param: ClassVar[_RealParameter] = ...
    _x_support: ClassVar[_RealInterval] = ...
    _x_param: ClassVar[_RealParameter] = ...

    @property
    def mu[T](self: _HasPhantomParam[T], /) -> T: ...
    @property
    def kappa[T](self: _HasPhantomParam[T], /) -> T: ...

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
        mu: op.Just[FloatT],
        kappa: op.Just[FloatT] | int,
        dtype: None = None,
        **kw: Unpack[_DistOptsNoDType],
    ) -> None: ...
    @overload  # mu: 0-d, kappa: 0-d <known dtype>
    def __init__[FloatT: npc.floating](
        self: VonMises[_0D, FloatT], /, *, mu: int, kappa: op.Just[FloatT], dtype: None = None, **kw: Unpack[_DistOptsNoDType]
    ) -> None: ...
    @overload  # mu, kappa: 0-d
    def __init__(
        self: VonMises[_0D, np.float64 | Any], /, *, mu: onp.ToFloat, kappa: onp.ToFloat, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: ?-d  (workaround)
    def __init__(
        self: VonMises[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        kappa: ToFloatMaxND,
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # kappa: ?-d  (workaround)
    def __init__(
        self: VonMises[onp.AtLeast1D[Any], np.float64 | Any],
        /,
        *,
        mu: ToFloatMaxND,
        kappa: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
        **kw: Unpack[_DistOpts],
    ) -> None: ...
    @overload  # mu: 1-d
    def __init__(
        self: VonMises[_1D, np.float64 | Any], /, *, mu: onp.ToFloatStrict1D, kappa: ToFloatStrictMax1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # kappa: 1-d
    def __init__(
        self: VonMises[_1D, np.float64 | Any], /, *, mu: ToFloatStrictMax1D, kappa: onp.ToFloatStrict1D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 2-d
    def __init__(
        self: VonMises[_2D, np.float64 | Any], /, *, mu: onp.ToFloatStrict2D, kappa: ToFloatStrictMax2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # kappa: 2-d
    def __init__(
        self: VonMises[_2D, np.float64 | Any], /, *, mu: ToFloatStrictMax2D, kappa: onp.ToFloatStrict2D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: 3-d
    def __init__(
        self: VonMises[_3D, np.float64 | Any], /, *, mu: onp.ToFloatStrict3D, kappa: ToFloatStrictMax3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # kappa: 3-d
    def __init__(
        self: VonMises[_3D, np.float64 | Any], /, *, mu: ToFloatStrictMax3D, kappa: onp.ToFloatStrict3D, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu, kappa: >=1-d
    def __init__(
        self: VonMises[onp.AtLeast1D[Any], np.float64 | Any], /, *, mu: ToFloatMaxND, kappa: ToFloatMaxND, **kw: Unpack[_DistOpts]
    ) -> None: ...
    @overload  # mu: None -> ValueError
    def __init__(self, /, *, mu: None = None, kappa: ToFloatMaxND | None = None, **kw: Unpack[_DistOpts]) -> Never: ...
    @overload  # kappa: None -> ValueError
    def __init__(self, /, *, mu: ToFloatMaxND | None = None, kappa: None = None, **kw: Unpack[_DistOpts]) -> Never: ...
