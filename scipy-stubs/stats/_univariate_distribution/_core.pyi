# TODO(@jorenham): remove `overload-overlap` after dropping support for numpy 2.0
# mypy: disable-error-code="override, explicit-override, overload-overlap"

from collections.abc import Callable, Iterable, Sequence
from types import ModuleType
from typing import (
    Any,
    ClassVar,
    Final,
    Generic,
    Literal as L,
    Never,
    Protocol,
    Self,
    SupportsIndex,
    TypedDict,
    Unpack,
    overload,
    override,
    type_check_only,
)
from typing_extensions import TypeIs, TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._docs import _LMomentMethod, _ProbabilityDistribution
from ._util import _Parameter, _Parameterization, _RealInterval, _RealParameter
from scipy._typing import Float1D, Float2D, Float3D, JustAnyShape, ToFloatMaxND, Tuple2
from scipy.stats._qmc import QMCEngine
from scipy.stats._typing import ToFloatStrictMax1D, ToFloatStrictMax2D, ToFloatStrictMax3D

###

_FloatT = TypeVar("_FloatT", bound=npc.floating, default=np.float64)
_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=np.float64, covariant=True)
_RealT_co = TypeVar("_RealT_co", bound=_Real, default=np.float64 | npc.integer, covariant=True)

_ShapeT = TypeVar("_ShapeT", bound=tuple[int, ...], default=tuple[Any, ...])
_ShapeT1 = TypeVar("_ShapeT1", bound=tuple[int, *tuple[int, ...]], default=tuple[Any, ...])
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)

_DistT_co = TypeVar("_DistT_co", bound=_Dist[tuple[int, ...]], default=UnivariateDistribution, covariant=True)

_AxesT = TypeVar("_AxesT", bound=_Axes, default=Any)

###

type _Real = npc.floating | npc.integer

type _0D = tuple[()]  # ruff: ignore[snake-case-type-alias]
type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _3D = tuple[int, int, int]  # ruff: ignore[snake-case-type-alias]
type _ND = tuple[int, ...]
type _JustAtLeast1D = tuple[int, Never, Never, Never]  # workaround for https://github.com/microsoft/pyright/issues/10232

type _Null = op.JustObject  # type of `_null`
type _Axes = object  # placeholder for `matplotlib.axes.Axes`

type _ValidationPolicy = L["skip_all"] | None
type _CachePolicy = L["no_cache"] | None
type _PlotQuantity = L[
    "x", "pdf", "pmf", "cdf", "ccdf", "icdf", "iccdf", "logpdf", "logpmf", "logcdf", "logccdf", "ilogcdf", "ilogccdf"
]
type _SMomentMethod = L["formula", "general", "transform", "quadrature", "normalize", "cache"]
type _CMomentMethod = L["formula", "transform", "quadrature", "cache", "normalize"]
type _RMomentMethod = L["formula", "transform", "quadrature", "cache"]

type _Elementwise[FloatT: npc.floating] = Callable[[onp.ArrayND[np.float64]], onp.ArrayND[FloatT]]

type _Dist[ShapeT: tuple[int, ...]] = UnivariateDistribution[Any, ShapeT]
type _CDist[ShapeT: tuple[int, ...]] = ContinuousDistribution[np.float64, ShapeT]
type _TransDist[DistT: _Dist[tuple[int, ...]], FloatT: npc.floating, ShapeT: tuple[int, ...]] = TransformedDistribution[
    DistT, FloatT, ShapeT
]
type _LinDist[DistT: _Dist[tuple[int, ...]], FloatT: npc.floating, ShapeT: tuple[int, ...]] = ShiftedScaledDistribution[
    DistT, FloatT, ShapeT
]
type _FoldDist[DistT: _Dist[tuple[int, ...]], FloatT: npc.floating, ShapeT: tuple[int, ...]] = FoldedDistribution[
    DistT, FloatT, ShapeT
]

@type_check_only
class _ParamField(Protocol[_FloatT_co, _ShapeT_co]):
    # This actually works (even on mypy)!
    @overload  # ?-d  (workaround)
    def __get__(self: _ParamField[Any, JustAnyShape], obj: object, tp: type | None = None, /) -> Any: ...
    @overload
    def __get__(self: _ParamField[_FloatT, _0D], obj: object, tp: type | None = None, /) -> _FloatT: ...
    @overload
    def __get__(self: _ParamField[_FloatT, _ShapeT1], obj: object, tp: type | None = None, /) -> onp.Array[_ShapeT1, _FloatT]: ...

@type_check_only
class _DistOptsNoDType(TypedDict, total=False):
    tol: float | npc.floating | _Null | None
    validation_policy: _ValidationPolicy
    cache_policy: _CachePolicy
    xp: ModuleType | None
    device: object

@type_check_only
class _DistOpts(_DistOptsNoDType, total=False):
    dtype: onp.ToDType[npc.floating] | None

###

_null: Final[_Null] = ...

def _isnull(x: object) -> TypeIs[_Null | None]: ...

###

_XT = TypeVar("_XT", bound=npc.number, default=npc.number)
_XT_co = TypeVar("_XT_co", bound=npc.number, default=np.float64, covariant=True)
_ShapeT0_co = TypeVar("_ShapeT0_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)

type _BaseDist0[XT: npc.number] = _BaseDistribution[XT, tuple[()]]
type _BaseDist1[XT: npc.number] = _BaseDistribution[XT, tuple[int]]
type _BaseDist2[XT: npc.number] = _BaseDistribution[XT, tuple[int, int]]
type _BaseDist3[XT: npc.number] = _BaseDistribution[XT, tuple[int, int, int]]
type _BaseDistMax1[XT: npc.number] = _BaseDistribution[XT, onp.AtMost1D]
type _BaseDistMax2[XT: npc.number] = _BaseDistribution[XT, onp.AtMost2D]

type _KurtosisConvention = L["non-excess", "excess"]
type _MedianMethod = L["formula", "icdf"]
type _ModeMethod = L["formula", "optimization"]
type _SampleMethod = L["formula", "inverse_transform"]
type _EntropyMethod = L["formula", "logexp", "quadrature"]

type _PXFMethod = L["formula", "logexp"]
type _CDFMethod = L["formula", "logexp", "complement", "quadrature", "subtraction"]
type _CCDFMethod = L["formula", "logexp", "complement", "quadrature", "addition"]
type _ICDFMethod = L["formula", "complement", "inversion"]

type _FloatND[ShapeT: tuple[int, *tuple[int, ...]]] = onp.ArrayND[np.float64, ShapeT]

type _Float1ND = onp.Array[tuple[int, *tuple[Any, ...]], np.float64]
type _Float2ND = onp.Array[tuple[int, int, *tuple[Any, ...]], np.float64]
type _Float3ND = onp.Array[tuple[int, int, int, *tuple[Any, ...]], np.float64]

type _Complex = np.complex128 | Any
type _ComplexND[ShapeT: tuple[int, *tuple[int, ...]]] = onp.ArrayND[_Complex, ShapeT]

type _ToFloatAnyND = onp.ArrayND[_Real | np.bool, JustAnyShape] | onp.ArrayND[_Real | np.bool, _JustAtLeast1D]

type _ToQRNG = QMCEngine | onp.random.ToRNG | None

# Type-check-only "phantom" helper type to work around `@property` not being `@overload`able in Python, by effectively emulating
# a type constructor / type mapping / overloaded type alias.
@type_check_only
class _HasPhantomParam[T](Protocol):
    def __phantom_param__(self, /) -> T: ...

@type_check_only
class _BaseDistribution(_ProbabilityDistribution[_XT_co], Generic[_XT_co, _ShapeT0_co]):
    # Overloads cannot overlap, because currently none of the mature type-checkers have a powerful enough constraint set solver
    # that's able to unify the constraint sets that overlapping overloads will inevitably lead to.
    @overload  # ?-d  (workaround)
    def __phantom_param__(self: _BaseDistribution[Any, JustAnyShape], /) -> Any: ...
    @overload
    def __phantom_param__(self: _BaseDist0[_XT], /) -> _XT: ...
    @overload
    def __phantom_param__(self: _BaseDistribution[_XT, _ShapeT1], /) -> onp.ArrayND[_XT, _ShapeT1]: ...

    #
    @override
    @overload  # self: ?-d  (workaround)
    def support(self: _BaseDistribution[Any, JustAnyShape], /) -> Tuple2[Any]: ...
    @overload
    def support(self: _BaseDist0[_XT], /) -> Tuple2[_XT]: ...
    @overload
    def support(self: _BaseDistribution[_XT, _ShapeT1], /) -> Tuple2[onp.Array[_ShapeT1, _XT]]: ...  # ty:ignore[incompatible-method-override]

    #
    @override
    def median[T](self: _HasPhantomParam[T], /, *, method: _MedianMethod | None = None) -> T: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

    #
    @override
    def mode[T](self: _HasPhantomParam[T], /, *, method: _ModeMethod | None = None) -> T: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

    #
    @override
    @overload  # self: ?-d  (workaround)
    def sample(
        self: _BaseDistribution[Any, JustAnyShape],
        /,
        shape: SupportsIndex | Iterable[SupportsIndex] = (),
        *,
        method: _SampleMethod | None = None,
        rng: _ToQRNG = None,
    ) -> Any: ...
    @overload  # shape: >=1-d  (first for mypy and pyright)
    def sample(
        self: _BaseDist0[_XT], /, shape: _ShapeT1, *, method: _SampleMethod | None = None, rng: _ToQRNG = None
    ) -> onp.ArrayND[_XT, _ShapeT1]: ...
    @overload
    def sample(
        self: _BaseDist0[_XT], /, shape: tuple[()] = (), *, method: _SampleMethod | None = None, rng: _ToQRNG = None
    ) -> _XT: ...
    @overload
    def sample(
        self: _BaseDist0[_XT], /, shape: SupportsIndex, *, method: _SampleMethod | None = None, rng: _ToQRNG = None
    ) -> onp.Array1D[_XT]: ...
    @overload
    def sample(
        self: _BaseDistribution[_XT, _ShapeT1], /, *, method: _SampleMethod | None = None, rng: _ToQRNG = None
    ) -> onp.ArrayND[_XT, _ShapeT1]: ...
    @overload
    def sample(
        self: _BaseDistribution[_XT, onp.AtLeast1D],
        /,
        shape: SupportsIndex | Iterable[SupportsIndex],
        *,
        method: _SampleMethod | None = None,
        rng: _ToQRNG = None,
    ) -> onp.ArrayND[_XT]: ...
    @overload
    def sample(
        self, /, shape: SupportsIndex | Iterable[SupportsIndex], *, method: _SampleMethod | None = None, rng: _ToQRNG = None
    ) -> onp.ArrayND[_XT_co] | Any: ...

    #
    @override
    def mean[T](self: _HasPhantomParam[T], /, *, method: _RMomentMethod | None = None) -> T: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

    #
    @override
    def variance[T](self: _HasPhantomParam[T], /, *, method: _CMomentMethod | None = None) -> T: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

    #
    @override
    def standard_deviation[T](self: _HasPhantomParam[T], /, *, method: _CMomentMethod | None = None) -> T: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

    #
    @override
    def skewness[T](self: _HasPhantomParam[T], /, *, method: _SMomentMethod | None = None) -> T: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

    #
    @override
    def kurtosis[T](  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]
        self: _HasPhantomParam[T], /, *, method: _SMomentMethod | None = None, convention: _KurtosisConvention | None = None
    ) -> T: ...

    #
    @override
    @overload  # self: ?-d  (workaround)
    def moment(
        self: _BaseDistribution[Any, JustAnyShape],
        /,
        order: onp.ToInt = 1,
        kind: L["raw", "central", "standardized"] = "raw",
        *,
        method: _SMomentMethod | None = None,
    ) -> Any: ...
    @overload
    def moment(
        self: _BaseDist0[npc.number],
        /,
        order: onp.ToInt = 1,
        kind: L["raw"] = "raw",
        *,
        method: _RMomentMethod | L["general"] | None = None,
    ) -> np.float64: ...
    @overload
    def moment(
        self: _BaseDist0[npc.number],
        /,
        order: onp.ToInt,
        kind: L["central"],
        *,
        method: _CMomentMethod | L["general"] | None = None,
    ) -> np.float64: ...
    @overload
    def moment(
        self: _BaseDist0[npc.number],
        /,
        order: onp.ToInt = 1,
        *,
        kind: L["central"],
        method: _CMomentMethod | L["general"] | None = None,
    ) -> np.float64: ...
    @overload
    def moment(
        self: _BaseDist0[npc.number], /, order: onp.ToInt, kind: L["standardized"], *, method: _SMomentMethod | None = None
    ) -> np.float64: ...
    @overload
    def moment(
        self: _BaseDist0[npc.number], /, order: onp.ToInt = 1, *, kind: L["standardized"], method: _SMomentMethod | None = None
    ) -> np.float64: ...
    @overload
    def moment(
        self: _BaseDistribution[Any, _ShapeT1],
        /,
        order: onp.ToInt = 1,
        kind: L["raw"] = "raw",
        *,
        method: _RMomentMethod | L["general"] | None = None,
    ) -> _FloatND[_ShapeT1]: ...
    @overload
    def moment(
        self: _BaseDistribution[Any, _ShapeT1],
        /,
        order: onp.ToInt,
        kind: L["central"],
        *,
        method: _CMomentMethod | L["general"] | None = None,
    ) -> _FloatND[_ShapeT1]: ...
    @overload
    def moment(
        self: _BaseDistribution[Any, _ShapeT1],
        /,
        order: onp.ToInt = 1,
        *,
        kind: L["central"],
        method: _CMomentMethod | L["general"] | None = None,
    ) -> _FloatND[_ShapeT1]: ...
    @overload
    def moment(
        self: _BaseDistribution[Any, _ShapeT1],
        /,
        order: onp.ToInt,
        kind: L["standardized"],
        *,
        method: _SMomentMethod | None = None,
    ) -> _FloatND[_ShapeT1]: ...
    @overload
    def moment(  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]
        self: _BaseDistribution[Any, _ShapeT1],
        /,
        order: onp.ToInt = 1,
        *,
        kind: L["standardized"],
        method: _SMomentMethod | None = None,
    ) -> _FloatND[_ShapeT1]: ...

    #
    @override
    @overload  # self: ?-d  (workaround)
    def lmoment(
        self: _BaseDistribution[Any, JustAnyShape],
        /,
        order: onp.ToInt = 1,
        *,
        standardize: bool = True,
        method: _LMomentMethod | None = None,
    ) -> Any: ...
    @overload
    def lmoment(
        self: _BaseDist0[npc.number], /, order: onp.ToInt = 1, *, standardize: bool = True, method: _LMomentMethod | None = None
    ) -> np.float64: ...
    @overload
    def lmoment(  # ty:ignore[incompatible-method-override]
        self: _BaseDistribution[Any, _ShapeT1],
        /,
        order: onp.ToInt = 1,
        *,
        standardize: bool = True,
        method: _LMomentMethod | None = None,
    ) -> _FloatND[_ShapeT1]: ...

    #
    @override
    @overload
    def entropy(self: _BaseDist0[npc.number], /, *, method: _EntropyMethod | None = None) -> np.float64 | Any: ...
    @overload
    def entropy(  # ty:ignore[incompatible-method-override]
        self: _BaseDistribution[Any, _ShapeT1], /, *, method: _EntropyMethod | None = None
    ) -> onp.ArrayND[np.float64 | Any, _ShapeT1]: ...

    #
    @override
    @overload
    def logentropy(self: _BaseDist0[npc.number], /, *, method: _EntropyMethod | None = None) -> _Complex: ...
    @overload
    def logentropy(  # ty:ignore[incompatible-method-override]
        self: _BaseDistribution[Any, _ShapeT1], /, *, method: _EntropyMethod | None = None
    ) -> _ComplexND[_ShapeT1]: ...

    # NOTE: The signatures of `pdf`, `logpdf`, `pmf`, and `logpmf` are equivalent
    @override
    @overload  # self: ?-d, x: 0-d  (workaround)
    def pdf(self: _BaseDistribution[Any, JustAnyShape], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> Any: ...
    @overload  # self: 0-d, x: 0-d
    def pdf(self: _BaseDist0[npc.number], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d
    def pdf(
        self: _BaseDistribution[Any, _ShapeT1], x: onp.ToFloat, /, *, method: _PXFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d  (workaround)
    def pdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d  (workaround)
    def pdf(self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d
    def pdf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict1D, /, *, method: _PXFMethod | None = None) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d
    def pdf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d
    def pdf(self: _BaseDist2[npc.number], x: ToFloatStrictMax2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d
    def pdf(self: _BaseDistMax2[npc.number], x: onp.ToFloatStrict3D, /, *, method: _PXFMethod | None = None) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d
    def pdf(self: _BaseDist2[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d
    def pdf(self: _BaseDist3[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d
    def pdf(self: _BaseDist1[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d
    def pdf(  # ty:ignore[incompatible-method-override]
        self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, x: 0-d  (workaround)
    def logpdf(self: _BaseDistribution[Any, JustAnyShape], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> Any: ...
    @overload  # self: 0-d, x: 0-d
    def logpdf(self: _BaseDist0[npc.number], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d
    def logpdf(
        self: _BaseDistribution[Any, _ShapeT1], x: onp.ToFloat, /, *, method: _PXFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d  (workaround)
    def logpdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d  (workaround)
    def logpdf(self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d
    def logpdf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict1D, /, *, method: _PXFMethod | None = None) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d
    def logpdf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d
    def logpdf(self: _BaseDist2[npc.number], x: ToFloatStrictMax2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d
    def logpdf(self: _BaseDistMax2[npc.number], x: onp.ToFloatStrict3D, /, *, method: _PXFMethod | None = None) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d
    def logpdf(self: _BaseDist2[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d
    def logpdf(self: _BaseDist3[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d
    def logpdf(self: _BaseDist1[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d
    def logpdf(  # ty:ignore[incompatible-method-override]
        self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, x: 0-d  (workaround)
    def pmf(self: _BaseDistribution[Any, JustAnyShape], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> Any: ...
    @overload  # self: 0-d, x: 0-d
    def pmf(self: _BaseDist0[npc.number], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d
    def pmf(
        self: _BaseDistribution[Any, _ShapeT1], x: onp.ToFloat, /, *, method: _PXFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d  (workaround)
    def pmf(
        self: _BaseDistribution[Any, _JustAtLeast1D], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d  (workaround)
    def pmf(self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d
    def pmf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict1D, /, *, method: _PXFMethod | None = None) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d
    def pmf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d
    def pmf(self: _BaseDist2[npc.number], x: ToFloatStrictMax2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d
    def pmf(self: _BaseDistMax2[npc.number], x: onp.ToFloatStrict3D, /, *, method: _PXFMethod | None = None) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d
    def pmf(self: _BaseDist2[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d
    def pmf(self: _BaseDist3[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d
    def pmf(self: _BaseDist1[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d
    def pmf(  # ty:ignore[incompatible-method-override]
        self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, x: 0-d  (workaround)
    def logpmf(self: _BaseDistribution[Any, JustAnyShape], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> Any: ...
    @overload  # self: 0-d, x: 0-d
    def logpmf(self: _BaseDist0[npc.number], x: onp.ToFloat, /, *, method: _PXFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d
    def logpmf(
        self: _BaseDistribution[Any, _ShapeT1], x: onp.ToFloat, /, *, method: _PXFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d  (workaround)
    def logpmf(
        self: _BaseDistribution[Any, _JustAtLeast1D], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d  (workaround)
    def logpmf(self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d
    def logpmf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict1D, /, *, method: _PXFMethod | None = None) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d
    def logpmf(self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d
    def logpmf(self: _BaseDist2[npc.number], x: ToFloatStrictMax2D, /, *, method: _PXFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d
    def logpmf(self: _BaseDistMax2[npc.number], x: onp.ToFloatStrict3D, /, *, method: _PXFMethod | None = None) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d
    def logpmf(self: _BaseDist2[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d
    def logpmf(self: _BaseDist3[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d
    def logpmf(self: _BaseDist1[npc.number], x: ToFloatMaxND, /, *, method: _PXFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d
    def logpmf(  # ty:ignore[incompatible-method-override]
        self, x: onp.ToFloatND, /, *, method: _PXFMethod | None = None
    ) -> _Float1ND: ...

    #
    # NOTE: Apart from the `method` type, the signatures of `cdf` and `[log]ccdf` are equivalent
    @override
    @overload  # self: ?-d, x: 0-d, y?: 0-d  (workaround)
    def cdf(
        self: _BaseDistribution[Any, JustAnyShape],
        x: onp.ToFloat,
        y: onp.ToFloat | None = None,
        /,
        *,
        method: _CDFMethod | None = None,
    ) -> Any: ...
    @overload  # self: 0-d, x: 0-d, y?: 0-d
    def cdf(
        self: _BaseDist0[npc.number], x: onp.ToFloat, y: onp.ToFloat | None = None, /, *, method: _CDFMethod | None = None
    ) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d, y?: 0-d
    def cdf(
        self: _BaseDistribution[Any, _ShapeT1],
        x: onp.ToFloat,
        y: onp.ToFloat | None = None,
        /,
        *,
        method: _CDFMethod | None = None,
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d, y?: >=0-d  (workaround)
    def cdf(
        self: _BaseDistribution[Any, _JustAtLeast1D],
        x: ToFloatMaxND,
        y: ToFloatMaxND | None = None,
        /,
        *,
        method: _CDFMethod | None = None,
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d, y?: >=0-d  (workaround)
    def cdf(
        self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, y: ToFloatMaxND | None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: >=0-d, y: ?-d  (workaround)
    def cdf(
        self: _BaseDistMax1[npc.number], x: ToFloatMaxND, y: _ToFloatAnyND, /, *, method: _CDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d, y?: <=1-d
    def cdf(
        self: _BaseDistMax1[npc.number],
        x: onp.ToFloatStrict1D,
        y: ToFloatStrictMax1D | None = None,
        /,
        *,
        method: _CDFMethod | None = None,
    ) -> Float1D: ...
    @overload  # self: <=1-d, x: <=1-d, y: 1-d
    def cdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax1D, y: onp.ToFloatStrict1D, /, *, method: _CDFMethod | None = None
    ) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d, y?: <=2-d
    def cdf(
        self: _BaseDistMax1[npc.number],
        x: onp.ToFloatStrict2D,
        y: ToFloatStrictMax2D | None = None,
        /,
        *,
        method: _CDFMethod | None = None,
    ) -> Float2D: ...
    @overload  # self: <=1-d, x: <=2-d, y: 2-d
    def cdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax2D, y: onp.ToFloatStrict2D, /, *, method: _CDFMethod | None = None
    ) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d, y?: <=2-d
    def cdf(
        self: _BaseDist2[npc.number],
        x: ToFloatStrictMax2D,
        y: ToFloatStrictMax2D | None = None,
        /,
        *,
        method: _CDFMethod | None = None,
    ) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d, y?: <=3-d
    def cdf(
        self: _BaseDistMax2[npc.number],
        x: onp.ToFloatStrict3D,
        y: ToFloatStrictMax3D | None = None,
        /,
        *,
        method: _CDFMethod | None = None,
    ) -> Float3D: ...
    @overload  # self: <=2-d, x: <=3-d, y: 3-d
    def cdf(
        self: _BaseDistMax2[npc.number], x: ToFloatStrictMax3D, y: onp.ToFloatStrict3D, /, *, method: _CDFMethod | None = None
    ) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d, y?: >=0-d
    def cdf(
        self: _BaseDist2[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d, y?: >=0-d
    def cdf(
        self: _BaseDist3[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d, y?: >=0-d
    def cdf(
        self: _BaseDist1[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d, y?: >=0-d
    def cdf(self, x: onp.ToFloatND, y: ToFloatMaxND | None = None, /, *, method: _CDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=0-d, y: >=1-d
    def cdf(  # ty:ignore[incompatible-method-override]
        self, x: ToFloatMaxND, y: onp.ToFloatND, /, *, method: _CDFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, x: 0-d  (workaround)
    def logcdf(
        self: _BaseDistribution[Any, JustAnyShape], x: onp.ToFloat, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> Any: ...
    @overload  # self: 0-d, x: 0-d
    def logcdf(
        self: _BaseDist0[npc.number], x: onp.ToFloat, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d
    def logcdf(
        self: _BaseDistribution[Any, _ShapeT1], x: onp.ToFloat, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d  (workaround)
    def logcdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], x: ToFloatMaxND, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d  (workaround)
    def logcdf(
        self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d
    def logcdf(
        self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict1D, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d
    def logcdf(
        self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict2D, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d
    def logcdf(
        self: _BaseDist2[npc.number], x: ToFloatStrictMax2D, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d
    def logcdf(
        self: _BaseDistMax2[npc.number], x: onp.ToFloatStrict3D, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d
    def logcdf(
        self: _BaseDist2[npc.number], x: ToFloatMaxND, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d
    def logcdf(
        self: _BaseDist3[npc.number], x: ToFloatMaxND, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d
    def logcdf(
        self: _BaseDist1[npc.number], x: ToFloatMaxND, y: None = None, /, *, method: _CDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d
    def logcdf(self, x: onp.ToFloatND, y: None = None, /, *, method: _CDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: 0-d, x: 0-d, y: 0-d
    def logcdf(
        self: _BaseDist0[npc.number], x: onp.ToFloat, y: onp.ToFloat, /, *, method: _CDFMethod | None = None
    ) -> _Complex: ...
    @overload  # self: T1-d, x: 0-d, y: 0-d
    def logcdf(
        self: _BaseDistribution[Any, _ShapeT1], x: onp.ToFloat, y: onp.ToFloat, /, *, method: _CDFMethod | None = None
    ) -> _ComplexND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d, y: >=0-d  (workaround)
    def logcdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], x: ToFloatMaxND, y: ToFloatMaxND, /, *, method: _CDFMethod | None = None
    ) -> _ComplexND[tuple[int, *tuple[Any, ...]]]: ...
    @overload  # self: <=1-d, x: ?-d, y: >=0-d  (workaround)
    def logcdf(
        self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, y: ToFloatMaxND, /, *, method: _CDFMethod | None = None
    ) -> onp.ArrayND[_Complex] | Any: ...
    @overload  # self: <=1-d, x: >=0-d, y: ?-d  (workaround)
    def logcdf(
        self: _BaseDistMax1[npc.number], x: ToFloatMaxND, y: _ToFloatAnyND, /, *, method: _CDFMethod | None = None
    ) -> onp.ArrayND[_Complex] | Any: ...
    @overload  # self: <=1-d, x: 1-d, y: <=1-d
    def logcdf(
        self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict1D, y: ToFloatStrictMax1D, /, *, method: _CDFMethod | None = None
    ) -> _ComplexND[_1D]: ...
    @overload  # self: <=1-d, x: <=1-d, y: 1-d
    def logcdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax1D, y: onp.ToFloatStrict1D, /, *, method: _CDFMethod | None = None
    ) -> _ComplexND[_1D]: ...
    @overload  # self: <=1-d, x: 2-d, y: <=2-d
    def logcdf(
        self: _BaseDistMax1[npc.number], x: onp.ToFloatStrict2D, y: ToFloatStrictMax2D, /, *, method: _CDFMethod | None = None
    ) -> _ComplexND[_2D]: ...
    @overload  # self: <=1-d, x: <=2-d, y: 2-d
    def logcdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax2D, y: onp.ToFloatStrict2D, /, *, method: _CDFMethod | None = None
    ) -> _ComplexND[_2D]: ...
    @overload  # self: 2-d, x: <=2-d, y: <=2-d
    def logcdf(
        self: _BaseDist2[npc.number], x: ToFloatStrictMax2D, y: ToFloatStrictMax2D, /, *, method: _CDFMethod | None = None
    ) -> _ComplexND[_2D]: ...
    @overload  # self: >=0-d, x: >=0-d, y: >=0-d
    def logcdf(  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]
        self, x: ToFloatMaxND, y: ToFloatMaxND, /, *, method: _CDFMethod | None = None
    ) -> onp.ArrayND[_Complex] | Any: ...

    #
    @override
    @overload  # self: ?-d, x: 0-d, y?: 0-d  (workaround)
    def ccdf(
        self: _BaseDistribution[Any, JustAnyShape],
        x: onp.ToFloat,
        y: onp.ToFloat | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Any: ...
    @overload  # self: 0-d, x: 0-d, y?: 0-d
    def ccdf(
        self: _BaseDist0[npc.number], x: onp.ToFloat, y: onp.ToFloat | None = None, /, *, method: _CCDFMethod | None = None
    ) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d, y?: 0-d
    def ccdf(
        self: _BaseDistribution[Any, _ShapeT1],
        x: onp.ToFloat,
        y: onp.ToFloat | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d, y?: >=0-d  (workaround)
    def ccdf(
        self: _BaseDistribution[Any, _JustAtLeast1D],
        x: ToFloatMaxND,
        y: ToFloatMaxND | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d, y?: >=0-d  (workaround)
    def ccdf(
        self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: >=0-d, y: ?-d  (workaround)
    def ccdf(
        self: _BaseDistMax1[npc.number], x: ToFloatMaxND, y: _ToFloatAnyND, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d, y?: <=1-d
    def ccdf(
        self: _BaseDistMax1[npc.number],
        x: onp.ToFloatStrict1D,
        y: ToFloatStrictMax1D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float1D: ...
    @overload  # self: <=1-d, x: <=1-d, y: 1-d
    def ccdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax1D, y: onp.ToFloatStrict1D, /, *, method: _CCDFMethod | None = None
    ) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d, y?: <=2-d
    def ccdf(
        self: _BaseDistMax1[npc.number],
        x: onp.ToFloatStrict2D,
        y: ToFloatStrictMax2D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float2D: ...
    @overload  # self: <=1-d, x: <=2-d, y: 2-d
    def ccdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax2D, y: onp.ToFloatStrict2D, /, *, method: _CCDFMethod | None = None
    ) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d, y?: <=2-d
    def ccdf(
        self: _BaseDist2[npc.number],
        x: ToFloatStrictMax2D,
        y: ToFloatStrictMax2D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d, y?: <=3-d
    def ccdf(
        self: _BaseDistMax2[npc.number],
        x: onp.ToFloatStrict3D,
        y: ToFloatStrictMax3D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float3D: ...
    @overload  # self: <=2-d, x: <=3-d, y: 3-d
    def ccdf(
        self: _BaseDistMax2[npc.number], x: ToFloatStrictMax3D, y: onp.ToFloatStrict3D, /, *, method: _CCDFMethod | None = None
    ) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d, y?: >=0-d
    def ccdf(
        self: _BaseDist2[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d, y?: >=0-d
    def ccdf(
        self: _BaseDist3[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d, y?: >=0-d
    def ccdf(
        self: _BaseDist1[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d, y?: >=0-d
    def ccdf(self, x: onp.ToFloatND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=0-d, y: >=1-d
    def ccdf(  # ty:ignore[incompatible-method-override]
        self, x: ToFloatMaxND, y: onp.ToFloatND, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, x: 0-d, y?: 0-d  (workaround)
    def logccdf(
        self: _BaseDistribution[Any, JustAnyShape],
        x: onp.ToFloat,
        y: onp.ToFloat | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Any: ...
    @overload  # self: 0-d, x: 0-d, y?: 0-d
    def logccdf(
        self: _BaseDist0[npc.number], x: onp.ToFloat, y: onp.ToFloat | None = None, /, *, method: _CCDFMethod | None = None
    ) -> np.float64: ...
    @overload  # self: T1-d, x: 0-d, y?: 0-d
    def logccdf(
        self: _BaseDistribution[Any, _ShapeT1],
        x: onp.ToFloat,
        y: onp.ToFloat | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, x: >=0-d, y?: >=0-d  (workaround)
    def logccdf(
        self: _BaseDistribution[Any, _JustAtLeast1D],
        x: ToFloatMaxND,
        y: ToFloatMaxND | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: ?-d, y?: >=0-d  (workaround)
    def logccdf(
        self: _BaseDistMax1[npc.number], x: _ToFloatAnyND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: >=0-d, y: ?-d  (workaround)
    def logccdf(
        self: _BaseDistMax1[npc.number], x: ToFloatMaxND, y: _ToFloatAnyND, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, x: 1-d, y?: <=1-d
    def logccdf(
        self: _BaseDistMax1[npc.number],
        x: onp.ToFloatStrict1D,
        y: ToFloatStrictMax1D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float1D: ...
    @overload  # self: <=1-d, x: <=1-d, y: 1-d
    def logccdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax1D, y: onp.ToFloatStrict1D, /, *, method: _CCDFMethod | None = None
    ) -> Float1D: ...
    @overload  # self: <=1-d, x: 2-d, y?: <=2-d
    def logccdf(
        self: _BaseDistMax1[npc.number],
        x: onp.ToFloatStrict2D,
        y: ToFloatStrictMax2D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float2D: ...
    @overload  # self: <=1-d, x: <=2-d, y: 2-d
    def logccdf(
        self: _BaseDistMax1[npc.number], x: ToFloatStrictMax2D, y: onp.ToFloatStrict2D, /, *, method: _CCDFMethod | None = None
    ) -> Float2D: ...
    @overload  # self: 2-d, x: <=2-d, y?: <=2-d
    def logccdf(
        self: _BaseDist2[npc.number],
        x: ToFloatStrictMax2D,
        y: ToFloatStrictMax2D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float2D: ...
    @overload  # self: <=2-d, x: 3-d, y?: <=3-d
    def logccdf(
        self: _BaseDistMax2[npc.number],
        x: onp.ToFloatStrict3D,
        y: ToFloatStrictMax3D | None = None,
        /,
        *,
        method: _CCDFMethod | None = None,
    ) -> Float3D: ...
    @overload  # self: <=2-d, x: <=3-d, y: 3-d
    def logccdf(
        self: _BaseDistMax2[npc.number], x: ToFloatStrictMax3D, y: onp.ToFloatStrict3D, /, *, method: _CCDFMethod | None = None
    ) -> Float3D: ...
    @overload  # self: 2-d, x: >=0-d, y?: >=0-d
    def logccdf(
        self: _BaseDist2[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float2ND: ...
    @overload  # self: 3-d, x: >=0-d, y?: >=0-d
    def logccdf(
        self: _BaseDist3[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float3ND: ...
    @overload  # self: 1-d, x: >=0-d, y?: >=0-d
    def logccdf(
        self: _BaseDist1[npc.number], x: ToFloatMaxND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=1-d, y?: >=0-d
    def logccdf(self, x: onp.ToFloatND, y: ToFloatMaxND | None = None, /, *, method: _CCDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, x: >=0-d, y: >=1-d
    def logccdf(  # ty:ignore[incompatible-method-override]
        self, x: ToFloatMaxND, y: onp.ToFloatND, /, *, method: _CCDFMethod | None = None
    ) -> _Float1ND: ...

    # NOTE: Apart from the `method` type, the signatures of `i[log]cdf` and `i[log]ccdf` are equivalent to those of `[log]pdf`
    @override
    @overload  # self: ?-d, p: 0-d  (workaround)
    def icdf(self: _BaseDistribution[Any, JustAnyShape], p: onp.ToFloat, /, *, method: _ICDFMethod | None = None) -> Any: ...
    @overload  # self: 0-d, p: 0-d
    def icdf(self: _BaseDist0[npc.number], p: onp.ToFloat, /, *, method: _ICDFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, p: 0-d
    def icdf(
        self: _BaseDistribution[Any, _ShapeT1], p: onp.ToFloat, /, *, method: _ICDFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, p: >=0-d  (workaround)
    def icdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, p: ?-d  (workaround)
    def icdf(self: _BaseDistMax1[npc.number], p: _ToFloatAnyND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, p: 1-d
    def icdf(self: _BaseDistMax1[npc.number], p: onp.ToFloatStrict1D, /, *, method: _ICDFMethod | None = None) -> Float1D: ...
    @overload  # self: <=1-d, p: 2-d
    def icdf(self: _BaseDistMax1[npc.number], p: onp.ToFloatStrict2D, /, *, method: _ICDFMethod | None = None) -> Float2D: ...
    @overload  # self: 2-d, p: <=2-d
    def icdf(self: _BaseDist2[npc.number], p: ToFloatStrictMax2D, /, *, method: _ICDFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, p: 3-d
    def icdf(self: _BaseDistMax2[npc.number], p: onp.ToFloatStrict3D, /, *, method: _ICDFMethod | None = None) -> Float3D: ...
    @overload  # self: 2-d, p: >=0-d
    def icdf(self: _BaseDist2[npc.number], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, p: >=0-d
    def icdf(self: _BaseDist3[npc.number], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, p: >=0-d
    def icdf(self: _BaseDist1[npc.number], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, p: >=1-d
    def icdf(  # ty:ignore[incompatible-method-override]
        self, p: onp.ToFloatND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, logp: 0-d  (workaround)
    def ilogcdf(
        self: _BaseDistribution[Any, JustAnyShape], logp: onp.ToFloat, /, *, method: _ICDFMethod | None = None
    ) -> Any: ...
    @overload  # self: 0-d, logp: 0-d
    def ilogcdf(self: _BaseDist0[npc.number], logp: onp.ToFloat, /, *, method: _ICDFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, logp: 0-d
    def ilogcdf(
        self: _BaseDistribution[Any, _ShapeT1], logp: onp.ToFloat, /, *, method: _ICDFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, logp: >=0-d  (workaround)
    def ilogcdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, logp: ?-d  (workaround)
    def ilogcdf(self: _BaseDistMax1[npc.number], logp: _ToFloatAnyND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, logp: 1-d
    def ilogcdf(
        self: _BaseDistMax1[npc.number], logp: onp.ToFloatStrict1D, /, *, method: _ICDFMethod | None = None
    ) -> Float1D: ...
    @overload  # self: <=1-d, logp: 2-d
    def ilogcdf(
        self: _BaseDistMax1[npc.number], logp: onp.ToFloatStrict2D, /, *, method: _ICDFMethod | None = None
    ) -> Float2D: ...
    @overload  # self: 2-d, logp: <=2-d
    def ilogcdf(self: _BaseDist2[npc.number], logp: ToFloatStrictMax2D, /, *, method: _ICDFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, logp: 3-d
    def ilogcdf(
        self: _BaseDistMax2[npc.number], logp: onp.ToFloatStrict3D, /, *, method: _ICDFMethod | None = None
    ) -> Float3D: ...
    @overload  # self: 2-d, logp: >=0-d
    def ilogcdf(self: _BaseDist2[npc.number], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, logp: >=0-d
    def ilogcdf(self: _BaseDist3[npc.number], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, logp: >=0-d
    def ilogcdf(self: _BaseDist1[npc.number], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, logp: >=1-d
    def ilogcdf(  # ty:ignore[incompatible-method-override]
        self, logp: onp.ToFloatND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, p: 0-d  (workaround)
    def iccdf(self: _BaseDistribution[Any, JustAnyShape], p: onp.ToFloat, /, *, method: _ICDFMethod | None = None) -> Any: ...
    @overload  # self: 0-d, p: 0-d
    def iccdf(self: _BaseDist0[npc.number], p: onp.ToFloat, /, *, method: _ICDFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, p: 0-d
    def iccdf(
        self: _BaseDistribution[Any, _ShapeT1], p: onp.ToFloat, /, *, method: _ICDFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, p: >=0-d  (workaround)
    def iccdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, p: ?-d  (workaround)
    def iccdf(self: _BaseDistMax1[npc.number], p: _ToFloatAnyND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, p: 1-d
    def iccdf(self: _BaseDistMax1[npc.number], p: onp.ToFloatStrict1D, /, *, method: _ICDFMethod | None = None) -> Float1D: ...
    @overload  # self: <=1-d, p: 2-d
    def iccdf(self: _BaseDistMax1[npc.number], p: onp.ToFloatStrict2D, /, *, method: _ICDFMethod | None = None) -> Float2D: ...
    @overload  # self: 2-d, p: <=2-d
    def iccdf(self: _BaseDist2[npc.number], p: ToFloatStrictMax2D, /, *, method: _ICDFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, p: 3-d
    def iccdf(self: _BaseDistMax2[npc.number], p: onp.ToFloatStrict3D, /, *, method: _ICDFMethod | None = None) -> Float3D: ...
    @overload  # self: 2-d, p: >=0-d
    def iccdf(self: _BaseDist2[npc.number], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, p: >=0-d
    def iccdf(self: _BaseDist3[npc.number], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, p: >=0-d
    def iccdf(self: _BaseDist1[npc.number], p: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, p: >=1-d
    def iccdf(  # ty:ignore[incompatible-method-override]
        self, p: onp.ToFloatND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...

    #
    @override
    @overload  # self: ?-d, logp: 0-d  (workaround)
    def ilogccdf(
        self: _BaseDistribution[Any, JustAnyShape], logp: onp.ToFloat, /, *, method: _ICDFMethod | None = None
    ) -> Any: ...
    @overload  # self: 0-d, logp: 0-d
    def ilogccdf(self: _BaseDist0[npc.number], logp: onp.ToFloat, /, *, method: _ICDFMethod | None = None) -> np.float64: ...
    @overload  # self: T1-d, logp: 0-d
    def ilogccdf(
        self: _BaseDistribution[Any, _ShapeT1], logp: onp.ToFloat, /, *, method: _ICDFMethod | None = None
    ) -> _FloatND[_ShapeT1]: ...
    @overload  # self: >=1-d, logp: >=0-d  (workaround)
    def ilogccdf(
        self: _BaseDistribution[Any, _JustAtLeast1D], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...
    @overload  # self: <=1-d, logp: ?-d  (workaround)
    def ilogccdf(self: _BaseDistMax1[npc.number], logp: _ToFloatAnyND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: <=1-d, logp: 1-d
    def ilogccdf(
        self: _BaseDistMax1[npc.number], logp: onp.ToFloatStrict1D, /, *, method: _ICDFMethod | None = None
    ) -> Float1D: ...
    @overload  # self: <=1-d, logp: 2-d
    def ilogccdf(
        self: _BaseDistMax1[npc.number], logp: onp.ToFloatStrict2D, /, *, method: _ICDFMethod | None = None
    ) -> Float2D: ...
    @overload  # self: 2-d, logp: <=2-d
    def ilogccdf(self: _BaseDist2[npc.number], logp: ToFloatStrictMax2D, /, *, method: _ICDFMethod | None = None) -> Float2D: ...
    @overload  # self: <=2-d, logp: 3-d
    def ilogccdf(
        self: _BaseDistMax2[npc.number], logp: onp.ToFloatStrict3D, /, *, method: _ICDFMethod | None = None
    ) -> Float3D: ...
    @overload  # self: 2-d, logp: >=0-d
    def ilogccdf(self: _BaseDist2[npc.number], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float2ND: ...
    @overload  # self: 3-d, logp: >=0-d
    def ilogccdf(self: _BaseDist3[npc.number], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float3ND: ...
    @overload  # self: 1-d, logp: >=0-d
    def ilogccdf(self: _BaseDist1[npc.number], logp: ToFloatMaxND, /, *, method: _ICDFMethod | None = None) -> _Float1ND: ...
    @overload  # self: >=0-d, logp: >=1-d
    def ilogccdf(  # ty:ignore[incompatible-method-override]
        self, logp: onp.ToFloatND, /, *, method: _ICDFMethod | None = None
    ) -> _Float1ND: ...

#
class UnivariateDistribution(_BaseDistribution[_XT_co, _ShapeT0_co], Generic[_XT_co, _ShapeT0_co]):
    __array_priority__: ClassVar = 1
    _parameterizations: ClassVar[Sequence[_Parameterization]]
    _not_implemented: Final[str]
    _original_parameters: dict[str, _XT_co | onp.ArrayND[_XT_co, _ShapeT0_co]]
    _variable: _Parameter

    def __init__(
        self,
        *,
        tol: float | npc.floating | _Null | None = ...,
        validation_policy: _ValidationPolicy = None,
        cache_policy: _CachePolicy = None,
        xp: ModuleType | None = None,
        dtype: onp.ToDType[_XT_co] | None = None,
        device: object = None,
        **parameters: onp.ToFloat | None,
    ) -> None: ...

    #
    def reset_cache(self) -> None: ...

    #
    @property
    def tol(self, /) -> float | Any: ...
    @tol.setter
    def tol(self, tol: float | npc.floating | _Null | None, /) -> None: ...

    #
    @property
    def cache_policy(self, /) -> _CachePolicy: ...
    @cache_policy.setter
    def cache_policy(self, cache_policy: _CachePolicy, /) -> None: ...

    #
    @property
    def validation_policy(self, /) -> _ValidationPolicy: ...
    @validation_policy.setter
    def validation_policy(self, validation_policy: _ValidationPolicy, /) -> None: ...

    #
    def plot(
        self,
        /,
        x: _PlotQuantity = "x",
        y: _PlotQuantity | None = None,
        *,
        t: tuple[_PlotQuantity, onp.ToFloat, onp.ToFloat] | None = None,
        ax: _AxesT | None = None,
    ) -> _AxesT: ...

    #
    def __neg__(self, /) -> _LinDist[Self, Any, _ShapeT0_co]: ...
    def __abs__(self, /) -> _FoldDist[Self, Any, _ShapeT0_co]: ...

    # NOTE: the type of `X + 1.0`, `X - 1.0`, `X * 1.0`, and `X / 1.0` is that of `-X`
    @overload
    def __add__[OutT](self: op.CanNeg[OutT], x: float, /) -> OutT: ...
    @overload
    def __add__(self, x: onp.ToFloat, /) -> _LinDist[Self, np.float64 | Any, _ShapeT0_co]: ...
    @overload
    def __add__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, x: onp.ArrayND[np.float64, ShapeT], /
    ) -> _LinDist[SelfT, np.float64, ShapeT]: ...
    @overload
    def __add__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, x: onp.ArrayND[npc.floating, ShapeT], /
    ) -> _LinDist[SelfT, np.float64 | Any, ShapeT]: ...
    @overload
    def __add__[SelfT: _Dist[onp.AtMost1D]](self: SelfT, x: onp.ToFloatStrict1D, /) -> _LinDist[SelfT, np.float64, _1D]: ...
    @overload
    def __add__[SelfT: _Dist[onp.AtMost2D]](self: SelfT, x: onp.ToFloatStrict2D, /) -> _LinDist[SelfT, np.float64, _2D]: ...
    @overload
    def __add__[SelfT: _Dist[onp.AtMost3D]](self: SelfT, x: onp.ToFloatStrict3D, /) -> _LinDist[SelfT, np.float64, _3D]: ...
    @overload
    def __add__(self, x: onp.ToFloatND, /) -> _LinDist[Self, np.float64, tuple[Any, ...]]: ...
    __radd__ = __add__

    #
    @overload
    def __sub__[OutT](self: op.CanNeg[OutT], lshift: float, /) -> OutT: ...
    @overload
    def __sub__(self, lshift: onp.ToFloat, /) -> _LinDist[Self, np.float64 | Any, _ShapeT0_co]: ...
    @overload
    def __sub__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, lshift: onp.ArrayND[np.float64, ShapeT], /
    ) -> _LinDist[SelfT, np.float64, ShapeT]: ...
    @overload
    def __sub__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, lshift: onp.ArrayND[npc.floating, ShapeT], /
    ) -> _LinDist[SelfT, np.float64 | Any, ShapeT]: ...
    @overload
    def __sub__[SelfT: _Dist[onp.AtMost1D]](self: SelfT, lshift: onp.ToFloatStrict1D, /) -> _LinDist[SelfT, np.float64, _1D]: ...
    @overload
    def __sub__[SelfT: _Dist[onp.AtMost2D]](self: SelfT, lshift: onp.ToFloatStrict2D, /) -> _LinDist[SelfT, np.float64, _2D]: ...
    @overload
    def __sub__[SelfT: _Dist[onp.AtMost3D]](self: SelfT, lshift: onp.ToFloatStrict3D, /) -> _LinDist[SelfT, np.float64, _3D]: ...
    @overload
    def __sub__(self, lshift: onp.ToFloatND, /) -> _LinDist[Self, np.float64, tuple[Any, ...]]: ...
    __rsub__ = __sub__

    #
    @overload
    def __mul__[OutT](self: op.CanNeg[OutT], scale: float, /) -> OutT: ...
    @overload
    def __mul__(self, scale: onp.ToFloat, /) -> _LinDist[Self, np.float64 | Any, _ShapeT0_co]: ...
    @overload
    def __mul__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, scale: onp.ArrayND[np.float64, ShapeT], /
    ) -> _LinDist[SelfT, np.float64, ShapeT]: ...
    @overload
    def __mul__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, scale: onp.ArrayND[npc.floating, ShapeT], /
    ) -> _LinDist[SelfT, np.float64 | Any, ShapeT]: ...
    @overload
    def __mul__[SelfT: _Dist[onp.AtMost1D]](self: SelfT, scale: onp.ToFloatStrict1D, /) -> _LinDist[SelfT, np.float64, _1D]: ...
    @overload
    def __mul__[SelfT: _Dist[onp.AtMost2D]](self: SelfT, scale: onp.ToFloatStrict2D, /) -> _LinDist[SelfT, np.float64, _2D]: ...
    @overload
    def __mul__[SelfT: _Dist[onp.AtMost3D]](self: SelfT, scale: onp.ToFloatStrict3D, /) -> _LinDist[SelfT, np.float64, _3D]: ...
    @overload
    def __mul__(self, scale: onp.ToFloatND, /) -> _LinDist[Self, np.float64, tuple[Any, ...]]: ...
    __rmul__ = __mul__

    #
    def __pow__(self, exp: onp.ToInt, /) -> MonotonicTransformedDistribution[Self, _ShapeT0_co]: ...
    def __rpow__(  # type: ignore[misc,unused-ignore]  # mypy false positive on `numpy<2.2`
        self, base: onp.ToFloat, /
    ) -> MonotonicTransformedDistribution[Self, _ShapeT0_co]: ...

    #
    @overload
    def __truediv__[OutT](self: op.CanNeg[OutT], iscale: float, /) -> OutT: ...
    @overload
    def __truediv__(self, iscale: onp.ToFloat, /) -> _LinDist[Self, np.float64 | Any, _ShapeT0_co]: ...
    @overload
    def __truediv__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, iscale: onp.ArrayND[np.float64, ShapeT], /
    ) -> _LinDist[SelfT, np.float64, ShapeT]: ...
    @overload
    def __truediv__[SelfT: _Dist[_0D], ShapeT: onp.AtLeast1D](
        self: SelfT, iscale: onp.ArrayND[npc.floating, ShapeT], /
    ) -> _LinDist[SelfT, np.float64 | Any, ShapeT]: ...
    @overload
    def __truediv__[SelfT: _Dist[onp.AtMost1D]](
        self: SelfT, iscale: onp.ToFloatStrict1D, /
    ) -> _LinDist[SelfT, np.float64, _1D]: ...
    @overload
    def __truediv__[SelfT: _Dist[onp.AtMost2D]](
        self: SelfT, iscale: onp.ToFloatStrict2D, /
    ) -> _LinDist[SelfT, np.float64, _2D]: ...
    @overload
    def __truediv__[SelfT: _Dist[onp.AtMost3D]](
        self: SelfT, iscale: onp.ToFloatStrict3D, /
    ) -> _LinDist[SelfT, np.float64, _3D]: ...
    @overload
    def __truediv__(self, iscale: onp.ToFloatND, /) -> _LinDist[Self, np.float64, tuple[Any, ...]]: ...

    #
    @overload
    def __rtruediv__(  # type: ignore[misc,unused-ignore]  # mypy false positive on `numpy<2.2`
        self, other: L[1], /
    ) -> MonotonicTransformedDistribution[Self, _ShapeT0_co]: ...
    @overload
    def __rtruediv__[FloatT: npc.floating, ShapeT: tuple[int, ...]](  # type: ignore[misc,unused-ignore]  # mypy false positive on `numpy<2.2`
        self: ContinuousDistribution[FloatT, ShapeT], other: float, /
    ) -> ContinuousDistribution[FloatT, ShapeT]: ...
    @overload
    def __rtruediv__(  # type: ignore[misc,unused-ignore]  # mypy false positive on `numpy<2.2`
        self, other: onp.ToFloat, /
    ) -> ContinuousDistribution[np.float64 | Any, _ShapeT0_co]: ...
    @overload
    def __rtruediv__(self, other: onp.ToFloatND, /) -> ContinuousDistribution[np.float64 | Any, tuple[Any, ...]]: ...

#
class ContinuousDistribution(UnivariateDistribution[_FloatT_co, _ShapeT_co], Generic[_FloatT_co, _ShapeT_co]):
    @override
    def __neg__(self, /) -> _LinDist[Self, _FloatT_co, _ShapeT_co]: ...
    @override
    def __abs__(self, /) -> _FoldDist[Self, _FloatT_co, _ShapeT_co]: ...

#
class DiscreteDistribution(UnivariateDistribution[_RealT_co, _ShapeT_co], Generic[_RealT_co, _ShapeT_co]): ...

#
class CircularDistribution(UnivariateDistribution[_XT_co, _ShapeT0_co], Generic[_XT_co, _ShapeT0_co]):
    @override
    def median[T](self: _HasPhantomParam[T], /, *, method: _MedianMethod | L["optimization"] | None = None) -> T: ...

    #
    @override
    @overload
    def moment(
        self: _BaseDist0[npc.number],
        /,
        order: onp.ToInt = 1,
        kind: L["raw", "central"] = "raw",
        *,
        method: _RMomentMethod | L["general"] | None = None,
    ) -> _Complex: ...
    @overload
    def moment(  # pyright:ignore[reportIncompatibleMethodOverride]
        self: _BaseDistribution[Any, _ShapeT1],
        /,
        order: onp.ToInt = 1,
        kind: L["raw", "central"] = "raw",
        *,
        method: _RMomentMethod | L["general"] | None = None,
    ) -> _ComplexND[_ShapeT1]: ...

# 7 years of asking and >400 upvotes, but still no higher-kinded typing support: https://github.com/python/typing/issues/548
class TransformedDistribution(ContinuousDistribution[_FloatT_co, _ShapeT_co], Generic[_DistT_co, _FloatT_co, _ShapeT_co]):
    _dist: _DistT_co  # readonly

    def __init__(
        self: _TransDist[ContinuousDistribution[_FloatT, _ShapeT], _FloatT, _ShapeT],  # nice trick, eh?
        X: _DistT_co,
        /,
        *args: Never,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...

class ShiftedScaledDistribution(
    TransformedDistribution[_DistT_co, _FloatT_co, _ShapeT_co], Generic[_DistT_co, _FloatT_co, _ShapeT_co]
):
    _loc_domain: ClassVar[_RealInterval] = ...
    _loc_param: ClassVar[_RealParameter] = ...
    _scale_domain: ClassVar[_RealInterval] = ...
    _scale_param: ClassVar[_RealParameter] = ...

    loc: _ParamField[_FloatT_co, _ShapeT_co]
    scale: _ParamField[_FloatT_co, _ShapeT_co]

class FoldedDistribution(TransformedDistribution[_DistT_co, _FloatT_co, _ShapeT_co], Generic[_DistT_co, _FloatT_co, _ShapeT_co]):
    @overload
    def __init__[DistT0: _Dist[_0D]](
        self: _FoldDist[DistT0, np.float64, _0D], X: DistT0, /, *args: Never, **kwargs: Unpack[_DistOpts]
    ) -> None: ...
    @overload
    def __init__[DistT1: _Dist[_1D]](
        self: _FoldDist[DistT1, np.float64, _1D], X: DistT1, /, *args: Never, **kwargs: Unpack[_DistOpts]
    ) -> None: ...
    @overload
    def __init__[DistT2: _Dist[_2D]](
        self: _FoldDist[DistT2, np.float64, _2D], X: DistT2, /, *args: Never, **kwargs: Unpack[_DistOpts]
    ) -> None: ...
    @overload
    def __init__[DistT3: _Dist[_3D]](
        self: _FoldDist[DistT3, np.float64, _3D], X: DistT3, /, *args: Never, **kwargs: Unpack[_DistOpts]
    ) -> None: ...
    @overload
    def __init__[DistT: _Dist[tuple[int, ...]]](
        self: _FoldDist[DistT, np.float64, _ND], X: DistT, /, *args: Never, **kwargs: Unpack[_DistOpts]
    ) -> None: ...

# without HKT there's no reasonable way tot determine the floating scalar type
class MonotonicTransformedDistribution(
    TransformedDistribution[_DistT_co, np.float64, _ShapeT_co], Generic[_DistT_co, _ShapeT_co]
):
    _g: Final[_Elementwise[np.float64]]
    _h: Final[_Elementwise[np.float64]]
    _dh: Final[_Elementwise[np.float64]]
    _logdh: Final[_Elementwise[np.float64]]
    _increasing: Final[bool]
    _repr_pattern: Final[str]
    _str_pattern: Final[str]

    def __init__(
        self: MonotonicTransformedDistribution[_CDist[_ShapeT], _ShapeT],
        X: _DistT_co,
        /,
        *args: Never,
        g: _Elementwise[np.float64],
        h: _Elementwise[np.float64],
        dh: _Elementwise[np.float64],
        logdh: _Elementwise[np.float64] | None = None,
        increasing: bool = True,
        repr_pattern: str | None = None,
        str_pattern: str | None = None,
        **kwargs: Unpack[_DistOpts],
    ) -> None: ...
