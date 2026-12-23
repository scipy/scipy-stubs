import abc
import types
from collections.abc import Mapping, Sequence, Set as AbstractSet
from typing import Any, Final, Generic, Literal as L, Self, overload, override
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._lib._array_api import _XPSphinxCapability

###

type _Real = npc.floating | npc.integer

type _ND = tuple[int, ...]

type _DomainRegion = L["domain", "typical"]
type _DomainDrawType = L["in", "out", "on", "nan"]

type _ParamValues = Mapping[str, onp.ToFloat | onp.ToFloatND]

type _ToDomain = tuple[onp.ToFloat | str, onp.ToFloat | str]
type _DrawProportions = tuple[onp.ToFloat, onp.ToFloat, onp.ToFloat, onp.ToFloat]

_XT_co = TypeVar("_XT_co", bound=npc.number, default=np.float64, covariant=True)
_IntT_co = TypeVar("_IntT_co", bound=npc.integer, default=npc.integer, covariant=True)
_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=np.float64, covariant=True)
_RealT_co = TypeVar("_RealT_co", bound=_Real, default=np.float64 | npc.integer, covariant=True)

###

_SKIP_ALL: Final = "skip_all"
_NO_CACHE: Final = "no_cache"

rv_capabilities: Final[dict[str, _XPSphinxCapability]] = ...

class _Domain(abc.ABC, Generic[_XT_co]):
    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...

    # NOTE: This is a `ClassVar[dict[str, float]]` that's overridden as instance attribute in `_SimpleDomain`.
    # https://githubcom/scipy/scipy/pull/22139
    symbols: Mapping[str, str] = ...

    @override
    @abc.abstractmethod
    def __str__(self, /) -> str: ...
    @abc.abstractmethod
    def contains(self, /, x: onp.ArrayND[Any]) -> onp.ArrayND[np.bool]: ...
    @abc.abstractmethod
    def draw(self, /, n: int) -> onp.ArrayND[_XT_co]: ...
    @abc.abstractmethod
    def get_numerical_endpoints(self, /, x: _ParamValues) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...

class _Interval(_Domain[_XT_co], Generic[_XT_co]):  # pyrefly: ignore[implicit-abstract-class]
    @override
    @abc.abstractmethod
    def __str__(self, /) -> str: ...

    #
    def __init__(self, /, endpoints: _ToDomain = ..., inclusive: tuple[bool, bool] = (False, False)) -> None: ...
    @override
    def get_numerical_endpoints(  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-param-name-override] # ty: ignore[lost-keyword-for-regular-parameter]
        self, /, parameter_values: _ParamValues
    ) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @override
    def contains(  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[lost-keyword-for-regular-parameter]
        self, /, item: onp.ArrayND[_Real], parameter_values: _ParamValues | None = None
    ) -> onp.ArrayND[np.bool]: ...
    @override
    def draw(  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
        self,
        /,
        n: int,
        type_: _DomainDrawType,
        min: onp.ArrayND[_Real],
        max: onp.ArrayND[_Real],
        squeezed_base_shape: _ND,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[_XT_co]: ...
    def define_parameters(self, /, *parameters: _Parameter) -> None: ...

class _RealInterval(_Interval[_FloatT_co], Generic[_FloatT_co]):
    @override  # https://github.com/astral-sh/ruff/issues/18372
    def __str__(self, /) -> str: ...  # ruff: ignore[str-or-repr-defined-in-stub]

class _IntegerInterval(_Interval[_IntT_co], Generic[_IntT_co]):
    @override  # https://github.com/astral-sh/ruff/issues/18372
    def __str__(self, /) -> str: ...  # ruff: ignore[str-or-repr-defined-in-stub]

type _ValidateOut0D[RealT: _Real] = tuple[RealT, np.dtype[RealT], onp.Array0D[np.bool]]
type _ValidateOutND[RealT: _Real, ShapeT: onp.AtLeast1D] = tuple[
    onp.ArrayND[RealT, ShapeT],
    np.dtype[RealT],
    onp.ArrayND[np.bool, ShapeT],
]  # fmt: skip

#
class _Parameter(abc.ABC, Generic[_RealT_co]):
    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...
    #
    def __init__(
        self, /, name: str, *, domain: _Domain, symbol: str | None = None, typical: _Domain | _ToDomain | None = None
    ) -> None: ...
    #
    @overload
    @abc.abstractmethod
    def validate(self, /, arr: onp.ToFloat) -> _ValidateOut0D[_RealT_co]: ...
    @overload
    @abc.abstractmethod
    def validate(self, /, arr: onp.ToFloatND) -> _ValidateOutND[_RealT_co, tuple[Any, ...]]: ...
    #
    def draw(
        self,
        /,
        size: _ND | None = None,
        *,
        rng: onp.random.ToRNG | None = None,
        region: _DomainRegion = "domain",
        proportions: _DrawProportions | None = None,
        parameter_values: _ParamValues | None = None,
    ) -> onp.ArrayND[_RealT_co]: ...

class _RealParameter(_Parameter[_FloatT_co], Generic[_FloatT_co]):
    @override  # type: ignore[override]
    @overload
    # pyrefly: ignore[bad-override]
    def validate(self, /, arr: onp.ToFloat, parameter_values: _ParamValues) -> _ValidateOut0D[_FloatT_co]: ...
    @overload
    def validate(self, /, arr: onp.ToFloatND, parameter_values: _ParamValues) -> _ValidateOutND[_FloatT_co, tuple[Any, ...]]: ...  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]

class _Parameterization:
    parameters: Final[Mapping[str, _Parameter]]

    def __init__(self, /, *parameters: _Parameter) -> None: ...
    def __len__(self, /) -> int: ...
    def copy(self, /) -> Self: ...
    def matches(self, /, parameters: AbstractSet[str]) -> bool: ...
    def validation(self, /, parameter_values: Mapping[str, _Parameter]) -> tuple[onp.ArrayND[np.bool], np.dtype[np.float64]]: ...
    def draw(
        self,
        /,
        sizes: _ND | Sequence[_ND] | None = None,
        rng: onp.random.ToRNG | None = None,
        proportions: _DrawProportions | None = None,
        region: _DomainRegion = "domain",
    ) -> dict[str, onp.ArrayND[np.float64]]: ...
