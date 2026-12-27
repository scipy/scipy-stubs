from collections.abc import Callable, Sequence
from typing import Any, Generic, Literal, NamedTuple, Protocol, Self, overload, type_check_only
from typing_extensions import TypeVar, disjoint_base

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

import scipy.stats as stats
from scipy._typing import AnyShape

__all__ = ["DiscreteAliasUrn", "NumericalInversePolynomial", "TransformedDensityRejection", "UNURANError"]

type _ToFloat0D = onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]

@type_check_only
class _HasPMF(Protocol):
    @property
    def pmf(self, /) -> Callable[..., _ToFloat0D]: ...

@type_check_only
class _HasPDF(Protocol):
    @property
    def pdf(self, /) -> Callable[..., _ToFloat0D]: ...

@type_check_only
class _HasLogPDF(Protocol):
    @property
    def logpdf(self, /) -> Callable[..., _ToFloat0D]: ...

@type_check_only
class _HasCDF(Protocol):
    @property
    def cdf(self, /) -> Callable[..., _ToFloat0D]: ...

@type_check_only
class _TDRDist(_HasPDF, Protocol):
    @property
    def dpdf(self, /) -> Callable[..., _ToFloat0D]: ...

@type_check_only
class _PPFMethodMixin:
    @overload
    def ppf(self, /, u: onp.ToFloat) -> np.float64: ...
    @overload
    def ppf(self, /, u: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...

_ScalarT_co = TypeVar("_ScalarT_co", bound=np.float64 | np.int32, default=np.float64 | np.int32, covariant=True)

###

class UNURANError(RuntimeError): ...

class UError(NamedTuple):
    max_error: float
    mean_absolute_error: float

@disjoint_base
class Method(Generic[_ScalarT_co]):
    @overload
    def rvs(self: Method[np.int32], /, size: None = None, random_state: onp.random.ToRNG | None = None) -> int: ...
    @overload
    def rvs(self: Method[np.float64], /, size: None = None, random_state: onp.random.ToRNG | None = None) -> float: ...
    @overload
    def rvs(self, /, size: AnyShape, random_state: onp.random.ToRNG | None = None) -> onp.ArrayND[_ScalarT_co]: ...

    #
    def set_random_state(self, /, random_state: onp.random.ToRNG | None = None) -> None: ...

@disjoint_base
class TransformedDensityRejection(Method[np.float64]):
    def __new__(
        cls,
        dist: _TDRDist,
        *,
        mode: float | None = None,
        center: float | None = None,
        domain: Sequence[onp.ToFloat] | None = None,
        c: float = -0.5,
        construction_points: int | onp.ToFloatND = 30,
        use_dars: bool = True,
        max_squeeze_hat_ratio: float = 0.99,
        random_state: onp.random.ToRNG | None = None,
    ) -> Self: ...

    #
    @property
    def hat_area(self, /) -> float: ...
    @property
    def squeeze_hat_ratio(self, /) -> float: ...
    @property
    def squeeze_area(self, /) -> float: ...

    #
    @overload
    def ppf_hat(self, /, u: onp.ToFloat) -> np.float64: ...
    @overload
    def ppf_hat(self, /, u: onp.ToArrayND) -> onp.ArrayND[np.float64]: ...

class SimpleRatioUniforms(Method[np.float64]):
    def __new__(
        cls,
        dist: _HasPDF,
        *,
        mode: float | None = None,
        pdf_area: float = 1,
        domain: Sequence[onp.ToFloat] | None = None,
        cdf_at_mode: float | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> Self: ...

class NumericalInversePolynomial(_PPFMethodMixin, Method[np.float64]):
    def __new__(
        cls,
        dist: _HasPDF | _HasLogPDF,
        *,
        mode: float | None = None,
        center: float | None = None,
        domain: Sequence[onp.ToFloat] | None = None,
        order: int = 5,
        u_resolution: float = 1e-10,
        random_state: onp.random.ToRNG | None = None,
    ) -> Self: ...

    #
    @property
    def intervals(self, /) -> int: ...

    #
    @overload
    def cdf(self, /, x: onp.ToFloat) -> np.float64: ...
    @overload
    def cdf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...

    #
    def u_error(self, /, sample_size: int = 100_000) -> UError: ...

    #
    @overload
    def qrvs(self, /, size: None = None, d: Literal[1] | None = None, qmc_engine: None = None) -> np.float64: ...
    @overload
    def qrvs(
        self, /, size: None = None, d: int | None = None, qmc_engine: stats.qmc.QMCEngine | None = None
    ) -> onp.Array1D[np.float64] | Any: ...
    @overload
    def qrvs(
        self, /, size: AnyShape, d: int | None = None, qmc_engine: stats.qmc.QMCEngine | None = None
    ) -> onp.ArrayND[np.float64]: ...

@disjoint_base
class NumericalInverseHermite(_PPFMethodMixin, Method[np.float64]):
    def __new__(
        cls,
        dist: _HasCDF,
        *,
        domain: Sequence[onp.ToFloat] | None = None,
        order: int = 3,
        u_resolution: float = 1e-12,
        construction_points: onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> Self: ...

    #
    @property
    def intervals(self, /) -> int: ...
    @property
    def midpoint_error(self, /) -> float: ...

    #
    def u_error(self, /, sample_size: int = 100_000) -> UError: ...

    #
    @overload
    def qrvs(self, /, size: None = None, d: Literal[1] | None = None, qmc_engine: None = None) -> np.float64: ...
    @overload
    def qrvs(
        self, /, size: None = None, d: int | None = None, qmc_engine: stats.qmc.QMCEngine | None = None
    ) -> onp.Array1D[np.float64] | Any: ...
    @overload
    def qrvs(
        self, /, size: AnyShape, d: int | None = None, qmc_engine: stats.qmc.QMCEngine | None = None
    ) -> onp.ArrayND[np.float64]: ...

@disjoint_base
class DiscreteAliasUrn(Method[np.int32]):
    def __new__(
        cls,
        dist: onp.ToFloat1D | _HasPMF,
        *,
        domain: Sequence[onp.ToFloat] | None = None,
        urn_factor: float = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> Self: ...

@disjoint_base
class DiscreteGuideTable(_PPFMethodMixin, Method[np.int32]):
    def __new__(
        cls,
        dist: onp.ToFloat1D | _HasPMF,
        *,
        domain: Sequence[onp.ToFloat] | None = None,
        guide_factor: float = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> Self: ...
