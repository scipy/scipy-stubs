# there are `overload-overlap` false positives on `numpy<2.1` that can't selectively be ignored or worked around
# mypy: disable-error-code=overload-overlap

import types
from collections.abc import Sequence
from typing import Any, ClassVar, Final, Generic, Literal, Never, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._covariance import _PSD, Covariance
from scipy._typing import ShapeND

__all__ = [
    "dirichlet",
    "dirichlet_multinomial",
    "invwishart",
    "matrix_normal",
    "matrix_t",
    "multinomial",
    "multivariate_hypergeom",
    "multivariate_normal",
    "multivariate_t",
    "normal_inverse_gamma",
    "ortho_group",
    "random_correlation",
    "random_table",
    "special_ortho_group",
    "uniform_direction",
    "unitary_group",
    "vonmises_fisher",
    "wishart",
]

###

type _ToFloatMax2D = onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D
type _ToJustFloat = float | npc.floating

type _Array1ND[ScalarT: np.generic] = onp.Array[tuple[int, *tuple[Any, ...]], ScalarT]
type _Array2ND[ScalarT: np.generic] = onp.Array[tuple[int, int, *tuple[Any, ...]], ScalarT]
type _Array3ND[ScalarT: np.generic] = onp.Array[tuple[int, int, int, *tuple[Any, ...]], ScalarT]

type _RealCovariance = Covariance[npc.floating | npc.integer]
type _AsCov = _RealCovariance | onp.ToFloat2D
type _ToCov = _AsCov | onp.ToFloat | onp.ToFloat1D

type _ToIntStrict1D = onp.ToArrayStrict1D[int, npc.integer]
type _ToIntStrict2D = onp.ToArrayStrict2D[int, npc.integer]
type _ToIntStrict3D = onp.ToArrayStrict3D[int, npc.integer]
type _ToInt1D = onp.ToArray1D[int, npc.integer]
type _ToIntND = onp.ToArrayND[int, npc.integer]
type _ToIntStrict12D = _ToIntStrict1D | _ToIntStrict2D
type _ToIntStrict123D = _ToIntStrict1D | _ToIntStrict2D | _ToIntStrict3D
type _ToIntStrictMax1D = onp.ToJustInt | _ToIntStrict1D
type _ToIntStrictMax2D = onp.ToJustInt | _ToIntStrict1D | _ToIntStrict2D
type _ToIntMaxND = onp.ToJustInt | _ToIntND
type _ToJustIntMaxND = onp.ToJustInt | onp.ToJustIntND

type _ToFloatStrict1D = onp.ToArrayStrict1D[float, npc.floating]
type _ToFloatStrict2D = onp.ToArrayStrict2D[float, npc.floating]
type _ToFloatStrict3D = onp.ToArrayStrict3D[float, npc.floating]
type _ToFloatStrict12D = _ToFloatStrict1D | _ToFloatStrict2D
type _ToFloatStrict123D = _ToFloatStrict1D | _ToFloatStrict2D | _ToFloatStrict3D
type _ToFloatMaxND = onp.ToFloat | onp.ToFloatND
type _ToFloatStrictMax1D = onp.ToFloat | onp.ToFloatStrict1D
type _ToFloatStrictMax2D = onp.ToFloat | onp.ToFloatStrict1D | onp.ToFloatStrict2D
type _ToFloatStrictMax3D = onp.ToFloat | onp.ToFloatStrict1D | onp.ToFloatStrict2D | onp.ToFloatStrict3D

type _ToRealStrict1D = onp.ToArrayStrict1D[float, npc.floating | npc.integer]
type _ToRealStrict2D = onp.ToArrayStrict2D[float, npc.floating | npc.integer]
type _ToRealStrict3D = onp.ToArrayStrict3D[float, npc.floating | npc.integer]
type _ToRealStrict12D = _ToRealStrict1D | _ToRealStrict2D
type _ToRealStrict123D = _ToRealStrict1D | _ToRealStrict2D | _ToRealStrict3D

# workaround for https://github.com/microsoft/pyright/issues/10232
type _JustAnyShape = tuple[Never, Never, Never, Never]
type _ToIntJustND = onp.ArrayND[npc.integer, _JustAnyShape]
type _ToFloatJustND = onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape]

type _ToSize1D = onp.ToJustInt | tuple[SupportsIndex]
type _ToSize2D = tuple[SupportsIndex, SupportsIndex]
type _ToSize3ND = tuple[SupportsIndex, SupportsIndex, SupportsIndex, *tuple[SupportsIndex, ...]]
type _ToSizeND = SupportsIndex | Sequence[SupportsIndex] | onp.ToJustInt1D

# workaround for a strange bug in pyright's overlapping overload detection with `numpy<2.1`
type _WorkaroundForPyright = tuple[int] | tuple[Any, ...]

_ScalarT_co = TypeVar("_ScalarT_co", bound=np.generic, default=np.float64, covariant=True)

# TODO(@jorenham): rename as {}T_co
_RVG_co = TypeVar("_RVG_co", bound=multi_rv_generic, default=multi_rv_generic, covariant=True)
_RVF_co = TypeVar("_RVF_co", bound=multi_rv_frozen, covariant=True)

_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=ShapeND, covariant=True)
# the type of a single realization: a scalar if `dim == 1`, and 2d otherwise
_F64T_co = TypeVar("_F64T_co", bound=np.float64 | onp.Array2D[np.float64], default=onp.Array2D[np.float64] | Any, covariant=True)

@type_check_only
class rng_mixin:
    @property
    def random_state(self, /) -> onp.random.RNG: ...
    @random_state.setter
    def random_state(self, /, seed: onp.random.ToRNG | None) -> None: ...

###

class multi_rv_generic(rng_mixin):
    def __init__(self, /, seed: onp.random.ToRNG | None = None) -> None: ...
    def _get_random_state(self, /, random_state: onp.random.ToRNG | None) -> onp.random.RNG: ...

class multi_rv_frozen(rng_mixin, Generic[_RVG_co]):
    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...

    _dist: _RVG_co

class multivariate_normal_gen(multi_rv_generic):
    @overload  # 0d?, 0d
    def __call__(
        self,
        /,
        mean: onp.ToFloat | None = None,
        cov: onp.ToFloat = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        *,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> multivariate_normal_frozen[tuple[()]]: ...
    @overload  # 1d, 0d|1d|2d
    def __call__(
        self,
        /,
        mean: onp.ToFloat1D,
        cov: _ToFloatMax2D = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        *,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> multivariate_normal_frozen[tuple[int]]: ...
    @overload  # None, 2d (positional)
    def __call__(
        self,
        /,
        mean: onp.ToFloat | onp.ToFloat1D | None,
        cov: onp.ToFloat2D,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        *,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> multivariate_normal_frozen[tuple[int]]: ...
    @overload  # None, 2d (keyword)
    def __call__(
        self,
        /,
        mean: None = None,
        *,
        cov: onp.ToFloat2D,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> multivariate_normal_frozen[tuple[int]]: ...
    @overload  # ?d, Covariance  (positional)
    def __call__(
        self,
        /,
        mean: onp.ToFloat | onp.ToFloat1D | None,
        cov: _RealCovariance,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        *,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> multivariate_normal_frozen[tuple[int, int]]: ...
    @overload  # ?d, Covariance  (keyword)
    def __call__(
        self,
        /,
        mean: None = None,
        *,
        cov: _RealCovariance,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> multivariate_normal_frozen[tuple[int, int]]: ...

    #
    @overload  # 0d
    def logpdf(
        self, /, x: onp.ToFloat, mean: onp.ToFloat | onp.ToFloat1D | None = None, cov: _ToCov = 1, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # ?d, mean: 0d, cov: 0d  (workaround)
    def logpdf(
        self, /, x: _ToFloatJustND, mean: onp.ToFloat | None = None, cov: onp.ToFloat = 1, allow_singular: bool = False
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d  (workaround)
    def logpdf(
        self, /, x: _ToFloatJustND, mean: onp.ToFloat | onp.ToFloat1D | None = None, cov: _ToCov = 1, allow_singular: bool = False
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, mean: 0d, cov: 0d
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat | None = None, cov: onp.ToFloat = 1, allow_singular: bool = False
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, cov: 2d  (positional)
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat | onp.ToFloat1D | None, cov: _AsCov, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # 1d, cov: 2d  (keyword)
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat1D | None = None, *, cov: _AsCov, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # 1d, mean: 1d
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat1D, cov: _ToCov = 1, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # 2d
    def logpdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def logpdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpdf(
        self, /, x: onp.ToFloatND, mean: onp.ToFloat | onp.ToFloat1D | None = None, cov: _ToCov = 1, allow_singular: bool = False
    ) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # 0d
    def pdf(
        self, /, x: onp.ToFloat, mean: onp.ToFloat | onp.ToFloat1D | None = None, cov: _ToCov = 1, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # ?d, mean: 0d, cov: 0d  (workaround)
    def pdf(
        self, /, x: _ToFloatJustND, mean: onp.ToFloat | None = None, cov: onp.ToFloat = 1, allow_singular: bool = False
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d  (workaround)
    def pdf(
        self, /, x: _ToFloatJustND, mean: onp.ToFloat | onp.ToFloat1D | None = None, cov: _ToCov = 1, allow_singular: bool = False
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, mean: 0d, cov: 0d
    def pdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat | None = None, cov: onp.ToFloat = 1, allow_singular: bool = False
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, cov: 2d  (positional)
    def pdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat | onp.ToFloat1D | None, cov: _AsCov, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # 1d, cov: 2d  (keyword)
    def pdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat1D | None = None, *, cov: _AsCov, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # 1d, mean: 1d
    def pdf(
        self, /, x: onp.ToFloatStrict1D, mean: onp.ToFloat1D, cov: _ToCov = 1, allow_singular: bool = False
    ) -> np.float64: ...
    @overload  # 2d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pdf(
        self, /, x: onp.ToFloatND, mean: onp.ToFloat | onp.ToFloat1D | None = None, cov: _ToCov = 1, allow_singular: bool = False
    ) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # 0d
    def logcdf(
        self,
        /,
        x: onp.ToFloat,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # ?d, mean: 0d, cov: 0d  (workaround)
    def logcdf(
        self,
        /,
        x: _ToFloatJustND,
        mean: onp.ToFloat | None = None,
        cov: onp.ToFloat = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d  (workaround)
    def logcdf(
        self,
        /,
        x: _ToFloatJustND,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, mean: 0d, cov: 0d
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat | None = None,
        cov: onp.ToFloat = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, cov: 2d  (positional)
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat | onp.ToFloat1D | None,
        cov: _AsCov,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 1d, cov: 2d  (keyword)
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat1D | None = None,
        *,
        cov: _AsCov,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 1d, mean: 1d
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat1D,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 2d
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | onp.ToFloat3D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logcdf(
        self,
        /,
        x: onp.ToFloatND,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logcdf`
    @overload  # 0d
    def cdf(
        self,
        /,
        x: onp.ToFloat,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # ?d, mean: 0d, cov: 0d  (workaround)
    def cdf(
        self,
        /,
        x: _ToFloatJustND,
        mean: onp.ToFloat | None = None,
        cov: onp.ToFloat = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d  (workaround)
    def cdf(
        self,
        /,
        x: _ToFloatJustND,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, mean: 0d, cov: 0d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat | None = None,
        cov: onp.ToFloat = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, cov: 2d  (positional)
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat | onp.ToFloat1D | None,
        cov: _AsCov,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 1d, cov: 2d  (keyword)
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat1D | None = None,
        *,
        cov: _AsCov,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 1d, mean: 1d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        mean: onp.ToFloat1D,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 2d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | onp.ToFloat3D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def cdf(
        self,
        /,
        x: onp.ToFloatND,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    # NOTE: `size` is assumed to be > 1, unless it's the literal `1`
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat | None = None,
        cov: onp.ToFloat = 1,
        size: Literal[1] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat | onp.ToFloat1D | None,
        cov: _AsCov,
        size: _ToSizeND | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat1D | None = None,
        *,
        cov: _AsCov,
        size: _ToSizeND | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        size: Literal[1] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat | onp.ToFloat1D | None,
        cov: _ToCov,
        size: _ToSizeND,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        *,
        size: _ToSizeND,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...

    #
    def entropy(self, /, mean: onp.ToFloat | onp.ToFloat1D | None = None, cov: _ToCov = 1) -> np.float64: ...

    #
    def fit(
        self,
        /,
        x: onp.ToFloatND,
        fix_mean: onp.ToFloat | onp.ToFloat1D | None = None,
        fix_cov: onp.ToFloat1D | onp.ToFloat2D | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.Array2D[np.float64]]: ...

    #
    @overload  # 0d
    def marginal(
        self,
        dimensions: int | npc.integer,
        mean: onp.ToFloat | onp.ToFloat1D | None = None,
        cov: _ToCov = 1,
        allow_singular: bool = False,
    ) -> multivariate_normal_frozen[tuple[()]]: ...
    @overload  # 1d, mean: 0d, cov: 0d
    def marginal(
        self, dimensions: _ToInt1D, mean: onp.ToFloat | None = None, cov: onp.ToFloat = 1, allow_singular: bool = False
    ) -> multivariate_normal_frozen[tuple[()]]: ...
    @overload  # 1d, cov: 2d  (positional)
    def marginal(
        self, dimensions: _ToInt1D, mean: onp.ToFloat | onp.ToFloat1D | None, cov: _AsCov, allow_singular: bool = False
    ) -> multivariate_normal_frozen[tuple[int]]: ...
    @overload  # 1d, cov: 2d  (keyword)
    def marginal(
        self, dimensions: _ToInt1D, mean: onp.ToFloat1D | None = None, *, cov: _AsCov, allow_singular: bool = False
    ) -> multivariate_normal_frozen[tuple[int]]: ...
    @overload  # 1d, mean: 1d
    def marginal(
        self, dimensions: _ToInt1D, mean: onp.ToFloat1D, cov: _ToCov = 1, allow_singular: bool = False
    ) -> multivariate_normal_frozen[tuple[int]]: ...

#
# `_ShapeT_co` is the shape-type of `rvs()`: 0d, 1d, or 2d if `cov` is a `Covariance`
class multivariate_normal_frozen(multi_rv_frozen[multivariate_normal_gen], Generic[_ShapeT_co]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment] # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-attribute-override]

    dim: Final[int]
    allow_singular: Final[bool]
    maxpts: Final[int]
    abseps: Final[float]
    releps: Final[float]
    cov_object: Final[Covariance[np.float64]]
    mean: Final[onp.Array1D[np.float64]]

    @property
    def cov(self, /) -> onp.Array2D[np.float64]: ...

    #
    @overload  # 0d?, 0d
    def __init__(
        self: multivariate_normal_frozen[tuple[()]],
        /,
        mean: onp.ToFloat | None = None,
        cov: onp.ToFloat = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> None: ...
    @overload  # 1d, 0d|1d|2d
    def __init__(
        self: multivariate_normal_frozen[tuple[int]],
        /,
        mean: onp.ToFloat1D,
        cov: _ToFloatMax2D = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> None: ...
    @overload  # None, 2d (positional)
    def __init__(
        self: multivariate_normal_frozen[tuple[int]],
        /,
        mean: onp.ToFloat | None,
        cov: onp.ToFloat2D,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> None: ...
    @overload  # None, 2d (keyword)
    def __init__(
        self: multivariate_normal_frozen[tuple[int]],
        /,
        mean: None = None,
        *,
        cov: onp.ToFloat2D,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> None: ...
    @overload  # ?d, Covariance  (positional)
    def __init__(
        self: multivariate_normal_frozen[tuple[int, int]],
        /,
        mean: onp.ToFloat | onp.ToFloat1D | None,
        cov: _RealCovariance,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> None: ...
    @overload  # ?d, Covariance  (keyword)
    def __init__(
        self: multivariate_normal_frozen[tuple[int, int]],
        /,
        mean: None = None,
        *,
        cov: _RealCovariance,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
        maxpts: int | None = None,
        abseps: float = 1e-5,
        releps: float = 1e-5,
    ) -> None: ...

    # NOTE: A 1d `x` is usually a single point, and an `x` of unknown rank usually contains several points.
    @overload  # ?d, 0d
    def logpdf(self, /, x: onp.ToFloat) -> np.float64: ...
    @overload  # ?d, ?d  (workaround)
    def logpdf(self: multivariate_normal_frozen[_JustAnyShape], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def logpdf(self: multivariate_normal_frozen[_JustAnyShape], /, x: onp.ToFloatStrict1D) -> np.float64 | Any: ...
    @overload  # 0d, ?d  (workaround)
    def logpdf(self: multivariate_normal_frozen[tuple[()]], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64]: ...
    @overload  # 0d, 1d
    def logpdf(self: multivariate_normal_frozen[tuple[()]], /, x: onp.ToFloatStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, ?d  (workaround)
    def logpdf(self, /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # >0d, 1d
    def logpdf(self: multivariate_normal_frozen[onp.AtLeast1D], /, x: onp.ToFloatStrict1D) -> np.float64: ...
    @overload  # ?d, 2d
    def logpdf(self, /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, 3d
    def logpdf(self, /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpdf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # ?d, 0d
    def pdf(self, /, x: onp.ToFloat) -> np.float64: ...
    @overload  # ?d, ?d  (workaround)
    def pdf(self: multivariate_normal_frozen[_JustAnyShape], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def pdf(self: multivariate_normal_frozen[_JustAnyShape], /, x: onp.ToFloatStrict1D) -> np.float64 | Any: ...
    @overload  # 0d, ?d  (workaround)
    def pdf(self: multivariate_normal_frozen[tuple[()]], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64]: ...
    @overload  # 0d, 1d
    def pdf(self: multivariate_normal_frozen[tuple[()]], /, x: onp.ToFloatStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, ?d  (workaround)
    def pdf(self, /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # >0d, 1d
    def pdf(self: multivariate_normal_frozen[onp.AtLeast1D], /, x: onp.ToFloatStrict1D) -> np.float64: ...
    @overload  # ?d, 2d
    def pdf(self, /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, 3d
    def pdf(self, /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pdf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # ?d, 0d
    def logcdf(
        self, /, x: onp.ToFloat, *, lower_limit: onp.ToFloat | onp.ToFloat1D | None = None, rng: onp.random.ToRNG | None = None
    ) -> np.float64: ...
    @overload  # ?d, ?d  (workaround)
    def logcdf(
        self: multivariate_normal_frozen[_JustAnyShape],
        /,
        x: _ToFloatJustND,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def logcdf(
        self: multivariate_normal_frozen[_JustAnyShape],
        /,
        x: onp.ToFloatStrict1D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64 | Any: ...
    @overload  # 0d, ?d  (workaround)
    def logcdf(
        self: multivariate_normal_frozen[tuple[()]],
        /,
        x: _ToFloatJustND,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # 0d, 1d
    def logcdf(
        self: multivariate_normal_frozen[tuple[()]],
        /,
        x: onp.ToFloatStrict1D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, ?d  (workaround)
    def logcdf(
        self, /, x: _ToFloatJustND, *, lower_limit: onp.ToFloat | onp.ToFloatND | None = None, rng: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # >0d, 1d
    def logcdf(
        self: multivariate_normal_frozen[onp.AtLeast1D],
        /,
        x: onp.ToFloatStrict1D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # ?d, 2d
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, 3d
    def logcdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | onp.ToFloat3D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logcdf(
        self, /, x: onp.ToFloatND, *, lower_limit: onp.ToFloat | onp.ToFloatND | None = None, rng: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logcdf`
    @overload  # ?d, 0d
    def cdf(
        self, /, x: onp.ToFloat, *, lower_limit: onp.ToFloat | onp.ToFloat1D | None = None, rng: onp.random.ToRNG | None = None
    ) -> np.float64: ...
    @overload  # ?d, ?d  (workaround)
    def cdf(
        self: multivariate_normal_frozen[_JustAnyShape],
        /,
        x: _ToFloatJustND,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def cdf(
        self: multivariate_normal_frozen[_JustAnyShape],
        /,
        x: onp.ToFloatStrict1D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64 | Any: ...
    @overload  # 0d, ?d  (workaround)
    def cdf(
        self: multivariate_normal_frozen[tuple[()]],
        /,
        x: _ToFloatJustND,
        *,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # 0d, 1d
    def cdf(
        self: multivariate_normal_frozen[tuple[()]],
        /,
        x: onp.ToFloatStrict1D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, ?d  (workaround)
    def cdf(
        self, /, x: _ToFloatJustND, *, lower_limit: onp.ToFloat | onp.ToFloatND | None = None, rng: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # >0d, 1d
    def cdf(
        self: multivariate_normal_frozen[onp.AtLeast1D],
        /,
        x: onp.ToFloatStrict1D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # ?d, 2d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, 3d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        *,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | onp.ToFloat3D | None = None,
        rng: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def cdf(
        self, /, x: onp.ToFloatND, *, lower_limit: onp.ToFloat | onp.ToFloatND | None = None, rng: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.float64] | Any: ...
    #
    @overload  # ?d, ?d  (workaround)
    def rvs(self, /, size: _JustAnyShape, random_state: onp.random.ToRNG | None = None) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d, 0d  (workaround)
    def rvs(
        self: multivariate_normal_frozen[_JustAnyShape],
        /,
        size: Literal[1] | tuple[()] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def rvs(
        self: multivariate_normal_frozen[_JustAnyShape], /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> _Array1ND[np.float64]: ...
    @overload  # 0d, 0d
    def rvs(
        self: multivariate_normal_frozen[tuple[()]],
        /,
        size: Literal[1] | tuple[()] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 0d, 1d
    def rvs(
        self: multivariate_normal_frozen[tuple[()]], /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 0d
    def rvs(
        self: multivariate_normal_frozen[tuple[int]],
        /,
        size: Literal[1] | tuple[()] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 0d
    def rvs(
        self: multivariate_normal_frozen[tuple[int, int]], /, size: Literal[1] = 1, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.float64]: ...
    @overload  # >0d, 1d
    def rvs(
        self: multivariate_normal_frozen[onp.AtLeast1D], /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.float64]: ...
    @overload  # ?d, 0d  (fallback)
    def rvs(
        self, /, size: Literal[1] | tuple[()] | None = 1, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.float64] | Any: ...
    @overload  # ?d, 1d  (fallback)
    def rvs(self, /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None) -> _Array1ND[np.float64]: ...
    @overload  # fallback
    def rvs(self, /, size: _ToSizeND, random_state: onp.random.ToRNG | None = None) -> onp.ArrayND[np.float64]: ...

    #
    def entropy(self, /) -> np.float64: ...

    #
    @overload  # ?d, 0d
    def marginal(self, dimensions: int | npc.integer) -> multivariate_normal_frozen[tuple[()]]: ...
    @overload  # 2d, 1d
    def marginal(
        self: multivariate_normal_frozen[tuple[int, int]], dimensions: _ToInt1D
    ) -> multivariate_normal_frozen[tuple[int]]: ...
    @overload  # ?d, 1d
    def marginal(self, dimensions: _ToInt1D) -> multivariate_normal_frozen[_ShapeT_co]: ...

class matrix_normal_gen(multi_rv_generic):
    def __call__(
        self,
        /,
        mean: onp.ToFloat2D | None = None,
        rowcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        colcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> matrix_normal_frozen: ...

    #
    def logpdf(
        self,
        /,
        X: onp.ToFloatND,
        mean: onp.ToFloat2D | None = None,
        rowcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        colcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
    ) -> np.float64 | Any: ...
    def pdf(
        self,
        /,
        X: onp.ToFloatND,
        mean: onp.ToFloat2D | None = None,
        rowcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        colcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
    ) -> np.float64 | Any: ...

    # If `size > 1` the output is 3-D, otherwise 2-D.
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat2D | None = None,
        rowcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        colcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        size: Literal[1] = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat2D | None = None,
        rowcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        colcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        size: SupportsIndex = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> _Array2ND[np.float64]: ...

    #
    def entropy(
        self, /, rowcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1, colcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1
    ) -> np.float64: ...

class matrix_normal_frozen(multi_rv_frozen[matrix_normal_gen]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-attribute-override]

    dims: Final[tuple[int, int]]
    mean: Final[onp.Array2D[np.float64]]
    rowcov: Final[onp.Array2D[np.float64]]
    colcov: Final[onp.Array2D[np.float64]]
    rowpsd: Final[_PSD]
    colpsd: Final[_PSD]

    def __init__(
        self,
        /,
        mean: onp.ToFloat2D | None = None,
        rowcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        colcov: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    def logpdf(self, /, X: onp.ToFloatND) -> np.float64 | Any: ...
    def pdf(self, /, X: onp.ToFloatND) -> np.float64 | Any: ...

    #
    @overload
    def rvs(self, /, size: Literal[1] = 1, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[np.float64]: ...
    @overload
    def rvs(self, /, size: SupportsIndex, random_state: onp.random.ToRNG | None = None) -> _Array2ND[np.float64]: ...

    #
    def entropy(self, /) -> np.float64: ...

class matrix_t_gen(multi_rv_generic):
    def __call__(
        self,
        /,
        mean: onp.ToFloat2D | None = None,
        row_spread: _ToFloatMax2D = 1,
        col_spread: _ToFloatMax2D = 1,
        df: onp.ToFloat | None = None,
        seed: onp.random.ToRNG | None = None,
    ) -> matrix_t_frozen: ...

    #
    def logpdf(
        self,
        /,
        X: onp.ToFloatND,
        mean: onp.ToFloat2D | None = None,
        row_spread: _ToFloatMax2D = 1,
        col_spread: _ToFloatMax2D = 1,
        df: onp.ToFloat = 1,
    ) -> np.float64 | Any: ...
    def pdf(
        self,
        /,
        X: onp.ToFloatND,
        mean: onp.ToFloat2D | None = None,
        row_spread: _ToFloatMax2D = 1,
        col_spread: _ToFloatMax2D = 1,
        df: onp.ToFloat = 1,
    ) -> np.float64 | Any: ...

    # If `size > 1` the output is 3-D, otherwise 2-D.
    # NOTE: `size` can also be passed positionally at runtime, but that isn't done in practice, so we only accept it as keyword.
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat2D | None = None,
        row_spread: _ToFloatMax2D = 1,
        col_spread: _ToFloatMax2D = 1,
        df: onp.ToFloat = 1,
        size: Literal[1] = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def rvs(
        self,
        /,
        mean: onp.ToFloat2D | None = None,
        row_spread: _ToFloatMax2D = 1,
        col_spread: _ToFloatMax2D = 1,
        df: onp.ToFloat = 1,
        *,
        size: SupportsIndex,
        random_state: onp.random.ToRNG | None = None,
    ) -> _Array2ND[np.float64]: ...

class matrix_t_frozen(multi_rv_frozen[matrix_t_gen]):
    rowpsd: Final[_PSD]
    colpsd: Final[_PSD]

    dims: Final[tuple[int, int]]
    mean: Final[onp.Array2D[np.float64]]
    row_spread: Final[onp.Array2D[np.float64]]
    col_spread: Final[onp.Array2D[np.float64]]
    df: Final[float | Any]

    def __init__(
        self,
        /,
        mean: onp.ToFloat2D,
        row_spread: _ToFloatMax2D,
        col_spread: _ToFloatMax2D,
        df: onp.ToFloat,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...

    #
    def logpdf(self, /, X: onp.ToFloatND) -> np.float64 | Any: ...
    def pdf(self, /, X: onp.ToFloatND) -> np.float64 | Any: ...

    #
    @overload
    def rvs(self, /, size: Literal[1] = 1, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[np.float64]: ...
    @overload
    def rvs(self, /, size: SupportsIndex, random_state: onp.random.ToRNG | None = None) -> _Array2ND[np.float64]: ...

class dirichlet_gen(multi_rv_generic):
    def __call__(self, /, alpha: onp.ToFloat1D, seed: onp.random.ToRNG | None = None) -> dirichlet_frozen: ...
    def logpdf(self, /, x: onp.ToFloatND, alpha: onp.ToFloat1D) -> np.float64 | Any: ...
    def pdf(self, /, x: onp.ToFloatND, alpha: onp.ToFloat1D) -> np.float64 | Any: ...
    def mean(self, /, alpha: onp.ToFloat1D) -> onp.Array1D[np.float64]: ...
    def var(self, /, alpha: onp.ToFloat1D) -> onp.Array1D[np.float64]: ...
    def cov(self, /, alpha: onp.ToFloat1D) -> onp.Array2D[np.float64]: ...
    def entropy(self, /, alpha: onp.ToFloat1D) -> np.float64: ...
    @overload
    def rvs(
        self, /, alpha: onp.ToFloat1D, size: tuple[()] | None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.float64]: ...
    @overload
    def rvs(
        self, /, alpha: onp.ToFloat1D, size: _ToSize1D = 1, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def rvs(
        self, /, alpha: onp.ToFloat1D, size: _ToSize2D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.float64]: ...
    @overload
    def rvs(
        self, /, alpha: onp.ToFloat1D, size: _ToSize3ND, random_state: onp.random.ToRNG | None = None
    ) -> _Array3ND[np.float64]: ...
    @overload
    def rvs(
        self, /, alpha: onp.ToFloat1D, size: _ToSizeND, random_state: onp.random.ToRNG | None = None
    ) -> _Array1ND[np.float64]: ...

class dirichlet_frozen(multi_rv_frozen[dirichlet_gen]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-attribute-override]

    alpha: Final[onp.Array1D[npc.integer | npc.floating]]

    def __init__(self, /, alpha: onp.ToFloat1D, seed: onp.random.ToRNG | None = None) -> None: ...
    def logpdf(self, /, x: onp.ToFloatND) -> np.float64 | Any: ...
    def pdf(self, /, x: onp.ToFloatND) -> np.float64 | Any: ...
    def mean(self, /) -> onp.Array1D[np.float64]: ...
    def var(self, /) -> onp.Array1D[np.float64]: ...
    def cov(self, /) -> onp.Array2D[np.float64]: ...
    def entropy(self, /) -> np.float64: ...
    @overload
    def rvs(self, /, size: tuple[()] | None, random_state: onp.random.ToRNG | None = None) -> onp.Array1D[np.float64]: ...
    @overload
    def rvs(self, /, size: _ToSize1D = 1, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[np.float64]: ...
    @overload
    def rvs(self, /, size: _ToSize2D, random_state: onp.random.ToRNG | None = None) -> onp.Array3D[np.float64]: ...
    @overload
    def rvs(self, /, size: _ToSize3ND, random_state: onp.random.ToRNG | None = None) -> _Array3ND[np.float64]: ...
    @overload
    def rvs(self, /, size: _ToSizeND, random_state: onp.random.ToRNG | None = None) -> _Array1ND[np.float64]: ...

class wishart_gen(multi_rv_generic):
    @overload  # scale: 0d
    def __call__(
        self, /, df: onp.ToFloat | None = None, scale: onp.ToFloat | None = None, seed: onp.random.ToRNG | None = None
    ) -> wishart_frozen[np.float64]: ...
    @overload  # scale: 1d | 2d
    def __call__(
        self, /, df: onp.ToFloat | None, scale: onp.ToFloat1D | onp.ToFloat2D, seed: onp.random.ToRNG | None = None
    ) -> wishart_frozen[onp.Array2D[np.float64]]: ...
    @overload  # scale: 1d | 2d, keyword
    def __call__(
        self, /, df: onp.ToFloat | None = None, *, scale: onp.ToFloat1D | onp.ToFloat2D, seed: onp.random.ToRNG | None = None
    ) -> wishart_frozen[onp.Array2D[np.float64]]: ...

    #
    def logpdf(self, /, x: _ToFloatMaxND, df: onp.ToFloat, scale: _ToFloatMax2D) -> np.float64 | Any: ...
    def pdf(self, /, x: _ToFloatMaxND, df: onp.ToFloat, scale: _ToFloatMax2D) -> np.float64 | Any: ...

    #
    @overload
    def mode(self, /, df: onp.ToFloat, scale: onp.ToFloat) -> np.float64 | None: ...
    @overload
    def mode(self, /, df: onp.ToFloat, scale: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64] | None: ...

    #
    @overload
    def mean(self, /, df: onp.ToFloat, scale: onp.ToFloat) -> np.float64: ...
    @overload
    def mean(self, /, df: onp.ToFloat, scale: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

    #
    @overload
    def var(self, /, df: onp.ToFloat, scale: onp.ToFloat) -> np.float64: ...
    @overload
    def var(self, /, df: onp.ToFloat, scale: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

    #
    def entropy(self, /, df: onp.ToFloat, scale: _ToFloatMax2D) -> np.float64: ...

    #
    @overload
    def rvs(
        self, /, df: onp.ToFloat, scale: onp.ToFloat, size: Literal[1] = 1, random_state: onp.random.ToRNG | None = None
    ) -> np.float64: ...
    @overload
    def rvs(
        self, /, df: onp.ToFloat, scale: _ToFloatMax2D, size: onp.AtLeast2D, random_state: onp.random.ToRNG | None = None
    ) -> _Array2ND[np.float64]: ...
    @overload
    def rvs(
        self, /, df: onp.ToFloat, scale: _ToFloatMax2D, size: _ToSizeND = 1, random_state: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.float64] | Any: ...

class wishart_frozen(multi_rv_frozen[wishart_gen], Generic[_F64T_co]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-attribute-override]

    dim: Final[int]
    df: Final[float | Any]
    scale: Final[onp.Array2D[np.float64]]
    C: Final[onp.Array2D[np.float64]]
    log_det_scale: Final[float]

    @overload  # scale: 0d
    def __init__(
        self: wishart_frozen[np.float64], /, df: onp.ToFloat, scale: onp.ToFloat, seed: onp.random.ToRNG | None = None
    ) -> None: ...
    @overload  # scale: 1d | 2d
    def __init__(
        self: wishart_frozen[onp.Array2D[np.float64]],
        /,
        df: onp.ToFloat,
        scale: onp.ToFloat1D | onp.ToFloat2D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...

    #
    def logpdf(self, /, x: _ToFloatMaxND) -> np.float64 | Any: ...
    def pdf(self, /, x: _ToFloatMaxND) -> np.float64 | Any: ...

    #
    def mode(self, /) -> _F64T_co | None: ...
    def mean(self, /) -> _F64T_co: ...
    def var(self, /) -> _F64T_co: ...
    def entropy(self, /) -> np.float64: ...

    #
    @overload
    def rvs(self, /, size: Literal[1] = 1, random_state: onp.random.ToRNG | None = None) -> _F64T_co: ...
    @overload
    def rvs(self, /, size: onp.AtLeast2D, random_state: onp.random.ToRNG | None = None) -> _Array2ND[np.float64]: ...
    @overload
    def rvs(self, /, size: _ToSizeND, random_state: onp.random.ToRNG | None = None) -> onp.ArrayND[np.float64] | Any: ...

class invwishart_gen(wishart_gen):
    @override  # type:ignore[override]
    @overload  # scale: 0d
    def __call__(  # pyrefly:ignore[bad-override]
        self, /, df: onp.ToFloat | None = None, scale: onp.ToFloat | None = None, seed: onp.random.ToRNG | None = None
    ) -> invwishart_frozen[np.float64]: ...
    @overload  # scale: 1d | 2d
    def __call__(
        self, /, df: onp.ToFloat | None, scale: onp.ToFloat1D | onp.ToFloat2D, seed: onp.random.ToRNG | None = None
    ) -> invwishart_frozen[onp.Array2D[np.float64]]: ...
    @overload  # scale: 1d | 2d, keyword
    def __call__(  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]
        self, /, df: onp.ToFloat | None = None, *, scale: onp.ToFloat1D | onp.ToFloat2D, seed: onp.random.ToRNG | None = None
    ) -> invwishart_frozen[onp.Array2D[np.float64]]: ...

    #
    @override
    @overload
    def mode(self, /, df: onp.ToFloat, scale: onp.ToFloat) -> np.float64: ...
    @overload
    def mode(self, /, df: onp.ToFloat, scale: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

    #
    @override  # type:ignore[override]
    @overload
    def mean(self, /, df: onp.ToFloat, scale: onp.ToFloat) -> np.float64 | None: ...  # pyrefly:ignore[bad-override]
    @overload
    def mean(self, /, df: onp.ToFloat, scale: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64] | None: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

    #
    @override  # type:ignore[override]
    @overload
    def var(self, /, df: onp.ToFloat, scale: onp.ToFloat) -> np.float64 | None: ...  # pyrefly:ignore[bad-override]
    @overload
    def var(self, /, df: onp.ToFloat, scale: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64] | None: ...  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]

class invwishart_frozen(multi_rv_frozen[invwishart_gen], Generic[_F64T_co]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-attribute-override]

    dim: Final[int]
    df: Final[float | Any]
    scale: Final[onp.Array2D[np.float64]]
    C: Final[onp.Array2D[np.float64]]
    log_det_scale: Final[np.float64]

    @overload  # scale: 0d
    def __init__(
        self: invwishart_frozen[np.float64], /, df: onp.ToFloat, scale: onp.ToFloat, seed: onp.random.ToRNG | None = None
    ) -> None: ...
    @overload  # scale: 1d | 2d
    def __init__(
        self: invwishart_frozen[onp.Array2D[np.float64]],
        /,
        df: onp.ToFloat,
        scale: onp.ToFloat1D | onp.ToFloat2D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...

    #
    def logpdf(self, /, x: _ToFloatMaxND) -> np.float64 | Any: ...
    def pdf(self, /, x: _ToFloatMaxND) -> np.float64 | Any: ...

    #
    def mode(self, /) -> _F64T_co: ...
    def mean(self, /) -> _F64T_co | None: ...
    def var(self, /) -> _F64T_co | None: ...
    def entropy(self, /) -> np.float64: ...

    #
    @overload
    def rvs(self, /, size: Literal[1] = 1, random_state: onp.random.ToRNG | None = None) -> _F64T_co: ...
    @overload
    def rvs(self, /, size: onp.AtLeast2D, random_state: onp.random.ToRNG | None = None) -> _Array2ND[np.float64]: ...
    @overload
    def rvs(self, /, size: _ToSizeND, random_state: onp.random.ToRNG | None = None) -> onp.ArrayND[np.float64] | Any: ...

class multinomial_gen(multi_rv_generic):
    @overload  # n: 0d, p: Nd -> Nd
    def __call__[ShapeT: tuple[int, ...]](
        self, /, n: onp.ToInt, p: onp.ArrayND[npc.floating | npc.integer, ShapeT], seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[ShapeT]: ...
    @overload  # n: 0d, p: 1d -> 1d
    def __call__(
        self, /, n: onp.ToInt, p: _ToFloatStrict1D, seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[tuple[int]]: ...
    @overload  # n: 0d, p: 2d -> 2d
    def __call__(
        self, /, n: onp.ToInt, p: _ToFloatStrict2D, seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[tuple[int, int]]: ...
    @overload  # n: 0d, p: 3d -> 3d
    def __call__(
        self, /, n: onp.ToInt, p: _ToFloatStrict3D, seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[tuple[int, int, int]]: ...
    @overload  # n: Nd, p: ?d -> ?d  (pyright workaround)
    def __call__(
        self, /, n: _ToIntND, p: onp.ArrayND[npc.floating, _JustAnyShape], seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[tuple[Any, ...]]: ...
    @overload  # n: 1d, p: {1,2}d -> 2d
    def __call__(
        self, /, n: _ToIntStrict1D, p: _ToFloatStrict12D, seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[tuple[int, int]]: ...
    @overload  # n: 1d, p: 3d -> 3d
    def __call__(
        self, /, n: _ToIntStrict1D, p: _ToFloatStrict3D, seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[tuple[int, int, int]]: ...
    @overload  # n: 2d, p: {1,2,3}d -> 3d
    def __call__(
        self, /, n: _ToIntStrict2D, p: _ToFloatStrict123D, seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen[tuple[int, int, int]]: ...
    @overload  # ?d, ?d -> ?d  (fallback)
    def __call__(
        self, /, n: onp.ToInt | _ToIntND, p: onp.ToFloatND, seed: onp.random.ToRNG | None = None
    ) -> multinomial_frozen: ...

    # unlike `pmf`, `logpmf` returns 0d arrays instead of scalars
    @overload  # x: ?d  (pyright workaround)
    def logpmf(
        self, /, x: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape], n: onp.ToInt | _ToIntND, p: onp.ToFloatND
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # x: 1d, n: 0d, p: 1d -> 0d
    def logpmf(self, /, x: onp.ToFloatStrict1D, n: onp.ToInt, p: _ToFloatStrict1D) -> onp.Array0D[np.float64]: ...
    @overload  # x: 1d, n: 0d, p: 2d -> 1d
    def logpmf(self, /, x: onp.ToFloatStrict1D, n: onp.ToInt, p: _ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # x: 1d, n: 0d, p: 3d -> 2d
    def logpmf(self, /, x: onp.ToFloatStrict1D, n: onp.ToInt, p: _ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # x: 2d, n: 0d, p: {1,2}d -> 1d
    def logpmf(self, /, x: onp.ToFloatStrict2D, n: onp.ToInt, p: _ToFloatStrict12D) -> onp.Array1D[np.float64]: ...
    @overload  # x: 2d, n: 0d, p: 3d -> 2d
    def logpmf(self, /, x: onp.ToFloatStrict2D, n: onp.ToInt, p: _ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # x: 3d, n: 0d, p: {1,2,3}d -> 2d
    def logpmf(self, /, x: onp.ToFloatStrict3D, n: onp.ToInt, p: _ToFloatStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # x: {1,2,3}d, n: Nd, p: ?d -> ?d  (pyright workaround)
    def logpmf(
        self,
        /,
        x: onp.ToFloatStrict1D | onp.ToFloatStrict2D | onp.ToFloatStrict3D,
        n: _ToIntND,
        p: onp.ArrayND[npc.floating, _JustAnyShape],
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # x: {1,2}d, n: 1d, p: {1,2}d -> 1d
    def logpmf(
        self, /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D, n: _ToIntStrict1D, p: _ToFloatStrict12D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # x: {1,2}d, n: 1d, p: 3d -> 2d
    def logpmf(
        self, /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D, n: _ToIntStrict1D, p: _ToFloatStrict3D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # x: {1,2,3}d, n: 2d, p: {1,2,3}d -> 2d
    def logpmf(
        self, /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D | onp.ToFloatStrict3D, n: _ToIntStrict2D, p: _ToFloatStrict123D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # x: 3d, n: 1d, p: {1,2,3}d -> 2d
    def logpmf(self, /, x: onp.ToFloatStrict3D, n: _ToIntStrict1D, p: _ToFloatStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # x: ?d, ?d, ?d -> ?d  (fallback)
    def logpmf(self, /, x: onp.ToFloatND, n: onp.ToInt | _ToIntND, p: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...

    # TODO(@jorenham): more shape-type overloads
    @overload  # x: ?d  (pyright workaround)
    def pmf(
        self, /, x: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape], n: onp.ToInt | _ToIntND, p: onp.ToFloatND
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # x: 1d, n: 0d, p: 1d -> 0d
    def pmf(self, /, x: onp.ToFloatStrict1D, n: onp.ToInt, p: _ToFloatStrict1D) -> np.float64: ...
    @overload  # x: 1d, n: 0d, p: 2d -> 1d
    def pmf(self, /, x: onp.ToFloatStrict1D, n: onp.ToInt, p: _ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # x: 1d, n: 0d, p: 3d -> 2d
    def pmf(self, /, x: onp.ToFloatStrict1D, n: onp.ToInt, p: _ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # x: 2d, n: 0d, p: {1,2}d -> 1d
    def pmf(self, /, x: onp.ToFloatStrict2D, n: onp.ToInt, p: _ToFloatStrict12D) -> onp.Array1D[np.float64]: ...
    @overload  # x: 2d, n: 0d, p: 3d -> 2d
    def pmf(self, /, x: onp.ToFloatStrict2D, n: onp.ToInt, p: _ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # x: 3d, n: 0d, p: {1,2,3}d -> 2d
    def pmf(self, /, x: onp.ToFloatStrict3D, n: onp.ToInt, p: _ToFloatStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # x: {1,2,3}d, n: Nd, p: ?d -> ?d  (pyright workaround)
    def pmf(
        self,
        /,
        x: onp.ToFloatStrict1D | onp.ToFloatStrict2D | onp.ToFloatStrict3D,
        n: _ToIntND,
        p: onp.ArrayND[npc.floating, _JustAnyShape],
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # x: {1,2}d, n: 1d, p: {1,2}d -> 1d
    def pmf(
        self, /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D, n: _ToIntStrict1D, p: _ToFloatStrict12D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # x: {1,2}d, n: 1d, p: 3d -> 2d
    def pmf(
        self, /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D, n: _ToIntStrict1D, p: _ToFloatStrict3D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # x: {1,2,3}d, n: 2d, p: {1,2,3}d -> 2d
    def pmf(
        self, /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D | onp.ToFloatStrict3D, n: _ToIntStrict2D, p: _ToFloatStrict123D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # x: 3d, n: 1d, p: {1,2,3}d -> 2d
    def pmf(self, /, x: onp.ToFloatStrict3D, n: _ToIntStrict1D, p: _ToFloatStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # x: ?d, ?d, ?d -> ?d  (fallback)
    def pmf(self, /, x: onp.ToFloatND, n: onp.ToInt | _ToIntND, p: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `__call__`
    @overload  # n: 0d, p: Nd -> Nd
    def mean[ShapeT: tuple[int, ...]](
        self, /, n: onp.ToInt, p: onp.ArrayND[npc.floating | npc.integer, ShapeT]
    ) -> onp.ArrayND[np.float64, ShapeT]: ...
    @overload  # n: 0d, p: 1d -> 1d
    def mean(self, /, n: onp.ToInt, p: _ToFloatStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # n: 0d, p: 2d -> 2d
    def mean(self, /, n: onp.ToInt, p: _ToFloatStrict2D) -> onp.Array2D[np.float64]: ...
    @overload  # n: 0d, p: 3d -> 3d
    def mean(self, /, n: onp.ToInt, p: _ToFloatStrict3D) -> onp.Array3D[np.float64]: ...
    @overload  # n: Nd, p: ?d -> ?d  (pyright workaround)
    def mean(self, /, n: _ToIntND, p: onp.ArrayND[npc.floating, _JustAnyShape]) -> onp.ArrayND[np.float64]: ...
    @overload  # n: 1d, p: {1,2}d -> 2d
    def mean(self, /, n: _ToIntStrict1D, p: _ToFloatStrict12D) -> onp.Array2D[np.float64]: ...
    @overload  # n: 1d, p: 3d -> 3d
    def mean(self, /, n: _ToIntStrict1D, p: _ToFloatStrict3D) -> onp.Array3D[np.float64]: ...
    @overload  # n: 2d, p: {1,2,3}d -> 3d
    def mean(self, /, n: _ToIntStrict2D, p: _ToFloatStrict123D) -> onp.Array3D[np.float64]: ...
    @overload  # ?d, ?d -> ?d  (fallback)
    def mean(self, /, n: onp.ToInt | _ToIntND, p: onp.ToFloatND) -> onp.ArrayND[np.float64, _WorkaroundForPyright]: ...

    #
    @overload  # n: {0,N}d, p: ?d -> ?d  (pyright workaround)
    def cov(self, /, n: onp.ToInt | _ToIntND, p: onp.ArrayND[npc.floating, _JustAnyShape]) -> onp.ArrayND[np.float64]: ...
    @overload  # n: 0d, p: 1d -> 2d
    def cov(self, /, n: onp.ToInt, p: _ToFloatStrict1D) -> onp.Array2D[np.float64]: ...
    @overload  # n: 0d, p: 2d -> 3d
    def cov(self, /, n: onp.ToInt, p: _ToFloatStrict2D) -> onp.Array3D[np.float64]: ...
    @overload  # n: 0d, p: 3d -> 4d
    def cov(self, /, n: onp.ToInt, p: _ToFloatStrict3D) -> onp.Array4D[np.float64]: ...
    @overload  # n: ?d, p: Nd -> ?d  (pyright workaround)
    def cov(self, /, n: onp.ArrayND[npc.integer, _JustAnyShape], p: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...
    @overload  # n: 1d, p: {1,2}d -> 3d
    def cov(self, /, n: _ToIntStrict1D, p: _ToFloatStrict12D) -> onp.Array3D[np.float64]: ...
    @overload  # n: 1d, p: 3d -> 3d
    def cov(self, /, n: _ToIntStrict1D, p: _ToFloatStrict3D) -> onp.Array4D[np.float64]: ...
    @overload  # n: 2d, p: {1,2,3}d -> 4d
    def cov(self, /, n: _ToIntStrict2D, p: _ToFloatStrict123D) -> onp.Array4D[np.float64]: ...
    @overload  # ?d, ?d -> ?d  (fallback)
    def cov(self, /, n: onp.ToInt | _ToIntND, p: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...

    # keep in sync with `cov` (but return `ndim-2`)
    # `entropy` returns 0d arrays instead of bare scalars.
    @overload  # n: {0,N}d, p: ?d -> ?d  (pyright workaround)
    def entropy(self, /, n: onp.ToInt | _ToIntND, p: onp.ArrayND[npc.floating, _JustAnyShape]) -> onp.ArrayND[np.float64]: ...
    @overload  # n: 0d, p: 1d -> 0d
    def entropy(self, /, n: onp.ToInt, p: _ToFloatStrict1D) -> onp.Array0D[np.float64]: ...
    @overload  # n: 0d, p: 2d -> 1d
    def entropy(self, /, n: onp.ToInt, p: _ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # n: 0d, p: 3d -> 2d
    def entropy(self, /, n: onp.ToInt, p: _ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # n: ?d, p: Nd -> ?d  (pyright workaround)
    def entropy(self, /, n: onp.ArrayND[npc.integer, _JustAnyShape], p: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...
    @overload  # n: 1d, p: {1,2}d -> 1d
    def entropy(self, /, n: _ToIntStrict1D, p: _ToFloatStrict12D) -> onp.Array1D[np.float64]: ...
    @overload  # n: 1d, p: 3d -> 2d
    def entropy(self, /, n: _ToIntStrict1D, p: _ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # n: 2d, p: {1,2,3}d -> 2d
    def entropy(self, /, n: _ToIntStrict2D, p: _ToFloatStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # ?d, ?d -> ?d  (fallback)
    def entropy(self, /, n: onp.ToInt | _ToIntND, p: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...

    # this will currently (1.17.1) raise a `TypeError` for `ndim(n)>0` or `ndim(p)>1`
    @overload
    def rvs(
        self, /, n: onp.ToInt, p: onp.ToFloatStrict1D, size: tuple[()] | None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.int_]: ...
    @overload
    def rvs(
        self, /, n: onp.ToInt, p: onp.ToFloatStrict1D, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.int_]: ...
    @overload
    def rvs(
        self, /, n: onp.ToInt, p: onp.ToFloatStrict1D, size: _ToSize2D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.int_]: ...
    @overload
    def rvs(
        self, /, n: onp.ToInt, p: onp.ToFloatStrict1D, size: _ToSizeND, random_state: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.int_]: ...

# `_ShapeT_co` corresponds to the shape of the mean
class multinomial_frozen(multi_rv_frozen[multinomial_gen], Generic[_ShapeT_co]):
    n: Final[onp.ArrayND[np.int_]]
    p: Final[onp.ArrayND[np.float64]]

    def __init__(self, /, n: onp.ToInt | _ToIntND, p: onp.ToFloatND, seed: onp.random.ToRNG | None = None) -> None: ...

    # unlike `pmf`, `logpmf` returns 0d arrays instead of scalars
    @overload  # self: ?d, x: 1d -> >=0d  (pyright workaround)
    def logpmf(self: multinomial_frozen[_JustAnyShape], /, x: onp.ToFloatStrict1D) -> onp.ArrayND[np.float64]: ...
    @overload  # self: Nd, x: ?d -> >=0d  (pyright workaround)
    def logpmf(self, /, x: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape]) -> onp.ArrayND[np.float64]: ...
    @overload  # self: 1d, x: 1d -> 0d
    def logpmf(self: multinomial_frozen[tuple[int]], /, x: onp.ToFloatStrict1D) -> onp.Array0D[np.float64]: ...
    @overload  # self: 1d, x: 2d -> 1d
    def logpmf(self: multinomial_frozen[tuple[int]], /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # self: 1d, x: 3d -> 2d
    def logpmf(self: multinomial_frozen[tuple[int]], /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # self: 2d, x: {1,2}d  -> 1d
    def logpmf(
        self: multinomial_frozen[tuple[int, int]], /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # self: 2d, x: 3d  -> 2d
    def logpmf(self: multinomial_frozen[tuple[int, int]], /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # self: 3d, x: {1,2,3}d  -> 2d
    def logpmf(
        self: multinomial_frozen[tuple[int, int, int]], /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D | onp.ToFloatStrict3D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpmf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64]: ...

    #
    @overload  # self: ?d, x: 1d -> >=0d  (pyright workaround)
    def pmf(self: multinomial_frozen[_JustAnyShape], /, x: onp.ToFloatStrict1D) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # self: 1d, x: ?d -> >=0d  (pyright workaround)
    def pmf(
        self: multinomial_frozen[tuple[int]], /, x: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape]
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # self: 1d, x: 1d -> 0d
    def pmf(self: multinomial_frozen[tuple[int]], /, x: onp.ToFloatStrict1D) -> np.float64: ...
    @overload  # self: 1d, x: 2d -> 1d
    def pmf(self: multinomial_frozen[tuple[int]], /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # self: 1d, x: 3d -> 2d
    def pmf(self: multinomial_frozen[tuple[int]], /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # self: 2d, x: ?d -> >=1d  (pyright workaround)
    def pmf(
        self: multinomial_frozen[tuple[int, int]], /, x: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape]
    ) -> _Array1ND[np.float64]: ...
    @overload  # self: 2d, x: {1,2}d  -> 1d
    def pmf(
        self: multinomial_frozen[tuple[int, int]], /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # self: 2d, x: 3d  -> 2d
    def pmf(self: multinomial_frozen[tuple[int, int]], /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # self: 3d, x: ?d -> >=2d  (pyright workaround)
    def pmf(
        self: multinomial_frozen[tuple[int, int, int]], /, x: onp.ArrayND[npc.floating | npc.integer, _JustAnyShape]
    ) -> _Array2ND[np.float64]: ...
    @overload  # self: 3d, x: {1,2,3}d  -> 2d
    def pmf(
        self: multinomial_frozen[tuple[int, int, int]], /, x: onp.ToFloatStrict1D | onp.ToFloatStrict2D | onp.ToFloatStrict3D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pmf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    #
    def mean[ShapeT: tuple[int, ...]](self: multinomial_frozen[ShapeT], /) -> onp.ArrayND[np.float64, ShapeT]: ...

    #
    @overload  # ?d -> >=2d  (pyright workaround)
    def cov(self: multinomial_frozen[_JustAnyShape], /) -> onp.ArrayND[np.float64]: ...
    @overload  # 1d -> 2d
    def cov(self: multinomial_frozen[tuple[int]], /) -> onp.Array2D[np.float64]: ...
    @overload  # 2d -> 3d
    def cov(self: multinomial_frozen[tuple[int, int]], /) -> onp.Array3D[np.float64]: ...
    @overload  # 3d -> 4d  (`optype.numpy` has no `Array4D` at the moment)
    def cov(self: multinomial_frozen[tuple[int, int, int]], /) -> onp.Array4D[np.float64]: ...
    @overload  # fallback
    def cov(self, /) -> onp.ArrayND[np.float64]: ...

    # `entropy` returns 0d arrays instead of bare scalars.
    @overload  # ?d -> >=0d  (pyright workaround)
    def entropy(self: multinomial_frozen[_JustAnyShape], /) -> onp.ArrayND[np.float64]: ...
    @overload  # 1d -> 0d
    def entropy(self: multinomial_frozen[tuple[int]], /) -> onp.Array0D[np.float64]: ...
    @overload  # 2d -> 1d
    def entropy(self: multinomial_frozen[tuple[int, int]], /) -> onp.Array1D[np.float64]: ...
    @overload  # 3d -> 2d
    def entropy(self: multinomial_frozen[tuple[int, int, int]], /) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def entropy(self, /) -> onp.ArrayND[np.float64]: ...

    # this will currently (1.17.1) raise a `TypeError` for >1d `_ShapeT_co`
    @overload
    def rvs(
        self: multinomial_frozen[tuple[int]], /, size: tuple[()] | None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.int_]: ...
    @overload
    def rvs(
        self: multinomial_frozen[tuple[int]], /, size: _ToSize1D = 1, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.int_]: ...
    @overload
    def rvs(
        self: multinomial_frozen[tuple[int]], /, size: _ToSize2D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.int_]: ...
    @overload
    def rvs(
        self: multinomial_frozen[tuple[int]], /, size: _ToSizeND, random_state: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.int_]: ...

@type_check_only
class _group_rv_gen_mixin(Generic[_RVF_co, _ScalarT_co]):
    # NOTE: Contrary to what the `dim` default suggests, it is required.
    def __call__(self, /, dim: onp.ToInt | None = None, seed: onp.random.ToRNG | None = None) -> _RVF_co: ...

    #
    @overload
    def rvs(
        self, /, dim: onp.ToInt, size: Literal[0, 1] = 1, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[_ScalarT_co]: ...
    @overload
    def rvs(self, /, dim: onp.ToInt, size: onp.ToInt, random_state: onp.random.ToRNG | None = None) -> _Array2ND[_ScalarT_co]: ...

@type_check_only
class _group_rv_frozen_mixin(Generic[_ScalarT_co]):
    __class_getitem__: ClassVar[None] = None

    dim: Final[int | Any]

    # NOTE: Contrary to what the `dim` default suggests, it is required.
    def __init__(self, /, dim: onp.ToInt | None = None, seed: onp.random.ToRNG | None = None) -> None: ...

    #
    @overload
    def rvs(self, /, size: Literal[0, 1] = 1, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[_ScalarT_co]: ...
    @overload
    def rvs(self, /, size: onp.ToInt, random_state: onp.random.ToRNG | None = None) -> _Array2ND[_ScalarT_co]: ...

#
class special_ortho_group_gen(_group_rv_gen_mixin[special_ortho_group_frozen], multi_rv_generic): ...
class special_ortho_group_frozen(_group_rv_frozen_mixin, multi_rv_frozen[special_ortho_group_gen]): ...  # type:ignore[misc] # pyrefly:ignore[inconsistent-inheritance] # ty:ignore[incompatible-attribute-override]

#
class ortho_group_gen(_group_rv_gen_mixin[ortho_group_frozen], multi_rv_generic): ...
class ortho_group_frozen(_group_rv_frozen_mixin, multi_rv_frozen[ortho_group_gen]): ...  # type:ignore[misc] # pyrefly:ignore[inconsistent-inheritance] # ty:ignore[incompatible-attribute-override]

#
class unitary_group_gen(_group_rv_gen_mixin[unitary_group_frozen, np.complex128], multi_rv_generic): ...
class unitary_group_frozen(_group_rv_frozen_mixin[np.complex128], multi_rv_frozen[unitary_group_gen]): ...  # type:ignore[misc] # pyrefly:ignore[inconsistent-inheritance] # ty:ignore[incompatible-attribute-override]

class uniform_direction_gen(multi_rv_generic):
    def __call__(self, /, dim: onp.ToInt | None = None, seed: onp.random.ToRNG | None = None) -> uniform_direction_frozen: ...

    #
    @overload  # 0d
    def rvs(
        self, /, dim: onp.ToInt, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d
    def rvs(
        self, /, dim: onp.ToInt, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.float64]: ...
    @overload  # 2d
    def rvs(
        self, /, dim: onp.ToInt, size: _ToSize2D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.float64]: ...
    @overload  # >=3d
    def rvs(self, /, dim: onp.ToInt, size: _ToSize3ND, random_state: onp.random.ToRNG | None = None) -> _Array3ND[np.float64]: ...
    @overload  # fallback
    def rvs(self, /, dim: onp.ToInt, size: _ToSizeND, random_state: onp.random.ToRNG | None = None) -> _Array2ND[np.float64]: ...

class uniform_direction_frozen(multi_rv_frozen[uniform_direction_gen]):
    dim: Final[int]

    def __init__(self, /, dim: onp.ToInt | None = None, seed: onp.random.ToRNG | None = None) -> None: ...

    #
    @overload  # 0d
    def rvs(self, /, size: None = None, random_state: onp.random.ToRNG | None = None) -> onp.Array1D[np.float64]: ...
    @overload  # 1d
    def rvs(self, /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[np.float64]: ...
    @overload  # 2d
    def rvs(self, /, size: _ToSize2D, random_state: onp.random.ToRNG | None = None) -> onp.Array3D[np.float64]: ...
    @overload  # >=3d
    def rvs(self, /, size: _ToSize3ND, random_state: onp.random.ToRNG | None = None) -> _Array3ND[np.float64]: ...
    @overload  # fallback
    def rvs(self, /, size: _ToSizeND, random_state: onp.random.ToRNG | None = None) -> _Array2ND[np.float64]: ...

class random_correlation_gen(multi_rv_generic):
    def __call__(
        self,
        /,
        eigs: onp.ToFloat1D,
        seed: onp.random.ToRNG | None = None,
        tol: _ToJustFloat = 1e-13,
        diag_tol: _ToJustFloat = 1e-7,
    ) -> random_correlation_frozen: ...

    #
    def rvs(
        self,
        /,
        eigs: onp.ToFloat1D,
        random_state: onp.random.ToRNG | None = None,
        tol: _ToJustFloat = 1e-13,
        diag_tol: _ToJustFloat = 1e-7,
    ) -> onp.Array2D[np.float64]: ...

class random_correlation_frozen(multi_rv_frozen[random_correlation_gen]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleMethodOverride]  # ty:ignore[incompatible-attribute-override]

    eigs: Final[onp.Array1D[np.float64]]
    tol: Final[float]
    diag_tol: Final[float]

    def __init__(
        self,
        /,
        eigs: onp.ToFloat1D,
        seed: onp.random.ToRNG | None = None,
        tol: _ToJustFloat = 1e-13,
        diag_tol: _ToJustFloat = 1e-7,
    ) -> None: ...

    #
    def rvs(self, /, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[np.float64]: ...

class multivariate_t_gen(multi_rv_generic):
    @overload  # 0d?, 0d
    def __call__(
        self,
        /,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> multivariate_t_frozen[tuple[()]]: ...
    @overload  # 1d, 0d|1d|2d
    def __call__(
        self,
        /,
        loc: onp.ToFloat1D,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> multivariate_t_frozen[tuple[int]]: ...
    @overload  # None, 2d (positional)
    def __call__(
        self,
        /,
        loc: onp.ToFloat1D | None,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> multivariate_t_frozen[tuple[int]]: ...
    @overload  # None, 2d (keyword)
    def __call__(
        self,
        /,
        loc: None = None,
        *,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> multivariate_t_frozen[tuple[int]]: ...

    #
    @overload  # 0d
    def logpdf(
        self,
        /,
        x: onp.ToFloat,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
    ) -> np.float64: ...
    @overload  # ?d, loc: 0d, shape: 0d  (workaround)
    def logpdf(
        self, /, x: _ToFloatJustND, loc: onp.ToFloat | None = None, shape: onp.ToFloat | None = 1, df: onp.ToFloat | None = 1
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d  (workaround)
    def logpdf(
        self,
        /,
        x: _ToFloatJustND,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, loc: 0d, shape: 0d
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, loc: onp.ToFloat | None = None, shape: onp.ToFloat | None = 1, df: onp.ToFloat | None = 1
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, shape: 2d  (positional)
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, loc: onp.ToFloat1D | None, shape: onp.ToFloat2D, df: onp.ToFloat | None = 1
    ) -> np.float64: ...
    @overload  # 1d, shape: 2d  (keyword)
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, loc: onp.ToFloat1D | None = None, *, shape: onp.ToFloat2D, df: onp.ToFloat | None = 1
    ) -> np.float64: ...
    @overload  # 1d, loc: 1d
    def logpdf(
        self, /, x: onp.ToFloatStrict1D, loc: onp.ToFloat1D, shape: _ToFloatMax2D | None = 1, df: onp.ToFloat | None = 1
    ) -> np.float64: ...
    @overload  # 2d
    def logpdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def logpdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpdf(
        self,
        /,
        x: onp.ToFloatND,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # 0d
    def pdf(
        self,
        /,
        x: onp.ToFloat,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> np.float64: ...
    @overload  # ?d, loc: 0d, shape: 0d  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatJustND,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatJustND,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, loc: 0d, shape: 0d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, shape: 2d  (positional)
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat1D | None,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> np.float64: ...
    @overload  # 1d, shape: 2d  (keyword)
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat1D | None = None,
        *,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> np.float64: ...
    @overload  # 1d, loc: 1d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat1D,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> np.float64: ...
    @overload  # 2d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pdf(
        self,
        /,
        x: onp.ToFloatND,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # 0d
    def cdf(
        self,
        /,
        x: onp.ToFloat,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # ?d, loc: 0d, shape: 0d  (workaround)
    def cdf(
        self,
        /,
        x: _ToFloatJustND,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d  (workaround)
    def cdf(
        self,
        /,
        x: _ToFloatJustND,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, loc: 0d, shape: 0d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, shape: 2d  (positional)
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat1D | None,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 1d, shape: 2d  (keyword)
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat1D | None = None,
        *,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 1d, loc: 1d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        loc: onp.ToFloat1D,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 2d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | onp.ToFloat3D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def cdf(
        self,
        /,
        x: onp.ToFloatND,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...

    # NOTE: `loc` is ignored at runtime, so a 1d `shape` with more than one element raises.
    def entropy(
        self,
        /,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: onp.ToFloat | onp.ToFloat2D | None = 1,
        df: onp.ToFloat | None = 1,
    ) -> onp.Array0D[np.float64]: ...

    #
    @overload  # shape=<0d>, loc=<0d>, size=1 (default)
    def rvs(
        self,
        /,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        size: Literal[1] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # shape=<2d> (positional)
    def rvs(
        self,
        /,
        loc: onp.ToFloat1D | None,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        size: _ToSizeND | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # shape=<2d> (keyword)
    def rvs(
        self,
        /,
        loc: onp.ToFloat1D | None = None,
        *,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        size: _ToSizeND | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # size=(int, ...)
    def rvs(
        self,
        /,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        *,
        size: tuple[SupportsIndex, ...],
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # fallback
    def rvs(
        self,
        /,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        size: _ToSizeND | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # 0d
    def marginal(
        self,
        dimensions: int | npc.integer,
        loc: onp.ToFloat | onp.ToFloat1D | None = None,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> multivariate_t_frozen[tuple[()]]: ...
    @overload  # 1d, loc: 0d, shape: 0d
    def marginal(
        self,
        dimensions: _ToInt1D,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> multivariate_t_frozen[tuple[()]]: ...
    @overload  # 1d, shape: 2d  (positional)
    def marginal(
        self,
        dimensions: _ToInt1D,
        loc: onp.ToFloat1D | None,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> multivariate_t_frozen[tuple[int]]: ...
    @overload  # 1d, shape: 2d  (keyword)
    def marginal(
        self,
        dimensions: _ToInt1D,
        loc: onp.ToFloat1D | None = None,
        *,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> multivariate_t_frozen[tuple[int]]: ...
    @overload  # 1d, loc: 1d
    def marginal(
        self,
        dimensions: _ToInt1D,
        loc: onp.ToFloat1D,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
    ) -> multivariate_t_frozen[tuple[int]]: ...

#
class multivariate_t_frozen(multi_rv_frozen[multivariate_t_gen], Generic[_ShapeT_co]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleMethodOverride]  # ty:ignore[incompatible-attribute-override]

    dim: Final[int]
    df: Final[float | Any]
    loc: Final[onp.Array1D[np.float64]]
    shape: Final[onp.Array2D[np.float64]]
    shape_info: Final[_PSD]
    allow_singular: Final[bool]

    #
    @overload  # 0d?, 0d
    def __init__(
        self: multivariate_t_frozen[tuple[()]],
        /,
        loc: onp.ToFloat | None = None,
        shape: onp.ToFloat | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d, 0d|1d|2d
    def __init__(
        self: multivariate_t_frozen[tuple[int]],
        /,
        loc: onp.ToFloat1D,
        shape: _ToFloatMax2D | None = 1,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # None, 2d (positional)
    def __init__(
        self: multivariate_t_frozen[tuple[int]],
        /,
        loc: None,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # None, 2d (keyword)
    def __init__(
        self: multivariate_t_frozen[tuple[int]],
        /,
        loc: None = None,
        *,
        shape: onp.ToFloat2D,
        df: onp.ToFloat | None = 1,
        allow_singular: bool = False,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...

    # NOTE: A 1d `x` is usually a single point, and an `x` of unknown rank usually contains several points.
    @overload  # ?d, 0d
    def logpdf(self, /, x: onp.ToFloat) -> np.float64: ...
    @overload  # ?d, ?d  (workaround)
    def logpdf(self: multivariate_t_frozen[_JustAnyShape], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def logpdf(self: multivariate_t_frozen[_JustAnyShape], /, x: onp.ToFloatStrict1D) -> np.float64 | Any: ...
    @overload  # 0d, ?d  (workaround)
    def logpdf(self: multivariate_t_frozen[tuple[()]], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64]: ...
    @overload  # 0d, 1d
    def logpdf(self: multivariate_t_frozen[tuple[()]], /, x: onp.ToFloatStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, ?d  (workaround)
    def logpdf(self, /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d
    def logpdf(self: multivariate_t_frozen[tuple[int]], /, x: onp.ToFloatStrict1D) -> np.float64: ...
    @overload  # ?d, 2d
    def logpdf(self, /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, 3d
    def logpdf(self, /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpdf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # ?d, 0d
    def pdf(self, /, x: onp.ToFloat) -> np.float64: ...
    @overload  # ?d, ?d  (workaround)
    def pdf(self: multivariate_t_frozen[_JustAnyShape], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def pdf(self: multivariate_t_frozen[_JustAnyShape], /, x: onp.ToFloatStrict1D) -> np.float64 | Any: ...
    @overload  # 0d, ?d  (workaround)
    def pdf(self: multivariate_t_frozen[tuple[()]], /, x: _ToFloatJustND) -> onp.ArrayND[np.float64]: ...
    @overload  # 0d, 1d
    def pdf(self: multivariate_t_frozen[tuple[()]], /, x: onp.ToFloatStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, ?d  (workaround)
    def pdf(self, /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d
    def pdf(self: multivariate_t_frozen[tuple[int]], /, x: onp.ToFloatStrict1D) -> np.float64: ...
    @overload  # ?d, 2d
    def pdf(self, /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, 3d
    def pdf(self, /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pdf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # ?d, 0d
    def cdf(
        self,
        /,
        x: onp.ToFloat,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # ?d, ?d  (workaround)
    def cdf(
        self: multivariate_t_frozen[_JustAnyShape],
        /,
        x: _ToFloatJustND,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def cdf(
        self: multivariate_t_frozen[_JustAnyShape],
        /,
        x: onp.ToFloatStrict1D,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64 | Any: ...
    @overload  # 0d, ?d  (workaround)
    def cdf(
        self: multivariate_t_frozen[tuple[()]],
        /,
        x: _ToFloatJustND,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # 0d, 1d
    def cdf(
        self: multivariate_t_frozen[tuple[()]],
        /,
        x: onp.ToFloatStrict1D,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, ?d  (workaround)
    def cdf(
        self,
        /,
        x: _ToFloatJustND,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d
    def cdf(
        self: multivariate_t_frozen[tuple[int]],
        /,
        x: onp.ToFloatStrict1D,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # ?d, 2d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, 3d
    def cdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | onp.ToFloat3D | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def cdf(
        self,
        /,
        x: onp.ToFloatND,
        *,
        maxpts: int | None = None,
        lower_limit: onp.ToFloat | onp.ToFloatND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.ArrayND[np.float64] | Any: ...

    #
    def entropy(self, /) -> onp.Array0D[np.float64]: ...

    #
    @overload  # ?d, ?d  (workaround)
    def rvs(self, /, size: _JustAnyShape, random_state: onp.random.ToRNG | None = None) -> onp.ArrayND[np.float64]: ...
    @overload  # ?d, 0d  (workaround)
    def rvs(
        self: multivariate_t_frozen[_JustAnyShape],
        /,
        size: Literal[1] | tuple[()] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64] | Any: ...
    @overload  # ?d, 1d  (workaround)
    def rvs(
        self: multivariate_t_frozen[_JustAnyShape], /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> _Array1ND[np.float64]: ...
    @overload  # 0d, 0d
    def rvs(
        self: multivariate_t_frozen[tuple[()]],
        /,
        size: Literal[1] | tuple[()] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> np.float64: ...
    @overload  # 0d, 1d
    def rvs(
        self: multivariate_t_frozen[tuple[()]], /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 0d
    def rvs(
        self: multivariate_t_frozen[tuple[int]],
        /,
        size: Literal[1] | tuple[()] | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 1d
    def rvs(
        self: multivariate_t_frozen[tuple[int]], /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.float64]: ...
    @overload  # ?d, 0d  (fallback)
    def rvs(
        self, /, size: Literal[1] | tuple[()] | None = 1, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.float64] | Any: ...
    @overload  # ?d, 1d  (fallback)
    def rvs(self, /, size: _ToSize1D, random_state: onp.random.ToRNG | None = None) -> _Array1ND[np.float64]: ...
    @overload  # fallback
    def rvs(self, /, size: _ToSizeND, random_state: onp.random.ToRNG | None = None) -> onp.ArrayND[np.float64]: ...

    #
    @overload  # 0d
    def marginal(self, dimensions: int | npc.integer) -> multivariate_t_frozen[tuple[()]]: ...
    @overload  # 1d
    def marginal(self, dimensions: _ToInt1D) -> multivariate_t_frozen[_ShapeT_co]: ...

# NOTE: `m` and `n` are broadcastable (but doing so will break `.rvs()` at runtime...)
class multivariate_hypergeom_gen(multi_rv_generic):
    @overload  # Nd, 0d
    def __call__[ShapeT: tuple[int, ...]](
        self, /, m: onp.ArrayND[npc.integer, ShapeT], n: onp.ToJustInt, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen[ShapeT]: ...
    @overload  # 1d, 0d
    def __call__(
        self, /, m: _ToIntStrict1D, n: onp.ToJustInt, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen[tuple[int]]: ...
    @overload  # 2d, 0d
    def __call__(
        self, /, m: _ToIntStrict2D, n: onp.ToJustInt, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen[tuple[int, int]]: ...
    @overload  # 3d, 0d
    def __call__(
        self, /, m: _ToIntStrict3D, n: onp.ToJustInt, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen[tuple[int, int, int]]: ...
    @overload  # ?d, Nd  (workaround)
    def __call__(
        self, /, m: _ToIntJustND, n: _ToIntND, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen: ...
    @overload  # Nd, ?d  (workaround)
    def __call__(
        self, /, m: _ToIntND, n: _ToIntJustND, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen: ...
    @overload  # 1d|2d, 1d
    def __call__(
        self, /, m: _ToIntStrict12D, n: _ToIntStrict1D, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen[tuple[int, int]]: ...
    @overload  # 3d, 1d
    def __call__(
        self, /, m: _ToIntStrict3D, n: _ToIntStrict1D, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen[tuple[int, int, int]]: ...
    @overload  # 1d|2d|3d, 2d
    def __call__(
        self, /, m: _ToIntStrict123D, n: _ToIntStrict2D, seed: onp.random.ToRNG | None = None
    ) -> multivariate_hypergeom_frozen[tuple[int, int, int]]: ...
    @overload  # fallback
    def __call__(self, /, m: _ToIntND, n: _ToIntMaxND, seed: onp.random.ToRNG | None = None) -> multivariate_hypergeom_frozen: ...

    #
    @overload  # ?d, Nd, 0d|Nd  (workaround)
    def logpmf(self, /, x: _ToIntJustND, m: _ToIntND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, ?d, 0d|Nd  (workaround)
    def logpmf(self, /, x: _ToIntND, m: _ToIntJustND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, Nd, ?d  (workaround)
    def logpmf(self, /, x: _ToIntND, m: _ToIntND, n: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d, 0d
    def logpmf(self, /, x: _ToIntStrict1D, m: _ToIntStrict1D, n: onp.ToJustInt) -> np.float64: ...
    @overload  # 1d, 2d, 0d|1d
    def logpmf(self, /, x: _ToIntStrict1D, m: _ToIntStrict2D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 1d, 1d
    def logpmf(self, /, x: _ToIntStrict1D, m: _ToIntStrict1D, n: _ToIntStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d|2d, 3d, 0d|1d|2d
    def logpmf(self, /, x: _ToIntStrict12D, m: _ToIntStrict3D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # 1d|2d, 1d|2d, 2d
    def logpmf(self, /, x: _ToIntStrict12D, m: _ToIntStrict12D, n: _ToIntStrict2D) -> onp.Array2D[np.float64]: ...
    @overload  # 2d, 1d|2d, 0d|1d
    def logpmf(self, /, x: _ToIntStrict2D, m: _ToIntStrict12D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 3d, 1d|2d|3d, 0d|1d|2d
    def logpmf(self, /, x: _ToIntStrict3D, m: _ToIntStrict123D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpmf(self, /, x: _ToIntND, m: _ToIntND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpmf`
    @overload  # ?d, Nd, 0d|Nd  (workaround)
    def pmf(self, /, x: _ToIntJustND, m: _ToIntND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, ?d, 0d|Nd  (workaround)
    def pmf(self, /, x: _ToIntND, m: _ToIntJustND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, Nd, ?d  (workaround)
    def pmf(self, /, x: _ToIntND, m: _ToIntND, n: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d, 0d
    def pmf(self, /, x: _ToIntStrict1D, m: _ToIntStrict1D, n: onp.ToJustInt) -> np.float64: ...
    @overload  # 1d, 2d, 0d|1d
    def pmf(self, /, x: _ToIntStrict1D, m: _ToIntStrict2D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 1d, 1d
    def pmf(self, /, x: _ToIntStrict1D, m: _ToIntStrict1D, n: _ToIntStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d|2d, 3d, 0d|1d|2d
    def pmf(self, /, x: _ToIntStrict12D, m: _ToIntStrict3D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # 1d|2d, 1d|2d, 2d
    def pmf(self, /, x: _ToIntStrict12D, m: _ToIntStrict12D, n: _ToIntStrict2D) -> onp.Array2D[np.float64]: ...
    @overload  # 2d, 1d|2d, 0d|1d
    def pmf(self, /, x: _ToIntStrict2D, m: _ToIntStrict12D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 3d, 1d|2d|3d, 0d|1d|2d
    def pmf(self, /, x: _ToIntStrict3D, m: _ToIntStrict123D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pmf(self, /, x: _ToIntND, m: _ToIntND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `__call__`
    @overload  # Nd, 0d
    def mean[ShapeT: tuple[int, ...]](
        self, /, m: onp.ArrayND[npc.integer, ShapeT], n: onp.ToJustInt
    ) -> onp.ArrayND[np.float64, ShapeT]: ...
    @overload  # 1d, 0d
    def mean(self, /, m: _ToIntStrict1D, n: onp.ToJustInt) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 0d
    def mean(self, /, m: _ToIntStrict2D, n: onp.ToJustInt) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, 0d
    def mean(self, /, m: _ToIntStrict3D, n: onp.ToJustInt) -> onp.Array3D[np.float64]: ...
    @overload  # ?d, Nd  (workaround)
    def mean(self, /, m: _ToIntJustND, n: _ToIntND) -> _Array1ND[np.float64]: ...
    @overload  # Nd, ?d  (workaround)
    def mean(self, /, m: _ToIntND, n: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 1d|2d, 1d
    def mean(self, /, m: _ToIntStrict12D, n: _ToIntStrict1D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, 1d
    def mean(self, /, m: _ToIntStrict3D, n: _ToIntStrict1D) -> onp.Array3D[np.float64]: ...
    @overload  # 1d|2d|3d, 2d
    def mean(self, /, m: _ToIntStrict123D, n: _ToIntStrict2D) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def mean(self, /, m: _ToIntND, n: _ToIntMaxND) -> onp.ArrayND[np.float64, _WorkaroundForPyright]: ...

    # keep in sync with `mean`
    @overload  # Nd, 0d
    def var[ShapeT: tuple[int, ...]](
        self, /, m: onp.ArrayND[npc.integer, ShapeT], n: onp.ToJustInt
    ) -> onp.ArrayND[np.float64, ShapeT]: ...
    @overload  # 1d, 0d
    def var(self, /, m: _ToIntStrict1D, n: onp.ToJustInt) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 0d
    def var(self, /, m: _ToIntStrict2D, n: onp.ToJustInt) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, 0d
    def var(self, /, m: _ToIntStrict3D, n: onp.ToJustInt) -> onp.Array3D[np.float64]: ...
    @overload  # ?d, Nd  (workaround)
    def var(self, /, m: _ToIntJustND, n: _ToIntND) -> _Array1ND[np.float64]: ...
    @overload  # Nd, ?d  (workaround)
    def var(self, /, m: _ToIntND, n: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 1d|2d, 1d
    def var(self, /, m: _ToIntStrict12D, n: _ToIntStrict1D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, 1d
    def var(self, /, m: _ToIntStrict3D, n: _ToIntStrict1D) -> onp.Array3D[np.float64]: ...
    @overload  # 1d|2d|3d, 2d
    def var(self, /, m: _ToIntStrict123D, n: _ToIntStrict2D) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def var(self, /, m: _ToIntND, n: _ToIntMaxND) -> onp.ArrayND[np.float64, _WorkaroundForPyright]: ...

    #
    @overload  # ?d, 0d|Nd  (workaround)
    def cov(self, /, m: _ToIntJustND, n: _ToIntMaxND) -> _Array2ND[np.float64]: ...
    @overload  # Nd, ?d  (workaround)
    def cov(self, /, m: _ToIntND, n: _ToIntJustND) -> _Array2ND[np.float64]: ...
    @overload  # 1d, 0d
    def cov(self, /, m: _ToIntStrict1D, n: onp.ToJustInt) -> onp.Array2D[np.float64]: ...
    @overload  # 2d, 0d
    def cov(self, /, m: _ToIntStrict2D, n: onp.ToJustInt) -> onp.Array3D[np.float64]: ...
    @overload  # 3d, 0d
    def cov(self, /, m: _ToIntStrict3D, n: onp.ToJustInt) -> onp.Array4D[np.float64]: ...
    @overload  # 1d|2d, 1d
    def cov(self, /, m: _ToIntStrict12D, n: _ToIntStrict1D) -> onp.Array3D[np.float64]: ...
    @overload  # 3d, 1d
    def cov(self, /, m: _ToIntStrict3D, n: _ToIntStrict1D) -> onp.Array4D[np.float64]: ...
    @overload  # 1d|2d|3d, 2d
    def cov(self, /, m: _ToIntStrict123D, n: _ToIntStrict2D) -> onp.Array4D[np.float64]: ...
    @overload  # fallback
    def cov(self, /, m: _ToIntND, n: _ToIntMaxND) -> _Array2ND[np.float64]: ...

    #
    @overload  # ?d, 0d|Nd, None  (workaround)
    def rvs(
        self, /, m: _ToIntJustND, n: _ToIntMaxND, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> _Array1ND[np.int_]: ...
    @overload  # 1d, 0d, None
    def rvs(
        self, /, m: _ToIntStrict1D, n: onp.ToJustInt, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.int_]: ...
    @overload  # 2d, 0d, None
    def rvs(
        self, /, m: _ToIntStrict2D, n: onp.ToJustInt, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.int_]: ...
    @overload  # 3d, 0d, None
    def rvs(
        self, /, m: _ToIntStrict3D, n: onp.ToJustInt, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.int_]: ...
    @overload  # Nd, ?d, None  (workaround)
    def rvs(
        self, /, m: _ToIntND, n: _ToIntJustND, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> _Array1ND[np.int_]: ...
    @overload  # 1d|2d, 1d, None
    def rvs(
        self, /, m: _ToIntStrict12D, n: _ToIntStrict1D, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.int_]: ...
    @overload  # 3d, 1d, None
    def rvs(
        self, /, m: _ToIntStrict3D, n: _ToIntStrict1D, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.int_]: ...
    @overload  # 1d|2d|3d, 2d, None
    def rvs(
        self, /, m: _ToIntStrict123D, n: _ToIntStrict2D, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.int_]: ...
    @overload  # Nd, 0d|Nd, ?d  (workaround)
    def rvs(
        self, /, m: _ToIntND, n: _ToIntMaxND, size: _JustAnyShape, random_state: onp.random.ToRNG | None = None
    ) -> onp.ArrayND[np.int_]: ...
    @overload  # Nd, 0d|Nd, 0d
    def rvs(
        self, /, m: _ToIntND, n: _ToIntMaxND, size: tuple[()], random_state: onp.random.ToRNG | None = None
    ) -> onp.Array1D[np.int_]: ...
    @overload  # Nd, 0d|Nd, 1d
    def rvs(
        self, /, m: _ToIntND, n: _ToIntMaxND, size: int | tuple[int], random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.int_]: ...
    @overload  # Nd, 0d|Nd, 2d
    def rvs(
        self, /, m: _ToIntND, n: _ToIntMaxND, size: tuple[int, int], random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.int_]: ...
    @overload  # fallback
    def rvs(
        self, /, m: _ToIntND, n: _ToIntMaxND, size: tuple[int, ...] | None = None, random_state: onp.random.ToRNG | None = None
    ) -> _Array1ND[np.int_]: ...

# `_ShapeT_co` represents the shape of the mean
class multivariate_hypergeom_frozen(multi_rv_frozen[multivariate_hypergeom_gen], Generic[_ShapeT_co]):
    M: Final[np.int_ | Any]
    m: Final[onp.ArrayND[np.int_ | Any]]
    n: Final[onp.ArrayND[np.int_ | Any]]

    @overload  # Nd, 0d
    def __init__[ShapeT: tuple[int, ...]](
        self: multivariate_hypergeom_frozen[ShapeT],
        /,
        m: onp.ArrayND[npc.integer, ShapeT],
        n: onp.ToJustInt,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d, 0d
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[int]],
        /,
        m: _ToIntStrict1D,
        n: onp.ToJustInt,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 2d, 0d
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[int, int]],
        /,
        m: _ToIntStrict2D,
        n: onp.ToJustInt,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 3d, 0d
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[int, int, int]],
        /,
        m: _ToIntStrict3D,
        n: onp.ToJustInt,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # ?d, Nd  (workaround)
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[Any, ...]],
        /,
        m: _ToIntJustND,
        n: _ToIntND,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # Nd, ?d  (workaround)
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[Any, ...]],
        /,
        m: _ToIntND,
        n: _ToIntJustND,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d|2d, 1d
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[int, int]],
        /,
        m: _ToIntStrict12D,
        n: _ToIntStrict1D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 3d, 1d
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[int, int, int]],
        /,
        m: _ToIntStrict3D,
        n: _ToIntStrict1D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d|2d|3d, 2d
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[int, int, int]],
        /,
        m: _ToIntStrict123D,
        n: _ToIntStrict2D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # fallback
    def __init__(
        self: multivariate_hypergeom_frozen[tuple[Any, ...]], /, m: _ToIntND, n: _ToIntMaxND, seed: onp.random.ToRNG | None = None
    ) -> None: ...

    #
    @overload  # ?d, ?d|1d  (workaround)
    def logpmf(
        self: multivariate_hypergeom_frozen[_JustAnyShape], /, x: _ToIntJustND | _ToIntStrict1D
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 2d  (workaround)
    def logpmf(self: multivariate_hypergeom_frozen[_JustAnyShape], /, x: _ToIntStrict2D) -> _Array1ND[np.float64]: ...
    @overload  # ?d, 3d  (workaround)
    def logpmf(self: multivariate_hypergeom_frozen[_JustAnyShape], /, x: _ToIntStrict3D) -> _Array2ND[np.float64]: ...
    @overload  # 1d, ?d  (workaround)
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntStrict1D) -> np.float64: ...
    @overload  # 1d, 2d
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 3d
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 2d, ?d  (workaround)
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int, int]], /, x: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 2d, 1d|2d
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int, int]], /, x: _ToIntStrict12D) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 3d
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int, int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, ?d  (workaround)
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int, int, int]], /, x: _ToIntJustND) -> _Array2ND[np.float64]: ...
    @overload  # 3d, 1d|2d|3d
    def logpmf(self: multivariate_hypergeom_frozen[tuple[int, int, int]], /, x: _ToIntStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpmf(self, /, x: _ToIntND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpmf`
    @overload  # ?d, ?d|1d  (workaround)
    def pmf(
        self: multivariate_hypergeom_frozen[_JustAnyShape], /, x: _ToIntJustND | _ToIntStrict1D
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 2d  (workaround)
    def pmf(self: multivariate_hypergeom_frozen[_JustAnyShape], /, x: _ToIntStrict2D) -> _Array1ND[np.float64]: ...
    @overload  # ?d, 3d  (workaround)
    def pmf(self: multivariate_hypergeom_frozen[_JustAnyShape], /, x: _ToIntStrict3D) -> _Array2ND[np.float64]: ...
    @overload  # 1d, ?d  (workaround)
    def pmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d
    def pmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntStrict1D) -> np.float64: ...
    @overload  # 1d, 2d
    def pmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 3d
    def pmf(self: multivariate_hypergeom_frozen[tuple[int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 2d, ?d  (workaround)
    def pmf(self: multivariate_hypergeom_frozen[tuple[int, int]], /, x: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 2d, 1d|2d
    def pmf(self: multivariate_hypergeom_frozen[tuple[int, int]], /, x: _ToIntStrict12D) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 3d
    def pmf(self: multivariate_hypergeom_frozen[tuple[int, int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, ?d  (workaround)
    def pmf(self: multivariate_hypergeom_frozen[tuple[int, int, int]], /, x: _ToIntJustND) -> _Array2ND[np.float64]: ...
    @overload  # 3d, 1d|2d|3d
    def pmf(self: multivariate_hypergeom_frozen[tuple[int, int, int]], /, x: _ToIntStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pmf(self, /, x: _ToIntND) -> onp.ArrayND[np.float64] | Any: ...

    #
    def mean[ShapeT: tuple[int, ...]](self: multivariate_hypergeom_frozen[ShapeT], /) -> onp.ArrayND[np.float64, ShapeT]: ...
    def var[ShapeT: tuple[int, ...]](self: multivariate_hypergeom_frozen[ShapeT], /) -> onp.ArrayND[np.float64, ShapeT]: ...

    #
    @overload  # ?d  (workaround)
    def cov(self: multivariate_hypergeom_frozen[_JustAnyShape], /) -> _Array2ND[np.float64]: ...
    @overload  # 1d
    def cov(self: multivariate_hypergeom_frozen[tuple[int]], /) -> onp.Array2D[np.float64]: ...
    @overload  # 2d
    def cov(self: multivariate_hypergeom_frozen[tuple[int, int]], /) -> onp.Array3D[np.float64]: ...
    @overload  # 3d
    def cov(self: multivariate_hypergeom_frozen[tuple[int, int, int]], /) -> onp.Array4D[np.float64]: ...
    @overload  # fallback
    def cov(self, /) -> _Array2ND[np.float64]: ...

    #
    @overload  # ?d, ?d  (workaround)
    def rvs(self, /, size: _JustAnyShape, random_state: onp.random.ToRNG | None = None) -> _Array1ND[np.int_]: ...
    @overload  # ?d, 0d
    def rvs(self, /, size: tuple[()] | None, random_state: onp.random.ToRNG | None = None) -> onp.Array1D[np.int_]: ...
    @overload  # ?d, 1d
    def rvs(self, /, size: int | tuple[int] = 1, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[np.int_]: ...
    @overload  # ?d, 2d
    def rvs(self, /, size: tuple[int, int], random_state: onp.random.ToRNG | None = None) -> onp.Array3D[np.int_]: ...
    @overload  # fallback
    def rvs(self, /, size: tuple[int, ...], random_state: onp.random.ToRNG | None = None) -> _Array1ND[np.int_]: ...

type _RandomTableRVSMethod = Literal["boyett", "patefield"]

class random_table_gen(multi_rv_generic):
    def __call__(
        self, /, row: onp.ToJustIntND, col: onp.ToJustIntND, *, seed: onp.random.ToRNG | None = None
    ) -> random_table_frozen: ...

    #
    def logpmf(self, /, x: onp.ToFloatND, row: onp.ToJustIntND, col: onp.ToJustIntND) -> np.float64 | Any: ...
    def pmf(self, /, x: onp.ToFloatND, row: onp.ToJustIntND, col: onp.ToJustIntND) -> np.float64 | Any: ...

    #
    def mean(self, /, row: onp.ToJustIntND, col: onp.ToJustIntND) -> onp.Array2D[np.float64]: ...

    # NOTE: the docstring example incorrectly suggest a float64 return dtype
    @overload
    def rvs(
        self,
        /,
        row: onp.ToJustIntND,
        col: onp.ToJustIntND,
        *,
        size: None = None,
        method: _RandomTableRVSMethod | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.int_]: ...
    @overload
    def rvs(
        self,
        /,
        row: onp.ToJustIntND,
        col: onp.ToJustIntND,
        *,
        size: _ToSize1D,
        method: _RandomTableRVSMethod | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array3D[np.int_]: ...
    @overload
    def rvs(
        self,
        /,
        row: onp.ToJustIntND,
        col: onp.ToJustIntND,
        *,
        size: _ToSizeND,
        method: _RandomTableRVSMethod | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> _Array3ND[np.int_]: ...

class random_table_frozen(multi_rv_frozen[random_table_gen]):
    # pyrefly: ignore [bad-override]
    __class_getitem__: ClassVar[None] = None  # type:ignore[assignment]  # pyright:ignore[reportIncompatibleMethodOverride]  # ty:ignore[incompatible-attribute-override]

    def __init__(self, /, row: onp.ToJustIntND, col: onp.ToJustIntND, *, seed: onp.random.ToRNG | None = None) -> None: ...

    #
    def logpmf(self, /, x: onp.ToFloatND) -> np.float64 | Any: ...
    def pmf(self, /, x: onp.ToFloatND) -> np.float64 | Any: ...

    #
    def mean(self, /) -> onp.Array2D[np.float64]: ...

    #
    @overload
    def rvs(
        self, /, size: None = None, method: _RandomTableRVSMethod | None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array2D[np.int_]: ...
    @overload
    def rvs(
        self, /, size: _ToSize1D, method: _RandomTableRVSMethod | None = None, random_state: onp.random.ToRNG | None = None
    ) -> onp.Array3D[np.int_]: ...
    @overload
    def rvs(
        self, /, size: _ToSizeND, method: _RandomTableRVSMethod | None = None, random_state: onp.random.ToRNG | None = None
    ) -> _Array3ND[np.int_]: ...

class dirichlet_multinomial_gen(multi_rv_generic):
    @overload  # Nd, 0d
    def __call__[ShapeT: tuple[int, ...]](
        self, /, alpha: onp.ArrayND[npc.floating | npc.integer, ShapeT], n: onp.ToJustInt, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen[ShapeT]: ...
    @overload  # 1d, 0d
    def __call__(
        self, /, alpha: _ToRealStrict1D, n: onp.ToJustInt, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen[tuple[int]]: ...
    @overload  # ?d, Nd  (workaround)
    def __call__(
        self, /, alpha: _ToFloatJustND, n: _ToIntND, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen: ...
    @overload  # Nd, ?d  (workaround)
    def __call__(
        self, /, alpha: onp.ToFloatND, n: _ToIntJustND, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen: ...
    @overload  # 2d, <=1d
    def __call__(
        self, /, alpha: _ToRealStrict2D, n: _ToIntStrictMax1D, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen[tuple[int, int]]: ...
    @overload  # 1d|2d, 1d
    def __call__(
        self, /, alpha: _ToRealStrict12D, n: _ToIntStrict1D, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen[tuple[int, int]]: ...
    @overload  # 3d, <=2d
    def __call__(
        self, /, alpha: _ToRealStrict3D, n: _ToIntStrictMax2D, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen[tuple[int, int, int]]: ...
    @overload  # 1d|2d|3d, 2d
    def __call__(
        self, /, alpha: _ToRealStrict123D, n: _ToIntStrict2D, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen[tuple[int, int, int]]: ...
    @overload  # fallback
    def __call__(
        self, /, alpha: onp.ToFloatND, n: _ToJustIntMaxND, seed: onp.random.ToRNG | None = None
    ) -> dirichlet_multinomial_frozen: ...

    #
    @overload  # ?d, Nd, <=Nd  (workaround)
    def logpmf(self, /, x: _ToIntJustND, alpha: onp.ToFloatND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, ?d, <=Nd  (workaround)
    def logpmf(self, /, x: _ToIntND, alpha: _ToFloatJustND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, Nd, ?d  (workaround)
    def logpmf(self, /, x: _ToIntND, alpha: onp.ToFloatND, n: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d, 0d
    def logpmf(self, /, x: _ToIntStrict1D, alpha: _ToRealStrict1D, n: onp.ToJustInt) -> np.float64: ...
    @overload  # 1d, 2d, <=1d
    def logpmf(self, /, x: _ToIntStrict1D, alpha: _ToRealStrict2D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 1d|2d, <=1d
    def logpmf(self, /, x: _ToIntStrict2D, alpha: _ToRealStrict12D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d|2d, 1d|2d, 1d
    def logpmf(self, /, x: _ToIntStrict12D, alpha: _ToRealStrict12D, n: _ToIntStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d|2d|3d, 3d, <=2d
    def logpmf(self, /, x: _ToIntStrict123D, alpha: _ToRealStrict3D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, 1d|2d|3d, <=2d
    def logpmf(self, /, x: _ToIntStrict3D, alpha: _ToRealStrict123D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # 1d|2d|3d, 1d|2d|3d, 2d
    def logpmf(self, /, x: _ToIntStrict123D, alpha: _ToRealStrict123D, n: _ToIntStrict2D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpmf(self, /, x: onp.ToIntND, alpha: onp.ToFloatND, n: _ToJustIntMaxND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpmf`
    @overload  # ?d, Nd, <=Nd  (workaround)
    def pmf(self, /, x: _ToIntJustND, alpha: onp.ToFloatND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, ?d, <=Nd  (workaround)
    def pmf(self, /, x: _ToIntND, alpha: _ToFloatJustND, n: _ToIntMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # Nd, Nd, ?d  (workaround)
    def pmf(self, /, x: _ToIntND, alpha: onp.ToFloatND, n: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d, 0d
    def pmf(self, /, x: _ToIntStrict1D, alpha: _ToRealStrict1D, n: onp.ToJustInt) -> np.float64: ...
    @overload  # 1d, 2d, <=1d
    def pmf(self, /, x: _ToIntStrict1D, alpha: _ToRealStrict2D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 1d|2d, <=1d
    def pmf(self, /, x: _ToIntStrict2D, alpha: _ToRealStrict12D, n: _ToIntStrictMax1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d|2d, 1d|2d, 1d
    def pmf(self, /, x: _ToIntStrict12D, alpha: _ToRealStrict12D, n: _ToIntStrict1D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d|2d|3d, 3d, <=2d
    def pmf(self, /, x: _ToIntStrict123D, alpha: _ToRealStrict3D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, 1d|2d|3d, <=2d
    def pmf(self, /, x: _ToIntStrict3D, alpha: _ToRealStrict123D, n: _ToIntStrictMax2D) -> onp.Array2D[np.float64]: ...
    @overload  # 1d|2d|3d, 1d|2d|3d, 2d
    def pmf(self, /, x: _ToIntStrict123D, alpha: _ToRealStrict123D, n: _ToIntStrict2D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pmf(self, /, x: onp.ToIntND, alpha: onp.ToFloatND, n: _ToJustIntMaxND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `__call__`
    @overload  # Nd, 0d
    def mean[ShapeT: tuple[int, ...]](
        self, /, alpha: onp.ArrayND[npc.floating | npc.integer, ShapeT], n: onp.ToJustInt
    ) -> onp.ArrayND[np.float64, ShapeT]: ...
    @overload  # 1d, 0d
    def mean(self, /, alpha: _ToRealStrict1D, n: onp.ToJustInt) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, Nd  (workaround)
    def mean(self, /, alpha: _ToFloatJustND, n: _ToIntND) -> _Array1ND[np.float64]: ...
    @overload  # Nd, ?d  (workaround)
    def mean(self, /, alpha: onp.ToFloatND, n: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 2d, <=1d
    def mean(self, /, alpha: _ToRealStrict2D, n: _ToIntStrictMax1D) -> onp.Array2D[np.float64]: ...
    @overload  # 1d|2d, 1d
    def mean(self, /, alpha: _ToRealStrict12D, n: _ToIntStrict1D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, <=2d
    def mean(self, /, alpha: _ToRealStrict3D, n: _ToIntStrictMax2D) -> onp.Array3D[np.float64]: ...
    @overload  # 1d|2d|3d, 2d
    def mean(self, /, alpha: _ToRealStrict123D, n: _ToIntStrict2D) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def mean(self, /, alpha: onp.ToFloatND, n: _ToJustIntMaxND) -> onp.ArrayND[np.float64, _WorkaroundForPyright]: ...

    # keep in sync with `mean`
    @overload  # Nd, 0d
    def var[ShapeT: tuple[int, ...]](
        self, /, alpha: onp.ArrayND[npc.floating | npc.integer, ShapeT], n: onp.ToJustInt
    ) -> onp.ArrayND[np.float64, ShapeT]: ...
    @overload  # 1d, 0d
    def var(self, /, alpha: _ToRealStrict1D, n: onp.ToJustInt) -> onp.Array1D[np.float64]: ...
    @overload  # ?d, Nd  (workaround)
    def var(self, /, alpha: _ToFloatJustND, n: _ToIntND) -> _Array1ND[np.float64]: ...
    @overload  # Nd, ?d  (workaround)
    def var(self, /, alpha: onp.ToFloatND, n: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 2d, <=1d
    def var(self, /, alpha: _ToRealStrict2D, n: _ToIntStrictMax1D) -> onp.Array2D[np.float64]: ...
    @overload  # 1d|2d, 1d
    def var(self, /, alpha: _ToRealStrict12D, n: _ToIntStrict1D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, <=2d
    def var(self, /, alpha: _ToRealStrict3D, n: _ToIntStrictMax2D) -> onp.Array3D[np.float64]: ...
    @overload  # 1d|2d|3d, 2d
    def var(self, /, alpha: _ToRealStrict123D, n: _ToIntStrict2D) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def var(self, /, alpha: onp.ToFloatND, n: _ToJustIntMaxND) -> onp.ArrayND[np.float64, _WorkaroundForPyright]: ...

    #
    @overload  # ?d, <=Nd  (workaround)
    def cov(self, /, alpha: _ToFloatJustND, n: _ToIntMaxND) -> _Array2ND[np.float64]: ...
    @overload  # 1d, 0d
    def cov(self, /, alpha: _ToRealStrict1D, n: onp.ToJustInt) -> onp.Array2D[np.float64]: ...
    @overload  # Nd, ?d  (workaround)
    def cov(self, /, alpha: onp.ToFloatND, n: _ToIntJustND) -> _Array2ND[np.float64]: ...
    @overload  # 2d, <=1d
    def cov(self, /, alpha: _ToRealStrict2D, n: _ToIntStrictMax1D) -> onp.Array3D[np.float64]: ...
    @overload  # 1d|2d, 1d
    def cov(self, /, alpha: _ToRealStrict12D, n: _ToIntStrict1D) -> onp.Array3D[np.float64]: ...
    @overload  # 3d, <=2d
    def cov(self, /, alpha: _ToRealStrict3D, n: _ToIntStrictMax2D) -> onp.Array4D[np.float64]: ...
    @overload  # 1d|2d|3d, 2d
    def cov(self, /, alpha: _ToRealStrict123D, n: _ToIntStrict2D) -> onp.Array4D[np.float64]: ...
    @overload  # fallback
    def cov(self, /, alpha: onp.ToFloatND, n: _ToJustIntMaxND) -> onp.ArrayND[np.float64]: ...

# `_ShapeT_co` represents the shape of the mean
class dirichlet_multinomial_frozen(multi_rv_frozen[dirichlet_multinomial_gen], Generic[_ShapeT_co]):
    alpha: _Array1ND[np.float64 | Any]
    n: onp.ArrayND[np.int_ | Any]  # broadcasted against alpha

    @overload  # Nd, 0d
    def __init__[ShapeT: tuple[int, ...]](
        self: dirichlet_multinomial_frozen[ShapeT],
        /,
        alpha: onp.ArrayND[npc.floating | npc.integer, ShapeT],
        n: onp.ToJustInt,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d, 0d
    def __init__(
        self: dirichlet_multinomial_frozen[tuple[int]],
        /,
        alpha: _ToRealStrict1D,
        n: onp.ToJustInt,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # ?d, Nd  (workaround)
    def __init__(
        self: dirichlet_multinomial_frozen[tuple[Any, ...]],
        /,
        alpha: _ToFloatJustND,
        n: _ToIntND,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # Nd, ?d  (workaround)
    def __init__(
        self: dirichlet_multinomial_frozen[tuple[Any, ...]],
        /,
        alpha: onp.ToFloatND,
        n: _ToIntJustND,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 2d, <=1d
    def __init__(
        self: dirichlet_multinomial_frozen[tuple[int, int]],
        /,
        alpha: _ToRealStrict2D,
        n: _ToIntStrictMax1D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d|2d, 1d
    def __init__(
        self: dirichlet_multinomial_frozen[tuple[int, int]],
        /,
        alpha: _ToRealStrict12D,
        n: _ToIntStrict1D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 3d, <=2d
    def __init__(
        self: dirichlet_multinomial_frozen[tuple[int, int, int]],
        /,
        alpha: _ToRealStrict3D,
        n: _ToIntStrictMax2D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d|2d|3d, 2d
    def __init__(
        self: dirichlet_multinomial_frozen[tuple[int, int, int]],
        /,
        alpha: _ToRealStrict123D,
        n: _ToIntStrict2D,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # fallback
    def __init__(self, /, alpha: onp.ToFloatND, n: _ToJustIntMaxND, seed: onp.random.ToRNG | None = None) -> None: ...

    #
    @overload  # ?d, ?d|1d  (workaround)
    def logpmf(
        self: dirichlet_multinomial_frozen[_JustAnyShape], /, x: _ToIntJustND | _ToIntStrict1D
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 2d  (workaround)
    def logpmf(self: dirichlet_multinomial_frozen[_JustAnyShape], /, x: _ToIntStrict2D) -> _Array1ND[np.float64]: ...
    @overload  # ?d, 3d  (workaround)
    def logpmf(self: dirichlet_multinomial_frozen[_JustAnyShape], /, x: _ToIntStrict3D) -> _Array2ND[np.float64]: ...
    @overload  # 1d, ?d  (workaround)
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntStrict1D) -> np.float64: ...
    @overload  # 1d, 2d
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 3d
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 2d, ?d  (workaround)
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int, int]], /, x: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 2d, 1d|2d
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int, int]], /, x: _ToIntStrict12D) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 3d
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int, int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, ?d  (workaround)
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int, int, int]], /, x: _ToIntJustND) -> _Array2ND[np.float64]: ...
    @overload  # 3d, 1d|2d|3d
    def logpmf(self: dirichlet_multinomial_frozen[tuple[int, int, int]], /, x: _ToIntStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpmf(self, /, x: onp.ToIntND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpmf`
    @overload  # ?d, ?d|1d  (workaround)
    def pmf(
        self: dirichlet_multinomial_frozen[_JustAnyShape], /, x: _ToIntJustND | _ToIntStrict1D
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 2d  (workaround)
    def pmf(self: dirichlet_multinomial_frozen[_JustAnyShape], /, x: _ToIntStrict2D) -> _Array1ND[np.float64]: ...
    @overload  # ?d, 3d  (workaround)
    def pmf(self: dirichlet_multinomial_frozen[_JustAnyShape], /, x: _ToIntStrict3D) -> _Array2ND[np.float64]: ...
    @overload  # 1d, ?d  (workaround)
    def pmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, 1d
    def pmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntStrict1D) -> np.float64: ...
    @overload  # 1d, 2d
    def pmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # 1d, 3d
    def pmf(self: dirichlet_multinomial_frozen[tuple[int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 2d, ?d  (workaround)
    def pmf(self: dirichlet_multinomial_frozen[tuple[int, int]], /, x: _ToIntJustND) -> _Array1ND[np.float64]: ...
    @overload  # 2d, 1d|2d
    def pmf(self: dirichlet_multinomial_frozen[tuple[int, int]], /, x: _ToIntStrict12D) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, 3d
    def pmf(self: dirichlet_multinomial_frozen[tuple[int, int]], /, x: _ToIntStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, ?d  (workaround)
    def pmf(self: dirichlet_multinomial_frozen[tuple[int, int, int]], /, x: _ToIntJustND) -> _Array2ND[np.float64]: ...
    @overload  # 3d, 1d|2d|3d
    def pmf(self: dirichlet_multinomial_frozen[tuple[int, int, int]], /, x: _ToIntStrict123D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pmf(self, /, x: onp.ToIntND) -> onp.ArrayND[np.float64] | Any: ...

    #
    def mean[ShapeT: tuple[int, ...]](self: dirichlet_multinomial_frozen[ShapeT], /) -> onp.ArrayND[np.float64, ShapeT]: ...
    def var[ShapeT: tuple[int, ...]](self: dirichlet_multinomial_frozen[ShapeT], /) -> onp.ArrayND[np.float64, ShapeT]: ...

    #
    @overload  # ?d  (workaround)
    def cov(self: dirichlet_multinomial_frozen[_JustAnyShape], /) -> _Array2ND[np.float64]: ...
    @overload  # 1d
    def cov(self: dirichlet_multinomial_frozen[tuple[int]], /) -> onp.Array2D[np.float64]: ...
    @overload  # 2d
    def cov(self: dirichlet_multinomial_frozen[tuple[int, int]], /) -> onp.Array3D[np.float64]: ...
    @overload  # 3d
    def cov(self: dirichlet_multinomial_frozen[tuple[int, int, int]], /) -> onp.Array4D[np.float64]: ...
    @overload  # fallback
    def cov(self, /) -> onp.ArrayND[np.float64]: ...

class vonmises_fisher_gen(multi_rv_generic):
    def __call__(
        self, /, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1, seed: onp.random.ToRNG | None = None
    ) -> vonmises_fisher_frozen: ...

    #
    @overload  # ?d  (workaround)
    def logpdf(
        self, /, x: _ToFloatJustND, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d
    def logpdf(self, /, x: onp.ToFloatStrict1D, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1) -> np.float64: ...
    @overload  # 2d
    def logpdf(
        self, /, x: onp.ToFloatStrict2D, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def logpdf(
        self, /, x: onp.ToFloatStrict3D, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpdf(
        self, /, x: onp.ToFloatND, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # ?d  (workaround)
    def pdf(
        self, /, x: _ToFloatJustND, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d
    def pdf(self, /, x: onp.ToFloatStrict1D, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1) -> np.float64: ...
    @overload  # 2d
    def pdf(
        self, /, x: onp.ToFloatStrict2D, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def pdf(
        self, /, x: onp.ToFloatStrict3D, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pdf(
        self, /, x: onp.ToFloatND, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1
    ) -> onp.ArrayND[np.float64] | Any: ...

    #
    def entropy(self, /, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1) -> np.float64: ...

    #
    @overload  # 0d
    def rvs(
        self,
        /,
        mu: onp.ToFloat1D | None = None,
        kappa: onp.ToFloat = 1,
        *,
        size: tuple[()] | None,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 1d
    def rvs(
        self,
        /,
        mu: onp.ToFloat1D | None = None,
        kappa: onp.ToFloat = 1,
        size: _ToSize1D = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # 2d
    def rvs(
        self,
        /,
        mu: onp.ToFloat1D | None = None,
        kappa: onp.ToFloat = 1,
        *,
        size: _ToSize2D,
        random_state: onp.random.ToRNG | None = None,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # >=3d
    def rvs(
        self,
        /,
        mu: onp.ToFloat1D | None = None,
        kappa: onp.ToFloat = 1,
        *,
        size: _ToSize3ND,
        random_state: onp.random.ToRNG | None = None,
    ) -> _Array3ND[np.float64]: ...
    @overload  # fallback
    def rvs(
        self,
        /,
        mu: onp.ToFloat1D | None = None,
        kappa: onp.ToFloat = 1,
        size: _ToSizeND | None = 1,
        random_state: onp.random.ToRNG | None = None,
    ) -> _Array1ND[np.float64]: ...

    #
    def fit(self, /, x: onp.ToFloatND) -> tuple[onp.Array1D[np.float64], float]: ...

class vonmises_fisher_frozen(multi_rv_frozen[vonmises_fisher_gen]):
    dim: Final[int]
    mu: Final[onp.Array1D[np.float64 | Any]]
    kappa: Final[float | Any]

    def __init__(
        self, /, mu: onp.ToFloat1D | None = None, kappa: onp.ToFloat = 1, seed: onp.random.ToRNG | None = None
    ) -> None: ...

    #
    @overload  # ?d  (workaround)
    def logpdf(self, /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d
    def logpdf(self, /, x: onp.ToFloatStrict1D) -> np.float64: ...
    @overload  # 2d
    def logpdf(self, /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def logpdf(self, /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def logpdf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # ?d  (workaround)
    def pdf(self, /, x: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d
    def pdf(self, /, x: onp.ToFloatStrict1D) -> np.float64: ...
    @overload  # 2d
    def pdf(self, /, x: onp.ToFloatStrict2D) -> onp.Array1D[np.float64]: ...
    @overload  # 3d
    def pdf(self, /, x: onp.ToFloatStrict3D) -> onp.Array2D[np.float64]: ...
    @overload  # fallback
    def pdf(self, /, x: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

    #
    def entropy(self, /) -> np.float64: ...

    #
    @overload  # 0d
    def rvs(self, /, size: tuple[()] | None, random_state: onp.random.ToRNG | None = None) -> onp.Array1D[np.float64]: ...
    @overload  # 1d
    def rvs(self, /, size: _ToSize1D = 1, random_state: onp.random.ToRNG | None = None) -> onp.Array2D[np.float64]: ...
    @overload  # 2d
    def rvs(self, /, size: _ToSize2D, random_state: onp.random.ToRNG | None = None) -> onp.Array3D[np.float64]: ...
    @overload  # >=3d
    def rvs(self, /, size: _ToSize3ND, random_state: onp.random.ToRNG | None = None) -> _Array3ND[np.float64]: ...
    @overload  # fallback
    def rvs(self, /, size: _ToSizeND | None = 1, random_state: onp.random.ToRNG | None = None) -> _Array1ND[np.float64]: ...

class normal_inverse_gamma_gen(multi_rv_generic):
    @overload  # 0d, 0d, 0d, 0d
    def __call__(
        self,
        /,
        mu: onp.ToFloat = 0,
        lmbda: onp.ToFloat = 1,
        a: onp.ToFloat = 1,
        b: onp.ToFloat = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen[tuple[()]]: ...
    @overload  # ?d, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def __call__(
        self,
        /,
        mu: _ToFloatJustND,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen: ...
    @overload  # 0d|Nd, ?d, 0d|Nd, 0d|Nd  (workaround)
    def __call__(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        *,
        lmbda: _ToFloatJustND,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen: ...
    @overload  # 0d|Nd, 0d|Nd, ?d, 0d|Nd  (workaround)
    def __call__(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        *,
        a: _ToFloatJustND,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, ?d  (workaround)
    def __call__(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        *,
        b: _ToFloatJustND,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen: ...
    @overload  # 1d, <=1d, <=1d, <=1d
    def __call__(
        self,
        /,
        mu: onp.ToFloatStrict1D,
        lmbda: _ToFloatStrictMax1D = 1,
        a: _ToFloatStrictMax1D = 1,
        b: _ToFloatStrictMax1D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen[tuple[int]]: ...
    @overload  # 2d, <=2d, <=2d, <=2d
    def __call__(
        self,
        /,
        mu: onp.ToFloatStrict2D,
        lmbda: _ToFloatStrictMax2D = 1,
        a: _ToFloatStrictMax2D = 1,
        b: _ToFloatStrictMax2D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen[tuple[int, int]]: ...
    @overload  # 3d, <=3d, <=3d, <=3d
    def __call__(
        self,
        /,
        mu: onp.ToFloatStrict3D,
        lmbda: _ToFloatStrictMax3D = 1,
        a: _ToFloatStrictMax3D = 1,
        b: _ToFloatStrictMax3D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen[tuple[int, int, int]]: ...
    @overload  # fallback
    def __call__(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> normal_inverse_gamma_frozen: ...

    #
    @overload  # 0d, 0d, 0d, 0d, 0d, 0d
    def logpdf(
        self,
        /,
        x: onp.ToFloat,
        s2: onp.ToFloat,
        mu: onp.ToFloat = 0,
        lmbda: onp.ToFloat = 1,
        a: onp.ToFloat = 1,
        b: onp.ToFloat = 1,
    ) -> np.float64: ...
    @overload  # ?d, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def logpdf(
        self,
        /,
        x: _ToFloatJustND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, ?d, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def logpdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatJustND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, ?d, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def logpdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatJustND,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, ?d, 0d|Nd, 0d|Nd  (workaround)
    def logpdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        *,
        lmbda: _ToFloatJustND,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, ?d, 0d|Nd  (workaround)
    def logpdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        *,
        a: _ToFloatJustND,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, ?d  (workaround)
    def logpdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        *,
        b: _ToFloatJustND,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, <=1d, <=1d, <=1d, <=1d, <=1d
    def logpdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        s2: _ToFloatStrictMax1D,
        mu: _ToFloatStrictMax1D = 0,
        lmbda: _ToFloatStrictMax1D = 1,
        a: _ToFloatStrictMax1D = 1,
        b: _ToFloatStrictMax1D = 1,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 0d, 1d, <=1d, <=1d, <=1d, <=1d
    def logpdf(
        self,
        /,
        x: onp.ToFloat,
        s2: onp.ToFloatStrict1D,
        mu: _ToFloatStrictMax1D = 0,
        lmbda: _ToFloatStrictMax1D = 1,
        a: _ToFloatStrictMax1D = 1,
        b: _ToFloatStrictMax1D = 1,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, <=2d, <=2d, <=2d, <=2d, <=2d
    def logpdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        s2: _ToFloatStrictMax2D,
        mu: _ToFloatStrictMax2D = 0,
        lmbda: _ToFloatStrictMax2D = 1,
        a: _ToFloatStrictMax2D = 1,
        b: _ToFloatStrictMax2D = 1,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # <=1d, 2d, <=2d, <=2d, <=2d, <=2d
    def logpdf(
        self,
        /,
        x: _ToFloatStrictMax1D,
        s2: onp.ToFloatStrict2D,
        mu: _ToFloatStrictMax2D = 0,
        lmbda: _ToFloatStrictMax2D = 1,
        a: _ToFloatStrictMax2D = 1,
        b: _ToFloatStrictMax2D = 1,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, <=3d, <=3d, <=3d, <=3d, <=3d
    def logpdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        s2: _ToFloatStrictMax3D,
        mu: _ToFloatStrictMax3D = 0,
        lmbda: _ToFloatStrictMax3D = 1,
        a: _ToFloatStrictMax3D = 1,
        b: _ToFloatStrictMax3D = 1,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # <=2d, 3d, <=3d, <=3d, <=3d, <=3d
    def logpdf(
        self,
        /,
        x: _ToFloatStrictMax2D,
        s2: onp.ToFloatStrict3D,
        mu: _ToFloatStrictMax3D = 0,
        lmbda: _ToFloatStrictMax3D = 1,
        a: _ToFloatStrictMax3D = 1,
        b: _ToFloatStrictMax3D = 1,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def logpdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # 0d, 0d, 0d, 0d, 0d, 0d
    def pdf(
        self,
        /,
        x: onp.ToFloat,
        s2: onp.ToFloat,
        mu: onp.ToFloat = 0,
        lmbda: onp.ToFloat = 1,
        a: onp.ToFloat = 1,
        b: onp.ToFloat = 1,
    ) -> np.float64: ...
    @overload  # ?d, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatJustND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, ?d, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatJustND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, ?d, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatJustND,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, ?d, 0d|Nd, 0d|Nd  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        *,
        lmbda: _ToFloatJustND,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, ?d, 0d|Nd  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        *,
        a: _ToFloatJustND,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, ?d  (workaround)
    def pdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        *,
        b: _ToFloatJustND,
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 1d, <=1d, <=1d, <=1d, <=1d, <=1d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict1D,
        s2: _ToFloatStrictMax1D,
        mu: _ToFloatStrictMax1D = 0,
        lmbda: _ToFloatStrictMax1D = 1,
        a: _ToFloatStrictMax1D = 1,
        b: _ToFloatStrictMax1D = 1,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 0d, 1d, <=1d, <=1d, <=1d, <=1d
    def pdf(
        self,
        /,
        x: onp.ToFloat,
        s2: onp.ToFloatStrict1D,
        mu: _ToFloatStrictMax1D = 0,
        lmbda: _ToFloatStrictMax1D = 1,
        a: _ToFloatStrictMax1D = 1,
        b: _ToFloatStrictMax1D = 1,
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, <=2d, <=2d, <=2d, <=2d, <=2d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict2D,
        s2: _ToFloatStrictMax2D,
        mu: _ToFloatStrictMax2D = 0,
        lmbda: _ToFloatStrictMax2D = 1,
        a: _ToFloatStrictMax2D = 1,
        b: _ToFloatStrictMax2D = 1,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # <=1d, 2d, <=2d, <=2d, <=2d, <=2d
    def pdf(
        self,
        /,
        x: _ToFloatStrictMax1D,
        s2: onp.ToFloatStrict2D,
        mu: _ToFloatStrictMax2D = 0,
        lmbda: _ToFloatStrictMax2D = 1,
        a: _ToFloatStrictMax2D = 1,
        b: _ToFloatStrictMax2D = 1,
    ) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, <=3d, <=3d, <=3d, <=3d, <=3d
    def pdf(
        self,
        /,
        x: onp.ToFloatStrict3D,
        s2: _ToFloatStrictMax3D,
        mu: _ToFloatStrictMax3D = 0,
        lmbda: _ToFloatStrictMax3D = 1,
        a: _ToFloatStrictMax3D = 1,
        b: _ToFloatStrictMax3D = 1,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # <=2d, 3d, <=3d, <=3d, <=3d, <=3d
    def pdf(
        self,
        /,
        x: _ToFloatStrictMax2D,
        s2: onp.ToFloatStrict3D,
        mu: _ToFloatStrictMax3D = 0,
        lmbda: _ToFloatStrictMax3D = 1,
        a: _ToFloatStrictMax3D = 1,
        b: _ToFloatStrictMax3D = 1,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def pdf(
        self,
        /,
        x: _ToFloatMaxND,
        s2: _ToFloatMaxND,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
    ) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # 0d, 0d, 0d, 0d
    def mean(
        self, /, mu: onp.ToFloat = 0, lmbda: onp.ToFloat = 1, a: onp.ToFloat = 1, b: onp.ToFloat = 1
    ) -> tuple[np.float64, np.float64]: ...
    @overload  # ?d, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def mean(
        self, /, mu: _ToFloatJustND, lmbda: _ToFloatMaxND = 1, a: _ToFloatMaxND = 1, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d|Nd, ?d, 0d|Nd, 0d|Nd  (workaround)
    def mean(
        self, /, mu: _ToFloatMaxND = 0, *, lmbda: _ToFloatJustND, a: _ToFloatMaxND = 1, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d|Nd, 0d|Nd, ?d, 0d|Nd  (workaround)
    def mean(
        self, /, mu: _ToFloatMaxND = 0, lmbda: _ToFloatMaxND = 1, *, a: _ToFloatJustND, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, ?d  (workaround)
    def mean(
        self, /, mu: _ToFloatMaxND = 0, lmbda: _ToFloatMaxND = 1, a: _ToFloatMaxND = 1, *, b: _ToFloatJustND
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 1d, <=1d, <=1d, <=1d
    def mean(
        self, /, mu: onp.ToFloatStrict1D, lmbda: _ToFloatStrictMax1D = 1, a: _ToFloatStrictMax1D = 1, b: _ToFloatStrictMax1D = 1
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
    @overload  # 2d, <=2d, <=2d, <=2d
    def mean(
        self, /, mu: onp.ToFloatStrict2D, lmbda: _ToFloatStrictMax2D = 1, a: _ToFloatStrictMax2D = 1, b: _ToFloatStrictMax2D = 1
    ) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]]: ...
    @overload  # 3d, <=3d, <=3d, <=3d
    def mean(
        self, /, mu: onp.ToFloatStrict3D, lmbda: _ToFloatStrictMax3D = 1, a: _ToFloatStrictMax3D = 1, b: _ToFloatStrictMax3D = 1
    ) -> tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]]: ...
    @overload  # fallback
    def mean(
        self, /, mu: _ToFloatMaxND = 0, lmbda: _ToFloatMaxND = 1, a: _ToFloatMaxND = 1, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64 | onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...

    # keep in sync with `mean`
    @overload  # 0d, 0d, 0d, 0d
    def var(
        self, /, mu: onp.ToFloat = 0, lmbda: onp.ToFloat = 1, a: onp.ToFloat = 1, b: onp.ToFloat = 1
    ) -> tuple[np.float64, np.float64]: ...
    @overload  # ?d, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def var(
        self, /, mu: _ToFloatJustND, lmbda: _ToFloatMaxND = 1, a: _ToFloatMaxND = 1, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d|Nd, ?d, 0d|Nd, 0d|Nd  (workaround)
    def var(
        self, /, mu: _ToFloatMaxND = 0, *, lmbda: _ToFloatJustND, a: _ToFloatMaxND = 1, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d|Nd, 0d|Nd, ?d, 0d|Nd  (workaround)
    def var(
        self, /, mu: _ToFloatMaxND = 0, lmbda: _ToFloatMaxND = 1, *, a: _ToFloatJustND, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, ?d  (workaround)
    def var(
        self, /, mu: _ToFloatMaxND = 0, lmbda: _ToFloatMaxND = 1, a: _ToFloatMaxND = 1, *, b: _ToFloatJustND
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 1d, <=1d, <=1d, <=1d
    def var(
        self, /, mu: onp.ToFloatStrict1D, lmbda: _ToFloatStrictMax1D = 1, a: _ToFloatStrictMax1D = 1, b: _ToFloatStrictMax1D = 1
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
    @overload  # 2d, <=2d, <=2d, <=2d
    def var(
        self, /, mu: onp.ToFloatStrict2D, lmbda: _ToFloatStrictMax2D = 1, a: _ToFloatStrictMax2D = 1, b: _ToFloatStrictMax2D = 1
    ) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]]: ...
    @overload  # 3d, <=3d, <=3d, <=3d
    def var(
        self, /, mu: onp.ToFloatStrict3D, lmbda: _ToFloatStrictMax3D = 1, a: _ToFloatStrictMax3D = 1, b: _ToFloatStrictMax3D = 1
    ) -> tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]]: ...
    @overload  # fallback
    def var(
        self, /, mu: _ToFloatMaxND = 0, lmbda: _ToFloatMaxND = 1, a: _ToFloatMaxND = 1, b: _ToFloatMaxND = 1
    ) -> tuple[np.float64 | onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...

    #
    @overload  # 0d, 0d, 0d, 0d, 0d?
    def rvs(
        self,
        /,
        mu: onp.ToFloat = 0,
        lmbda: onp.ToFloat = 1,
        a: onp.ToFloat = 1,
        b: onp.ToFloat = 1,
        size: tuple[()] | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[np.float64, np.float64]: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, ?d  (workaround)
    def rvs(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        *,
        size: _JustAnyShape,
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, 1d
    def rvs(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        *,
        size: int | tuple[int],
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, 2d
    def rvs(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        *,
        size: tuple[int, int],
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]]: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, 0d|Nd, 3d
    def rvs(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        *,
        size: tuple[int, int, int],
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]]: ...
    @overload  # fallback
    def rvs(
        self,
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        size: _ToSizeND | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[np.float64 | onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...

# `_ShapeT_co` represents the broadcasted shape of `mu`, `lmbda`, `a`, and `b`
class normal_inverse_gamma_frozen(multi_rv_frozen[normal_inverse_gamma_gen], Generic[_ShapeT_co]):
    # keep in sync with `__call__`
    @overload  # 0d, 0d, 0d, 0d
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[()]],
        /,
        mu: onp.ToFloat = 0,
        lmbda: onp.ToFloat = 1,
        a: onp.ToFloat = 1,
        b: onp.ToFloat = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # ?d, 0d|Nd, 0d|Nd, 0d|Nd  (workaround)
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[Any, ...]],
        /,
        mu: _ToFloatJustND,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 0d|Nd, ?d, 0d|Nd, 0d|Nd  (workaround)
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[Any, ...]],
        /,
        mu: _ToFloatMaxND = 0,
        *,
        lmbda: _ToFloatJustND,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 0d|Nd, 0d|Nd, ?d, 0d|Nd  (workaround)
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[Any, ...]],
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        *,
        a: _ToFloatJustND,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, ?d  (workaround)
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[Any, ...]],
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        *,
        b: _ToFloatJustND,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 1d, <=1d, <=1d, <=1d
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[int]],
        /,
        mu: onp.ToFloatStrict1D,
        lmbda: _ToFloatStrictMax1D = 1,
        a: _ToFloatStrictMax1D = 1,
        b: _ToFloatStrictMax1D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 2d, <=2d, <=2d, <=2d
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[int, int]],
        /,
        mu: onp.ToFloatStrict2D,
        lmbda: _ToFloatStrictMax2D = 1,
        a: _ToFloatStrictMax2D = 1,
        b: _ToFloatStrictMax2D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # 3d, <=3d, <=3d, <=3d
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[int, int, int]],
        /,
        mu: onp.ToFloatStrict3D,
        lmbda: _ToFloatStrictMax3D = 1,
        a: _ToFloatStrictMax3D = 1,
        b: _ToFloatStrictMax3D = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...
    @overload  # fallback
    def __init__(
        self: normal_inverse_gamma_frozen[tuple[Any, ...]],
        /,
        mu: _ToFloatMaxND = 0,
        lmbda: _ToFloatMaxND = 1,
        a: _ToFloatMaxND = 1,
        b: _ToFloatMaxND = 1,
        seed: onp.random.ToRNG | None = None,
    ) -> None: ...

    #
    @overload  # ?d, 0d|Nd, 0d|Nd  (workaround)
    def logpdf(
        self: normal_inverse_gamma_frozen[_JustAnyShape], /, x: _ToFloatMaxND, s2: _ToFloatMaxND
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, ?d, 0d|Nd  (workaround)
    def logpdf(self, /, x: _ToFloatJustND, s2: _ToFloatMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 0d|Nd, ?d  (workaround)
    def logpdf(self, /, x: _ToFloatMaxND, s2: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d, 0d, 0d
    def logpdf(self: normal_inverse_gamma_frozen[tuple[()]], /, x: onp.ToFloat, s2: onp.ToFloat) -> np.float64: ...
    @overload  # 1d, <=1d, <=1d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[int]], /, x: _ToFloatStrictMax1D, s2: _ToFloatStrictMax1D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 0d, 1d, <=1d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[()]], /, x: onp.ToFloatStrict1D, s2: _ToFloatStrictMax1D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 0d, 0d, 1d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[()]], /, x: onp.ToFloat, s2: onp.ToFloatStrict1D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, <=2d, <=2d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[int, int]], /, x: _ToFloatStrictMax2D, s2: _ToFloatStrictMax2D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # <=1d, 2d, <=2d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int]], /, x: onp.ToFloatStrict2D, s2: _ToFloatStrictMax2D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # <=1d, <=1d, 2d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int]], /, x: _ToFloatStrictMax1D, s2: onp.ToFloatStrict2D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, <=3d, <=3d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[int, int, int]], /, x: _ToFloatStrictMax3D, s2: _ToFloatStrictMax3D
    ) -> onp.Array3D[np.float64]: ...
    @overload  # <=2d, 3d, <=3d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int] | tuple[int, int]],
        /,
        x: onp.ToFloatStrict3D,
        s2: _ToFloatStrictMax3D,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # <=2d, <=2d, 3d
    def logpdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int] | tuple[int, int]],
        /,
        x: _ToFloatStrictMax2D,
        s2: onp.ToFloatStrict3D,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def logpdf(self, /, x: _ToFloatMaxND, s2: _ToFloatMaxND) -> onp.ArrayND[np.float64] | Any: ...

    # keep in sync with `logpdf`
    @overload  # ?d, 0d|Nd, 0d|Nd  (workaround)
    def pdf(
        self: normal_inverse_gamma_frozen[_JustAnyShape], /, x: _ToFloatMaxND, s2: _ToFloatMaxND
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, ?d, 0d|Nd  (workaround)
    def pdf(self, /, x: _ToFloatJustND, s2: _ToFloatMaxND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # ?d, 0d|Nd, ?d  (workaround)
    def pdf(self, /, x: _ToFloatMaxND, s2: _ToFloatJustND) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # 0d, 0d, 0d
    def pdf(self: normal_inverse_gamma_frozen[tuple[()]], /, x: onp.ToFloat, s2: onp.ToFloat) -> np.float64: ...
    @overload  # 1d, <=1d, <=1d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[int]], /, x: _ToFloatStrictMax1D, s2: _ToFloatStrictMax1D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 0d, 1d, <=1d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[()]], /, x: onp.ToFloatStrict1D, s2: _ToFloatStrictMax1D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 0d, 0d, 1d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[()]], /, x: onp.ToFloat, s2: onp.ToFloatStrict1D
    ) -> onp.Array1D[np.float64]: ...
    @overload  # 2d, <=2d, <=2d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[int, int]], /, x: _ToFloatStrictMax2D, s2: _ToFloatStrictMax2D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # <=1d, 2d, <=2d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int]], /, x: onp.ToFloatStrict2D, s2: _ToFloatStrictMax2D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # <=1d, <=1d, 2d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int]], /, x: _ToFloatStrictMax1D, s2: onp.ToFloatStrict2D
    ) -> onp.Array2D[np.float64]: ...
    @overload  # 3d, <=3d, <=3d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[int, int, int]], /, x: _ToFloatStrictMax3D, s2: _ToFloatStrictMax3D
    ) -> onp.Array3D[np.float64]: ...
    @overload  # <=2d, 3d, <=3d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int] | tuple[int, int]],
        /,
        x: onp.ToFloatStrict3D,
        s2: _ToFloatStrictMax3D,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # <=2d, <=2d, 3d
    def pdf(
        self: normal_inverse_gamma_frozen[tuple[()] | tuple[int] | tuple[int, int]],
        /,
        x: _ToFloatStrictMax2D,
        s2: onp.ToFloatStrict3D,
    ) -> onp.Array3D[np.float64]: ...
    @overload  # fallback
    def pdf(self, /, x: _ToFloatMaxND, s2: _ToFloatMaxND) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # ?d  (workaround)
    def mean(
        self: normal_inverse_gamma_frozen[_JustAnyShape], /
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d
    def mean(self: normal_inverse_gamma_frozen[tuple[()]], /) -> tuple[np.float64, np.float64]: ...
    @overload  # 1d
    def mean(self: normal_inverse_gamma_frozen[tuple[int]], /) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
    @overload  # 2d
    def mean(
        self: normal_inverse_gamma_frozen[tuple[int, int]], /
    ) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]]: ...
    @overload  # 3d
    def mean(
        self: normal_inverse_gamma_frozen[tuple[int, int, int]], /
    ) -> tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]]: ...
    @overload  # fallback
    def mean(self, /) -> tuple[np.float64 | onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...

    # keep in sync with `mean`
    @overload  # ?d  (workaround)
    def var(
        self: normal_inverse_gamma_frozen[_JustAnyShape], /
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 0d
    def var(self: normal_inverse_gamma_frozen[tuple[()]], /) -> tuple[np.float64, np.float64]: ...
    @overload  # 1d
    def var(self: normal_inverse_gamma_frozen[tuple[int]], /) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
    @overload  # 2d
    def var(self: normal_inverse_gamma_frozen[tuple[int, int]], /) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]]: ...
    @overload  # 3d
    def var(
        self: normal_inverse_gamma_frozen[tuple[int, int, int]], /
    ) -> tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]]: ...
    @overload  # fallback
    def var(self, /) -> tuple[np.float64 | onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...

    #
    @overload  # ?d, ?d  (workaround)
    def rvs(
        self, /, size: _JustAnyShape, random_state: onp.random.ToRNG | None = None
    ) -> tuple[np.float64, np.float64] | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # ?d, None  (workaround)
    def rvs(
        self: normal_inverse_gamma_frozen[_JustAnyShape], /, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> (
        tuple[np.float64, np.float64]
        | tuple[onp.ArrayND[np.float64], np.float64]
        | tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]
    ): ...
    @overload  # 0d, 0d?
    def rvs(
        self: normal_inverse_gamma_frozen[tuple[()]],
        /,
        size: tuple[()] | None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[np.float64, np.float64]: ...
    @overload  # 1d, None
    def rvs(
        self: normal_inverse_gamma_frozen[tuple[int]], /, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> tuple[onp.Array1D[np.float64], np.float64] | tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 2d, None
    def rvs(
        self: normal_inverse_gamma_frozen[tuple[int, int]], /, size: None = None, random_state: onp.random.ToRNG | None = None
    ) -> tuple[onp.Array2D[np.float64], np.float64] | tuple[onp.Array2D[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # 3d, None
    def rvs(
        self: normal_inverse_gamma_frozen[tuple[int, int, int]],
        /,
        size: None = None,
        random_state: onp.random.ToRNG | None = None,
    ) -> tuple[onp.Array3D[np.float64], np.float64] | tuple[onp.Array3D[np.float64], onp.ArrayND[np.float64]]: ...
    @overload  # ?d, 1d
    def rvs(
        self, /, size: int | tuple[int], random_state: onp.random.ToRNG | None = None
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
    @overload  # ?d, 2d
    def rvs(
        self, /, size: tuple[int, int], random_state: onp.random.ToRNG | None = None
    ) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]]: ...
    @overload  # ?d, 3d
    def rvs(
        self, /, size: tuple[int, int, int], random_state: onp.random.ToRNG | None = None
    ) -> tuple[onp.Array3D[np.float64], onp.Array3D[np.float64]]: ...
    @overload  # fallback
    def rvs(
        self, /, size: _ToSizeND | None = None, random_state: onp.random.ToRNG | None = None
    ) -> tuple[np.float64 | onp.ArrayND[np.float64], np.float64 | onp.ArrayND[np.float64]]: ...

multivariate_normal: Final[multivariate_normal_gen] = ...
matrix_normal: Final[matrix_normal_gen] = ...
matrix_t: Final[matrix_t_gen] = ...
dirichlet: Final[dirichlet_gen] = ...
wishart: Final[wishart_gen] = ...
invwishart: Final[invwishart_gen] = ...
multinomial: Final[multinomial_gen] = ...
special_ortho_group: Final[special_ortho_group_gen] = ...
ortho_group: Final[ortho_group_gen] = ...
random_correlation: Final[random_correlation_gen] = ...
unitary_group: Final[unitary_group_gen] = ...
multivariate_t: Final[multivariate_t_gen] = ...
multivariate_hypergeom: Final[multivariate_hypergeom_gen] = ...
random_table: Final[random_table_gen] = ...
uniform_direction: Final[uniform_direction_gen] = ...
dirichlet_multinomial: Final[dirichlet_multinomial_gen] = ...
vonmises_fisher: Final[vonmises_fisher_gen] = ...
normal_inverse_gamma: Final[normal_inverse_gamma_gen] = ...
