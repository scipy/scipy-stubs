from typing import Any, Final, Literal as L, Never, SupportsIndex, TypedDict, Unpack, overload, type_check_only

import numpy as np
import numpy.typing as npt
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

__all__ = ["multigammaln", "poisson_binom_cdf"]

type _AsF64 = np.float64 | npc.integer64 | npc.integer32
type _ToF32 = np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool

# workaround for https://github.com/microsoft/pyright/issues/10232
type _JustAnyShape = tuple[Never, Never, Never]

###

@type_check_only
class _KwBase(TypedDict, total=False):
    order: L["K", "A", "C", "F"]
    casting: L["no", "equiv", "safe", "same_kind", "unsafe"]
    subok: bool
    axes: list[SupportsIndex | tuple[SupportsIndex, ...]]

@type_check_only
class _KwPoissonBinomCDF(_KwBase, TypedDict, total=False):
    dtype: onp.AnyFloat64DType | None
    signature: L["if->f", "lf->f", "ld->d"] | tuple[onp.AnyDType | None, onp.AnyDType | None, onp.AnyDType | None]

@overload  # array API
def multigammaln[ArrayT: XPArray](a: ArrayT, d: XPArray | op.JustInt) -> ArrayT: ...
@overload
def multigammaln(a: onp.ToFloat, d: onp.ToInt | onp.Array0D[npc.integer]) -> np.float64: ...
@overload
def multigammaln(a: onp.ToFloatND, d: onp.ToInt | onp.Array0D[npc.integer]) -> onp.ArrayND[np.float64]: ...

#
@type_check_only
class _PoissonBinomCDF:
    @property
    def __name__(self, /) -> L["poisson_binom_cdf"]: ...
    @property
    def __qualname__(self, /) -> L["poisson_binom_cdf"]: ...
    @property
    def nin(self, /) -> L[2]: ...
    @property
    def nout(self, /) -> L[1]: ...
    @property
    def nargs(self, /) -> L[3]: ...
    @property
    def ntypes(self, /) -> L[3]: ...
    @property
    def types(self, /) -> list[L["if->f", "lf->f", "ld->d"]]: ...
    @property
    def signature(self, /) -> L["(),(i)->()"]: ...
    def resolve_dtypes(
        self,
        /,
        dtypes: tuple[np.dtype[Any] | type | None, ...],
        *,
        signature: str | tuple[npt.DTypeLike | None, ...] = ...,
        casting: L["no", "equiv", "safe", "same_kind", "unsafe"] = ...,
        reduction: bool = False,
    ) -> tuple[np.dtype[Any], ...]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, k: XPArray | op.JustInt, p: ArrayT, /, out: None = None, *, axis: int = -1) -> ArrayT: ...
    @overload  # k 0d, p ?d  (workaround)
    def __call__(
        self,
        k: onp.ToInt,
        p: onp.ArrayND[_AsF64 | _ToF32, _JustAnyShape],
        /,
        out: None = None,
        *,
        axis: int = -1,
        **kw: Unpack[_KwBase],
    ) -> Any: ...
    @overload  # k 0d, p 1d +f64
    def __call__(  # type: ignore[overload-overlap]  # mypy false positive (NBit subtyping)
        self, k: onp.ToInt, p: onp.ToArrayStrict1D[float, _AsF64], /, out: None = None, *, axis: int = -1, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload  # k 0d, p 1d ~f32
    def __call__(
        self,
        k: onp.ToInt,
        p: onp.ToArrayStrict1D[np.float32, _ToF32],
        /,
        out: None = None,
        *,
        axis: int = -1,
        **kw: Unpack[_KwBase],
    ) -> np.float32: ...
    @overload  # k Nd, p Nd +f64
    def __call__(  # type: ignore[overload-overlap]  # mypy false positive (NBit subtyping)
        self, k: onp.ToIntND, p: onp.ToArrayND[float, _AsF64], /, out: None = None, *, axis: int = -1, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # k Nd, p Nd ~f32
    def __call__(
        self, k: onp.ToIntND, p: onp.ToArrayND[np.float32, _ToF32], /, out: None = None, *, axis: int = -1, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[np.float32]: ...
    @overload  # k 0d, p 2d|3d
    def __call__(
        self,
        k: onp.ToInt,
        p: onp.ToFloat64Strict2D | onp.ToFloat64Strict3D,
        /,
        out: None = None,
        *,
        axis: int = -1,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[np.float64 | Any]: ...
    @overload  # dtype= | signature=
    def __call__(
        self,
        k: onp.ToInt | onp.ToIntND,
        p: onp.ToFloat64_ND,
        /,
        out: None = None,
        *,
        axis: int = -1,
        **kw: Unpack[_KwPoissonBinomCDF],
    ) -> onp.ArrayND[np.float64 | Any] | Any: ...
    @overload  # out=
    def __call__[OutT: onp.ArrayND[npc.floating]](
        self,
        k: onp.ToInt | onp.ToIntND,
        p: onp.ToFloat64_ND,
        /,
        out: tuple[OutT] | OutT,
        *,
        axis: int = -1,
        **kw: Unpack[_KwPoissonBinomCDF],
    ) -> OutT: ...

poisson_binom_cdf: Final[_PoissonBinomCDF] = ...
