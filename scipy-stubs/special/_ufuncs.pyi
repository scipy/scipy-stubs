# LSP violations that won't cause type-unsafe behavior, some of which depend on numpy versions

# pyright: reportIncompatibleMethodOverride=false
# mypy: disable-error-code="overload-overlap, override"
# ty: ignore[incompatible-property-override]

from typing import Any, Literal as L, LiteralString, Protocol, Unpack, final, overload, override, type_check_only
from typing_extensions import TypedDict, deprecated

import numpy as np
import numpy.typing as npt
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import ExitMixin, XPArray

__all__ = [
    "agm",
    "airy",
    "airye",
    "bdtr",
    "bdtrc",
    "bdtri",
    "bdtrik",
    "bdtrin",
    "bei",
    "beip",
    "ber",
    "berp",
    "besselpoly",
    "beta",
    "betainc",
    "betaincc",
    "betainccinv",
    "betaincinv",
    "betaln",
    "binom",
    "boxcox",
    "boxcox1p",
    "btdtria",
    "btdtrib",
    "cbrt",
    "chdtr",
    "chdtrc",
    "chdtri",
    "chdtriv",
    "chndtr",
    "chndtridf",
    "chndtrinc",
    "chndtrix",
    "cosdg",
    "cosm1",
    "cotdg",
    "dawsn",
    "digammainv",
    "ellipe",
    "ellipeinc",
    "ellipj",
    "ellipk",
    "ellipkinc",
    "ellipkm1",
    "elliprc",
    "elliprd",
    "elliprf",
    "elliprg",
    "elliprj",
    "entr",
    "erf",
    "erfc",
    "erfcinv",
    "erfcx",
    "erfi",
    "erfinv",
    "errstate",
    "eval_chebyc",
    "eval_chebys",
    "eval_chebyt",
    "eval_chebyu",
    "eval_gegenbauer",
    "eval_genlaguerre",
    "eval_hermite",
    "eval_hermitenorm",
    "eval_jacobi",
    "eval_laguerre",
    "eval_legendre",
    "eval_sh_chebyt",
    "eval_sh_chebyu",
    "eval_sh_jacobi",
    "eval_sh_legendre",
    "exp1",
    "exp2",
    "exp10",
    "expi",
    "expit",
    "expm1",
    "expn",
    "exprel",
    "fdtr",
    "fdtrc",
    "fdtri",
    "fdtridfd",
    "fresnel",
    "gamma",
    "gammainc",
    "gammaincc",
    "gammainccinv",
    "gammaincinv",
    "gammaln",
    "gammasgn",
    "gdtr",
    "gdtrc",
    "gdtria",
    "gdtrib",
    "gdtrix",
    "geterr",
    "hankel1",
    "hankel1e",
    "hankel2",
    "hankel2e",
    "huber",
    "hyp0f1",
    "hyp1f1",
    "hyp2f1",
    "hyperu",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "inv_boxcox",
    "inv_boxcox1p",
    "it2i0k0",
    "it2j0y0",
    "it2struve0",
    "itairy",
    "iti0k0",
    "itj0y0",
    "itmodstruve0",
    "itstruve0",
    "iv",
    "ive",
    "j0",
    "j1",
    "jn",
    "jv",
    "jve",
    "k0",
    "k0e",
    "k1",
    "k1e",
    "kei",
    "keip",
    "kelvin",
    "ker",
    "kerp",
    "kl_div",
    "kn",
    "kolmogi",
    "kolmogorov",
    "kv",
    "kve",
    "log1p",
    "log_expit",
    "log_gammainc",
    "log_gammaincc",
    "log_ndtr",
    "log_wright_bessel",
    "loggamma",
    "logit",
    "lpmv",
    "mathieu_a",
    "mathieu_b",
    "mathieu_modcem1",
    "mathieu_modcem2",
    "mathieu_modsem1",
    "mathieu_modsem2",
    "modfresnelm",
    "modfresnelp",
    "modstruve",
    "nbdtr",
    "nbdtrc",
    "nbdtri",
    "nbdtrik",
    "nbdtrin",
    "ncfdtr",
    "ncfdtri",
    "ncfdtridfd",
    "ncfdtridfn",
    "ncfdtrinc",
    "nctdtr",
    "nctdtridf",
    "nctdtrinc",
    "nctdtrit",
    "ndtr",
    "ndtri",
    "ndtri_exp",
    "nrdtrimn",
    "nrdtrisd",
    "obl_ang1",
    "obl_ang1_cv",
    "obl_cv",
    "obl_rad1",
    "obl_rad1_cv",
    "obl_rad2",
    "obl_rad2_cv",
    "owens_t",
    "pbdv",
    "pbvv",
    "pbwa",
    "pdtr",
    "pdtrc",
    "pdtri",
    "pdtrik",
    "poch",
    "powm1",
    "pro_ang1",
    "pro_ang1_cv",
    "pro_cv",
    "pro_rad1",
    "pro_rad1_cv",
    "pro_rad2",
    "pro_rad2_cv",
    "pseudo_huber",
    "psi",
    "radian",
    "rel_entr",
    "rgamma",
    "round",
    "seterr",
    "shichi",
    "sici",
    "sindg",
    "smirnov",
    "smirnovi",
    "spence",
    "stdtr",
    "stdtridf",
    "stdtrit",
    "struve",
    "tandg",
    "tklmbda",
    "voigt_profile",
    "wofz",
    "wright_bessel",
    "wrightomega",
    "xlog1py",
    "xlogy",
    "y0",
    "y1",
    "yn",
    "yv",
    "yve",
    "zetac",
]

###

type _None2 = tuple[None, None]
type _None4 = tuple[None, None, None, None]

type _OutArray = onp.ArrayND[npc.number]
type _Out1[MaybeOutT: _OutArray | None] = tuple[MaybeOutT] | MaybeOutT

# NOTE: The `TypeAliasType` helps with readability of error messages
type _ToBool_D = onp.ToBool | onp.ToBoolND
type _ToInt_D = onp.ToInt | onp.ToIntND

type _Float32ND = onp.ArrayND[np.float32]
type _Float64ND = onp.ArrayND[np.float64]
type _Complex128ND = onp.ArrayND[np.complex128]

type _Float = np.float32 | np.float64
type _FloatND = onp.ArrayND[np.float64 | Any]
type _Float_D = _Float | onp.ArrayND[_Float]

type _LFloat = _Float | np.longdouble
type _LFloat_D = _LFloat | onp.ArrayND[_LFloat]

type _Complex = np.complex64 | np.complex128
type _ComplexND = onp.ArrayND[np.complex128 | Any]
type _Complex_D = _Complex | onp.ArrayND[_Complex]

type _Double_D = npc.inexact64 | onp.ArrayND[npc.inexact64]

type _Inexact = _Float | _Complex
type _Inexact_D = _Inexact | onp.ArrayND[_Inexact]

type _CoInt = npc.integer | np.bool  # coercible to integer
type _CoFloat64 = np.float64 | np.float32 | np.float16 | _CoInt  # coercible to float64
type _CoComplex128 = np.complex128 | np.complex64 | _CoFloat64  # coercible to complex128

type _SubFloat = np.float16 | _CoInt  # anything "below" float32 | float64 that isn't float32 | float64
type _ToSubFloat = op.Just[float] | int | _SubFloat  # does not overlap with float32 | float64
type _ToSubFloatND = _ToND[_SubFloat, op.Just[float] | int]

# `_SubFloat` split by the loop it selects: `f->f` accepts everything that's safely castable to float32, and the wider
# integers force `d->d`. Note that `bool` picks the `f->f` loop, but `int` does not (it's coerced to `intp` first).
type _SubFloat32 = np.float16 | npc.integer16 | npc.integer8 | np.bool  # -> float32
type _SubFloat64 = npc.integer32 | npc.integer64  # -> float64
type _ToSubFloat32 = bool | _SubFloat32
type _ToSubFloat64 = op.Just[float] | op.JustInt | np.float64 | _SubFloat64
type _ToSubFloat32ND = _ToND[_SubFloat32, bool]
type _ToSubFloat64ND = _ToND[_SubFloat64, op.Just[float] | op.JustInt]
type _AsFloat64ND = _ToND[np.float64 | _SubFloat64, op.Just[float] | op.JustInt]
type _ToFloat64NoF32 = op.Just[float] | np.float64 | onp.ToInt

type _ToSubComplex128 = op.JustComplex | np.complex128 | _ToSubFloat64
type _ToSubComplex128ND = _ToND[np.float64 | _SubFloat64, op.JustComplex | op.Just[float] | op.JustInt]

type _JustND[T: np.generic] = op.Just[onp.ArrayND[T]]

# like `op.Just`, but without arrays, as these have no `is_integer`
@type_check_only
class _JustFloating[T](Protocol):
    @property
    @override
    def __class__(self, /) -> type[T]: ...
    @__class__.setter
    @override
    def __class__(self, t: type[T], /) -> None: ...
    def is_integer(self, /) -> bool: ...

type _XPOrFloat[T: XPArray] = T | op.Just[float] | op.JustInt

type _ToND[CoT: np.generic, ToT] = onp.CanArrayND[CoT] | onp.SequenceND[onp.CanArrayND[CoT]] | onp.SequenceND[ToT]

type _ToFloat32 = op.Just[float] | int | np.float32 | _SubFloat32
type _ToFloat64OrND = onp.ToFloat64 | onp.ToFloat64_ND

type _ToComplex128 = complex | _CoComplex128
type _ToComplex128ND = _ToND[_CoComplex128, _ToComplex128]
type _ToComplex128_D = _ToComplex128 | _ToComplex128ND

###

type _ToDType_l = onp.AnyIntDType
type _ToDType_f = onp.AnyFloat32DType
type _ToDType_d = onp.AnyFloat64DType
type _ToDType_g = onp.AnyLongDoubleDType
type _ToDType_F = onp.AnyComplex64DType
type _ToDType_D = onp.AnyComplex128DType
type _ToDType_fd = _ToDType_f | _ToDType_d
type _ToDType_fdg = _ToDType_fd | _ToDType_g
type _ToDType_FD = _ToDType_F | _ToDType_D
type _ToDType_fdFD = _ToDType_fd | _ToDType_FD

# NOTE: The `TypeAliasType` prevents error messages from becoming too unreadable (especially those of mypy)

type _Tuple2[T] = tuple[T, T]
type _Tuple4[T] = tuple[T, T, T, T]
type _Tuple6[T] = tuple[T, T, T, T, T, T]
type _Tuple7[T] = tuple[T, T, T, T, T, T, T]

type _ToDTypes_ff = _Tuple2[_ToDType_f]
type _ToDTypes_dd = _Tuple2[_ToDType_d]
type _ToDTypes_gg = _Tuple2[_ToDType_g]
type _ToDTypes_FF = _Tuple2[_ToDType_F]
type _ToDTypes_DD = _Tuple2[_ToDType_D]

type _ToDTypes_fff = tuple[_ToDType_f, _ToDType_f, _ToDType_f]
type _ToDTypes_ldd = tuple[_ToDType_l, _ToDType_d, _ToDType_d]
type _ToDTypes_ddd = tuple[_ToDType_d, _ToDType_d, _ToDType_d]
type _ToDTypes_fFF = tuple[_ToDType_f, _ToDType_F, _ToDType_F]
type _ToDTypes_FFF = tuple[_ToDType_F, _ToDType_F, _ToDType_F]
type _ToDTypes_dDD = tuple[_ToDType_d, _ToDType_D, _ToDType_D]
type _ToDTypes_DDD = tuple[_ToDType_D, _ToDType_D, _ToDType_D]

type _ToDTypes_ffff = tuple[_ToDType_f, _ToDType_f, _ToDType_f, _ToDType_f]
type _ToDTypes_lldd = tuple[_ToDType_l, _ToDType_l, _ToDType_d, _ToDType_d]
type _ToDTypes_lddd = tuple[_ToDType_l, _ToDType_d, _ToDType_d, _ToDType_d]
type _ToDTypes_dldd = tuple[_ToDType_d, _ToDType_l, _ToDType_d, _ToDType_d]
type _ToDTypes_dddd = tuple[_ToDType_d, _ToDType_d, _ToDType_d, _ToDType_d]
type _ToDTypes_ffFF = tuple[_ToDType_f, _ToDType_f, _ToDType_F, _ToDType_F]
type _ToDTypes_FFFF = tuple[_ToDType_F, _ToDType_F, _ToDType_F, _ToDType_F]
type _ToDTypes_ddDD = tuple[_ToDType_d, _ToDType_d, _ToDType_D, _ToDType_D]
type _ToDTypes_DDDD = tuple[_ToDType_D, _ToDType_D, _ToDType_D, _ToDType_D]

type _ToDTypes_fffff = tuple[_ToDType_f, _ToDType_f, _ToDType_f, _ToDType_f, _ToDType_f]
type _ToDTypes_ldddd = tuple[_ToDType_l, _ToDType_d, _ToDType_d, _ToDType_d, _ToDType_d]
type _ToDTypes_ddddd = tuple[_ToDType_d, _ToDType_d, _ToDType_d, _ToDType_d, _ToDType_d]
type _ToDTypes_fffFF = tuple[_ToDType_f, _ToDType_f, _ToDType_f, _ToDType_F, _ToDType_F]
type _ToDTypes_fFFFF = tuple[_ToDType_f, _ToDType_F, _ToDType_F, _ToDType_F, _ToDType_F]
type _ToDTypes_FFFFF = tuple[_ToDType_F, _ToDType_F, _ToDType_F, _ToDType_F, _ToDType_F]
type _ToDTypes_dddDD = tuple[_ToDType_d, _ToDType_d, _ToDType_d, _ToDType_D, _ToDType_D]
type _ToDTypes_dDDDD = tuple[_ToDType_d, _ToDType_D, _ToDType_D, _ToDType_D, _ToDType_D]
type _ToDTypes_DDDDD = tuple[_ToDType_D, _ToDType_D, _ToDType_D, _ToDType_D, _ToDType_D]

type _ToDTypes_f6 = _Tuple6[_ToDType_f]
type _ToDTypes_d6 = _Tuple6[_ToDType_d]

type _ToDTypes_f7 = _Tuple7[_ToDType_f]
type _ToDTypes_d7 = _Tuple7[_ToDType_d]

###

@type_check_only
class _KwBase(TypedDict, total=False):
    order: L["K", "A", "C", "F"]
    casting: L["no", "equiv", "safe", "same_kind", "unsafe"]
    subok: bool
    where: _ToBool_D

@type_check_only
class _Kw11f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["f->f", "d->d"] | _ToDTypes_ff | _ToDTypes_dd

@type_check_only
class _Kw11g(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdg | None
    signature: L["f->f", "d->d", "g->g"] | _ToDTypes_ff | _ToDTypes_dd | _ToDTypes_gg

@type_check_only
class _Kw11c(_KwBase, TypedDict, total=False):
    dtype: _ToDType_FD | None
    signature: L["F->F", "D->D"] | _ToDTypes_FF | _ToDTypes_DD

@type_check_only
class _Kw11fc(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: L["f->f", "d->d", "F->F", "D->D"] | _ToDTypes_ff | _ToDTypes_dd | _ToDTypes_FF | _ToDTypes_DD

@type_check_only
class _Kw12f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["f->ff", "d->dd"] | _ToDTypes_fff | _ToDTypes_ddd

@type_check_only
class _Kw12c(_KwBase, TypedDict, total=False):
    dtype: _ToDType_FD | None
    signature: L["f->FF", "d->DD"] | _ToDTypes_fFF | _ToDTypes_dDD

@type_check_only
class _Kw12fc(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: L["f->ff", "d->dd", "F->FF", "D->DD"] | _ToDTypes_fff | _ToDTypes_ddd | _ToDTypes_FFF | _ToDTypes_DDD

@type_check_only
class _Kw14f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["f->ffff", "d->dddd"] | _ToDTypes_fffff | _ToDTypes_ddddd

@type_check_only
class _Kw14c(_KwBase, TypedDict, total=False):
    dtype: _ToDType_FD | None
    signature: L["f->FFFF", "d->DDDD"] | _ToDTypes_fFFFF | _ToDTypes_dDDDD

@type_check_only
class _Kw14fc(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: (
        L["f->ffff", "d->dddd", "F->FFFF", "D->DDDD"]
        | _ToDTypes_fffff
        | _ToDTypes_ddddd
        | _ToDTypes_FFFFF
        | _ToDTypes_DDDDD
    )  # fmt: skip

@type_check_only
class _Kw21ld(_KwBase, TypedDict, total=False):
    dtype: _ToDType_d | None
    signature: L["ld->d", "qd->d"] | _ToDTypes_ldd

@type_check_only
class _Kw21f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["ff->f", "dd->d"] | _ToDTypes_fff | _ToDTypes_ddd

@type_check_only
class _Kw21ldf(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["ff->f", "ld->d", "dd->d"] | _ToDTypes_fff | _ToDTypes_ldd | _ToDTypes_ddd

@type_check_only
class _Kw21c1(_KwBase, TypedDict, total=False):
    dtype: _ToDType_FD | None
    signature: L["fF->F", "dD->D"] | _ToDTypes_fFF | _ToDTypes_dDD

@type_check_only
class _Kw21fc1(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: (
        L["ff->f", "id->d", "ld->d", "qd->d", "dd->d", "fF->F", "dD->D"]
        | _ToDTypes_fff
        | _ToDTypes_ldd
        | _ToDTypes_ddd
        | _ToDTypes_fFF
        | _ToDTypes_dDD
    )

@type_check_only
class _Kw21fc2(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: L["ff->f", "dd->d", "FF->F", "DD->D"] | _ToDTypes_fff | _ToDTypes_ddd | _ToDTypes_FFF | _ToDTypes_DDD

@type_check_only
class _Kw22f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["ff->ff", "dd->dd"] | _ToDTypes_ffff | _ToDTypes_dddd

@type_check_only
class _Kw24f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["ff->ffff", "dd->dddd"] | _ToDTypes_f6 | _ToDTypes_d6

@type_check_only
class _Kw31f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["fff->f", "lld->d", "dld->d", "ddd->d"] | _ToDTypes_ffff | _ToDTypes_lldd | _ToDTypes_dldd | _ToDTypes_dddd

@type_check_only
class _Kw31fc1(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: (
        L["fff->f", "idd->d", "ldd->d", "qdd->d", "ddd->d", "ffF->F", "ddD->D"]
        | _ToDTypes_ffff
        | _ToDTypes_lddd
        | _ToDTypes_dddd
        | _ToDTypes_ffFF
        | _ToDTypes_ddDD
    )

@type_check_only
class _Kw31fc3(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: L["fff->f", "ddd->d", "FFF->F", "DDD->D"] | _ToDTypes_ffff | _ToDTypes_dddd | _ToDTypes_FFFF | _ToDTypes_DDDD

@type_check_only
class _Kw32f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["fff->ff", "ddd->dd"] | _ToDTypes_fffff | _ToDTypes_ddddd

@type_check_only
class _Kw41f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["ffff->f", "dddd->d"] | _ToDTypes_fffff | _ToDTypes_ddddd

@type_check_only
class _Kw41fc1(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: (
        L["ffff->f", "iddd->d", "lddd->d", "qddd->d", "dddd->d", "fffF->F", "dddD->D"]
        | _ToDTypes_fffff
        | _ToDTypes_ldddd
        | _ToDTypes_ddddd
        | _ToDTypes_fffFF
        | _ToDTypes_dddDD
    )

@type_check_only
class _Kw41fc4(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fdFD | None
    signature: (
        L["ffff->f", "dddd->d", "FFFF->F", "DDDD->D"]
        | _ToDTypes_fffff
        | _ToDTypes_ddddd
        | _ToDTypes_FFFFF
        | _ToDTypes_DDDDD
    )  # fmt: skip

@type_check_only
class _Kw42f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["ffff->ff", "dddd->dd"] | _ToDTypes_f6 | _ToDTypes_d6

@type_check_only
class _Kw52f(_KwBase, TypedDict, total=False):
    dtype: _ToDType_fd | None
    signature: L["fffff->ff", "ddddd->dd"] | _ToDTypes_f7 | _ToDTypes_d7

###

@type_check_only
class _UFunc[NameT: LiteralString]:
    @property
    def __name__(self, /) -> NameT: ...
    @property
    def __qualname__(self, /) -> NameT: ...
    @property
    def nin(self, /) -> int: ...
    @property
    def nout(self, /) -> int: ...
    @property
    def nargs(self, /) -> int: ...
    @property
    def ntypes(self, /) -> int: ...
    @property
    def types(self, /) -> list[LiteralString]: ...
    @property
    def signature(self, /) -> None: ...
    def resolve_dtypes(
        self,
        /,
        dtypes: tuple[np.dtype[Any] | type | None, ...],
        *,
        signature: str | tuple[npt.DTypeLike | None, ...] = ...,
        casting: L["no", "equiv", "safe", "same_kind", "unsafe"] = ...,
        reduction: bool = False,
    ) -> tuple[np.dtype[Any], ...]: ...

@type_check_only
class _UFunc11[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[1]: ...
    @property
    @override
    def nout(self, /) -> L[1]: ...
    @property
    @override
    def nargs(self, /) -> L[2]: ...

@type_check_only
class _UFunc12[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[1]: ...
    @property
    @override
    def nout(self, /) -> L[2]: ...
    @property
    @override
    def nargs(self, /) -> L[3]: ...

@type_check_only
class _UFunc14[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[1]: ...
    @property
    @override
    def nout(self, /) -> L[4]: ...
    @property
    @override
    def nargs(self, /) -> L[5]: ...

@type_check_only
class _UFunc21[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[2]: ...
    @property
    @override
    def nout(self, /) -> L[1]: ...
    @property
    @override
    def nargs(self, /) -> L[3]: ...

@type_check_only
class _UFunc22[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[2]: ...
    @property
    @override
    def nout(self, /) -> L[2]: ...
    @property
    @override
    def nargs(self, /) -> L[4]: ...

@type_check_only
class _UFunc24[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[2]: ...
    @property
    @override
    def nout(self, /) -> L[4]: ...
    @property
    @override
    def nargs(self, /) -> L[6]: ...

@type_check_only
class _UFunc31[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[3]: ...
    @property
    @override
    def nout(self, /) -> L[1]: ...
    @property
    @override
    def nargs(self, /) -> L[4]: ...

@type_check_only
class _UFunc32[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[3]: ...
    @property
    @override
    def nout(self, /) -> L[2]: ...
    @property
    @override
    def nargs(self, /) -> L[5]: ...

@type_check_only
class _UFunc41[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[4]: ...
    @property
    @override
    def nout(self, /) -> L[1]: ...
    @property
    @override
    def nargs(self, /) -> L[5]: ...

@type_check_only
class _UFunc42[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[4]: ...
    @property
    @override
    def nout(self, /) -> L[2]: ...
    @property
    @override
    def nargs(self, /) -> L[6]: ...

@type_check_only
class _UFunc52[NameT: LiteralString](_UFunc[NameT]):
    @property
    @override
    def nin(self, /) -> L[5]: ...
    @property
    @override
    def nout(self, /) -> L[2]: ...
    @property
    @override
    def nargs(self, /) -> L[7]: ...

@final
@type_check_only
class _UFunc11f[NameT: LiteralString](_UFunc11[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["f->f", "d->d"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /, out: None = None) -> ArrayT: ...
    @overload  # scalar, +f64
    def __call__(self, x: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # Nd, +f64
    def __call__(self, x: _ToSubFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload  # f32 | f64 (scalar | Nd)  (before +f32, workaround for abstract dtypes)
    def __call__[ST: _Float_D](self, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload  # scalar, +f32
    def __call__(self, x: _ToSubFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float32: ...
    @overload  # Nd, +f32
    def __call__(self, x: _ToSubFloat32ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float32ND: ...
    @overload  # scalar, dtype= | signature=
    def __call__(self, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw11f]) -> np.float64 | Any: ...
    @overload  # Nd, dtype= | signature=
    def __call__(self, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw11f]) -> _FloatND: ...
    @overload  # out=<given>
    def __call__[OutT: _OutArray](self, x: _ToFloat64OrND, /, out: _Out1[OutT], **kw: Unpack[_Kw11f]) -> OutT: ...

@final
@type_check_only
class _UFunc11g[NameT: LiteralString](_UFunc11[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[3]: ...
    @property
    @override
    def types(self, /) -> list[L["f->f", "d->d", "g->g"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /, out: None = None) -> ArrayT: ...
    @overload  # scalar, +f64
    def __call__(self, x: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # scalar, +f32
    def __call__(self, x: _ToSubFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float32: ...
    @overload  # Nd, +f64
    def __call__(self, x: _ToSubFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload  # Nd, +f32
    def __call__(self, x: _ToSubFloat32ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float32ND: ...
    @overload  # f32 | f64 | g (scalar | Nd)
    def __call__[ST: _LFloat_D](self, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload  # scalar, dtype= | signature=
    def __call__(self, x: onp.ToFloat, /, out: _Out1[None] = None, **kw: Unpack[_Kw11g]) -> np.float64 | Any: ...
    @overload  # Nd, dtype= | signature=
    def __call__(self, x: onp.ToFloatND, /, out: _Out1[None] = None, **kw: Unpack[_Kw11g]) -> _FloatND: ...
    @overload  # out=<given>
    def __call__[OutT: _OutArray](self, x: onp.ToFloat | onp.ToFloatND, /, out: _Out1[OutT], **kw: Unpack[_Kw11g]) -> OutT: ...

# NOTE: `_UFunc11g` with `d->d` first: only an exact `float32` selects `f->f`, anything narrower promotes to `float64`.
@final
@type_check_only
class _UFunc11dfg[NameT: LiteralString](_UFunc11[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[3]: ...
    @property
    @override
    def types(self, /) -> list[L["d->d", "f->f", "g->g"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /, out: None = None) -> ArrayT: ...
    @overload  # scalar, +f64
    def __call__(self, x: _ToSubFloat | np.float64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # Nd, +f64
    def __call__(self, x: _ToSubFloatND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload  # f32 | f64 | g (scalar | Nd)
    def __call__[ST: _LFloat_D](self, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload  # scalar, dtype= | signature=
    def __call__(
        self, x: onp.ToFloat, /, out: _Out1[None] = None, **kw: Unpack[_Kw11g]
    ) -> np.float64 | Any: ...  # zuban:ignore[overload-cannot-match]
    @overload  # Nd, dtype= | signature=
    def __call__(self, x: onp.ToFloatND, /, out: _Out1[None] = None, **kw: Unpack[_Kw11g]) -> _FloatND: ...
    @overload  # out=<given>
    def __call__[OutT: _OutArray](self, x: onp.ToFloat | onp.ToFloatND, /, out: _Out1[OutT], **kw: Unpack[_Kw11g]) -> OutT: ...

@final
@type_check_only
class _UFunc11c[NameT: LiteralString](_UFunc11[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["F->F", "D->D"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /, out: None = None) -> ArrayT: ...
    @overload
    def __call__(self, x: _ToSubComplex128, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.complex128: ...
    @overload
    def __call__(self, x: _ToSubComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Complex128ND: ...
    @overload
    def __call__[ST: _Complex_D](self, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__(self, x: _ToComplex128, /, out: _Out1[None] = None, **kw: Unpack[_Kw11c]) -> np.complex128 | Any: ...
    @overload
    def __call__(self, x: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw11c]) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](self, x: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw11c]) -> OutT: ...

@final
@type_check_only
class _UFunc11fc[NameT: LiteralString](_UFunc11[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["f->f", "d->d", "F->F", "D->D"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /, out: None = None) -> ArrayT: ...
    @overload
    def __call__(self, x: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload
    def __call__(self, x: _ToSubFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(self, x: op.JustComplex | np.complex128, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.complex128: ...
    @overload
    def __call__[ST: _Inexact_D](self, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__(self, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw11fc]) -> np.float64 | Any: ...
    @overload
    def __call__(self, x: _ToComplex128, /, out: _Out1[None] = None, **kw: Unpack[_Kw11fc]) -> np.complex128 | Any: ...
    @overload
    def __call__(self, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw11fc]) -> _FloatND: ...
    @overload
    def __call__(self, x: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw11fc]) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](self, x: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw11fc]) -> OutT: ...

@final
@type_check_only
class _UFunc12f[NameT: LiteralString](_UFunc12[NameT]):
    # for `it[2]i0k0` and `it[2]j0y0`
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["f->ff", "d->dd"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /) -> _Tuple2[ArrayT]: ...
    @overload
    def __call__(self, x: _ToSubFloat64, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[np.float64]: ...
    @overload
    def __call__(self, x: _ToSubFloat64ND, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__[ST: _Float_D](self, x: ST, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[ST]: ...
    @overload
    def __call__(self, x: onp.ToFloat64, /, out: _None2 = ..., **kw: Unpack[_Kw12f]) -> _Tuple2[np.float64 | Any]: ...
    @overload
    def __call__(self, x: onp.ToFloat64_ND, /, out: _None2 = ..., **kw: Unpack[_Kw12f]) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self, x: _ToFloat64OrND, /, out: tuple[OutT1, OutT2], **kw: Unpack[_Kw12f]
    ) -> tuple[OutT1, OutT2]: ...

@final
@type_check_only
class _UFunc12c[NameT: LiteralString](_UFunc12[NameT]):
    # `modfresnel{m,p}`
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["f->FF", "d->DD"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /) -> _Tuple2[ArrayT]: ...
    @overload
    def __call__(self, x: _ToSubFloat64, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[np.complex128]: ...
    @overload
    def __call__(self, x: _AsFloat64ND, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[_Complex128ND]: ...
    @overload
    def __call__(self, x: onp.ToFloat64, /, out: _None2 = ..., **kw: Unpack[_Kw12c]) -> _Tuple2[np.complex128 | Any]: ...
    @overload
    def __call__(self, x: onp.ToFloat64_ND, /, out: _None2 = ..., **kw: Unpack[_Kw12c]) -> _Tuple2[_ComplexND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self, x: _ToFloat64OrND, /, out: tuple[OutT1, OutT2], **kw: Unpack[_Kw12c]
    ) -> tuple[OutT1, OutT2]: ...

@final
@type_check_only
class _UFunc12fc[NameT: LiteralString](_UFunc12[NameT]):
    # `fresnel`, `sici`, `shichi`
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["f->ff", "d->dd", "F->FF", "D->DD"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /) -> _Tuple2[ArrayT]: ...
    @overload
    def __call__(self, x: _ToSubFloat64, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[np.float64]: ...
    @overload
    def __call__(self, x: _ToSubFloat64ND, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__[ST: _Inexact_D](self, x: ST, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[ST]: ...
    @overload
    def __call__(self, x: onp.ToFloat64, /, out: _None2 = ..., **kw: Unpack[_Kw12fc]) -> _Tuple2[np.float64 | Any]: ...
    @overload
    def __call__(self, x: _ToComplex128, /, out: _None2 = ..., **kw: Unpack[_Kw12fc]) -> _Tuple2[np.complex128 | Any]: ...
    @overload
    def __call__(self, x: onp.ToFloat64_ND, /, out: _None2 = ..., **kw: Unpack[_Kw12fc]) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(self, x: _ToComplex128ND, /, out: _None2 = ..., **kw: Unpack[_Kw12fc]) -> _Tuple2[_ComplexND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self, x: _ToComplex128_D, /, out: tuple[OutT1, OutT2], **kw: Unpack[_Kw12fc]
    ) -> tuple[OutT1, OutT2]: ...

@final
@type_check_only
class _UFunc14f[NameT: LiteralString](_UFunc14[NameT]):
    # `itairy`
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["f->ffff", "d->dddd"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /) -> _Tuple4[ArrayT]: ...
    @overload
    def __call__(self, x: _ToSubFloat64, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[np.float64]: ...
    @overload
    def __call__(self, x: _ToSubFloat64ND, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[_Float64ND]: ...
    @overload
    def __call__[ST: _Float_D](self, x: ST, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[ST]: ...
    @overload
    def __call__(self, x: onp.ToFloat64, /, out: _None4 = ..., **kw: Unpack[_Kw14f]) -> _Tuple4[np.float64 | Any]: ...
    @overload
    def __call__(self, x: onp.ToFloat64_ND, /, out: _None4 = ..., **kw: Unpack[_Kw14f]) -> _Tuple4[_FloatND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray, OutT3: _OutArray, OutT4: _OutArray](
        self, x: _ToFloat64OrND, /, out: tuple[OutT1, OutT2, OutT3, OutT4], **kw: Unpack[_Kw14f]
    ) -> tuple[OutT1, OutT2, OutT3, OutT4]: ...

@final
@type_check_only
class _UFunc14c[NameT: LiteralString](_UFunc14[NameT]):
    # `kelvin`
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["f->FFFF", "d->DDDD"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /) -> _Tuple4[ArrayT]: ...
    @overload
    def __call__(self, x: _ToSubFloat64, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[np.complex128]: ...
    @overload
    def __call__(self, x: _AsFloat64ND, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[_Complex128ND]: ...
    @overload
    def __call__(self, x: onp.ToFloat64, /, out: _None4 = ..., **kw: Unpack[_Kw14c]) -> _Tuple4[np.complex128 | Any]: ...
    @overload
    def __call__(self, x: onp.ToFloat64_ND, /, out: _None4 = ..., **kw: Unpack[_Kw14c]) -> _Tuple4[_ComplexND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray, OutT3: _OutArray, OutT4: _OutArray](
        self, x: _ToFloat64OrND, /, out: tuple[OutT1, OutT2, OutT3, OutT4], **kw: Unpack[_Kw14c]
    ) -> tuple[OutT1, OutT2, OutT3, OutT4]: ...

@final
@type_check_only
class _UFunc14fc[NameT: LiteralString](_UFunc14[NameT]):
    # `airy[e]`
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["f->ffff", "d->dddd", "F->FFFF", "D->DDDD"]]: ...
    #
    @overload  # array API
    def __call__[ArrayT: XPArray](self, x: ArrayT, /) -> _Tuple4[ArrayT]: ...
    @overload
    def __call__(self, x: _ToSubFloat64, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[np.float64]: ...
    @overload
    def __call__(self, x: _ToSubFloat64ND, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[_Float64ND]: ...
    @overload
    def __call__[ST: _Inexact_D](self, x: ST, /, out: _None4 = ..., **kw: Unpack[_KwBase]) -> _Tuple4[ST]: ...
    @overload
    def __call__(self, x: onp.ToFloat64, /, out: _None4 = ..., **kw: Unpack[_Kw14fc]) -> _Tuple4[np.float64 | Any]: ...
    @overload
    def __call__(self, x: _ToComplex128, /, out: _None4 = ..., **kw: Unpack[_Kw14fc]) -> _Tuple4[np.complex128 | Any]: ...
    @overload
    def __call__(self, x: onp.ToFloat64_ND, /, out: _None4 = ..., **kw: Unpack[_Kw14fc]) -> _Tuple4[_FloatND]: ...
    @overload
    def __call__(self, x: _ToComplex128ND, /, out: _None4 = ..., **kw: Unpack[_Kw14fc]) -> _Tuple4[_ComplexND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray, OutT3: _OutArray, OutT4: _OutArray](
        self, x: _ToComplex128_D, /, out: tuple[OutT1, OutT2, OutT3, OutT4], **kw: Unpack[_Kw14fc]
    ) -> tuple[OutT1, OutT2, OutT3, OutT4]: ...

@final
@type_check_only
class _UFunc21ld[NameT: LiteralString](_UFunc21[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["ld->d", "qd->d"]]: ...
    #
    @overload
    def __call__(self, n: onp.ToInt, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw21ld]) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, n: T1 | op.JustInt, x: _XPOrFloat[T2], /, out: None = None) -> T1 | T2: ...
    @overload
    def __call__(self, n: onp.ToIntND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21ld]) -> _Float64ND: ...
    @overload
    def __call__(self, n: _ToInt_D, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21ld]) -> _Float64ND: ...
    @overload
    def __call__[OutT: _OutArray](self, n: _ToInt_D, x: _ToFloat64OrND, /, out: _Out1[OutT], **kw: Unpack[_Kw21ld]) -> OutT: ...

@final
@type_check_only
class _UFunc21f[NameT: LiteralString](_UFunc21[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["ff->f", "dd->d"]]: ...
    #
    @overload
    def __call__(self, a: _ToSubFloat64, b: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], /, out: None = None) -> T1 | T2: ...
    @overload
    def __call__(
        self, a: _SubFloat64 | np.float64, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: _SubFloat64 | np.float64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: ST, b: _JustFloating[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: _JustFloating[ST] | _ToFloat32, b: op.Just[ST], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self, a: _JustND[ST], b: op.Just[ST] | _JustND[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self, a: op.Just[ST] | _JustND[ST] | _ToFloat32, b: _JustND[ST], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(self, a: _AsFloat64ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(self, a: _ToFloat64OrND, b: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw21f]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(self, a: onp.ToFloat64_ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21f]) -> _FloatND: ...
    @overload
    def __call__(self, a: _ToFloat64OrND, b: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21f]) -> _FloatND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, /, out: _Out1[OutT], **kw: Unpack[_Kw21f]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc21ldf[NameT: LiteralString](_UFunc21[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[3]: ...
    @property
    @override
    def types(self, /) -> list[L["ld->d", "ff->f", "dd->d"]]: ...
    #
    @overload
    def __call__(self, a: _ToSubFloat64, b: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], /, out: None = None) -> T1 | T2: ...
    @overload
    def __call__(self, a: onp.ToInt, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload
    def __call__(self, a: onp.ToIntND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(self, a: _ToInt_D, b: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float](
        self, a: _JustND[ST], b: op.Just[ST] | _JustND[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self, a: op.Just[ST] | _JustND[ST] | _ToFloat32, b: _JustND[ST], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(self, a: _AsFloat64ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(self, a: _ToFloat64OrND, b: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: ST, b: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: op.Just[ST] | _ToFloat32, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw21ldf]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21ldf]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21ldf]
    ) -> _FloatND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, /, out: _Out1[OutT], **kw: Unpack[_Kw21ldf]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc21c1[NameT: LiteralString](_UFunc21[NameT]):
    # for the four `hankel(1|2)e?` functions
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["fF->F", "dD->D"]]: ...
    #
    @overload
    def __call__(
        self, a: _ToSubFloat64, b: _ToSubComplex128, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], /, out: None = None) -> T1 | T2: ...
    @overload
    def __call__(
        self, a: _AsFloat64ND, b: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Complex128ND: ...
    @overload
    def __call__[ShapeT: tuple[int, ...]](
        self, a: _SubFloat64 | np.float64, b: onp.ArrayND[_Complex, ShapeT], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[np.complex128, ShapeT]: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToSubComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Complex128ND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: npc.inexact64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self, a: _SubFloat64 | np.float64, b: np.complex64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex_D](self, a: _ToFloat32, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: _ToComplex128, /, out: _Out1[None] = None, **kw: Unpack[_Kw21c1]
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw21c1]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21c1]
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToFloat64OrND, b: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw21c1]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc21fc1[NameT: LiteralString](_UFunc21[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["ff->f", "dd->d", "fF->F", "dD->D"]]: ...
    #
    @overload
    def __call__(self, a: _ToSubFloat64, b: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], /, out: None = None) -> T1 | T2: ...
    @overload
    def __call__(
        self, a: _SubFloat64 | np.float64, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: _SubFloat64 | np.float64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload
    def __call__(
        self, a: _SubFloat64 | np.float64, b: _Complex, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self, a: _ToFloat64NoF32, b: op.JustComplex | np.complex128, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex_D](self, a: _ToFloat32, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: _JustFloating[ST] | _ToFloat32, b: op.Just[ST], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: ST, b: _JustFloating[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self, a: op.Just[ST] | _JustND[ST] | _ToFloat32, b: _JustND[ST], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self, a: _JustND[ST], b: op.Just[ST] | _JustND[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(self, a: _AsFloat64ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(self, a: _ToFloat64OrND, b: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__[ShapeT: tuple[int, ...]](
        self, a: _SubFloat64 | np.float64, b: onp.ArrayND[_Complex, ShapeT], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[np.complex128, ShapeT]: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self,
        a: onp.ToFloat64,
        b: op.JustComplex | np.complex64 | np.complex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw21fc1],
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToFloat64OrND, b: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw21fc1]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc21ldfc1[NameT: LiteralString](_UFunc21[NameT]):
    # `eval_*`
    @property
    @override
    def ntypes(self, /) -> L[7]: ...
    @property
    @override
    def types(self, /) -> list[L["id->d", "ld->d", "qd->d", "ff->f", "fF->F", "dd->d", "dD->D"]]: ...
    #
    @overload
    def __call__(self, a: _ToSubFloat64, b: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], /, out: None = None) -> T1 | T2: ...
    @overload
    def __call__(self, a: onp.ToInt, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload
    def __call__(self, a: onp.ToIntND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(self, a: _ToInt_D, b: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__[ST: _Double_D](self, a: onp.ToFloat64, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__(
        self, a: _SubFloat64 | np.float64, b: np.complex64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self, a: _ToFloat64NoF32, b: op.JustComplex | np.complex128, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex_D](self, a: _ToFloat32, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: _JustFloating[ST] | _ToFloat32, b: op.Just[ST], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self, a: op.Just[ST] | _JustND[ST] | _ToFloat32, b: _JustND[ST], /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self, a: _JustND[ST], b: op.Just[ST] | _JustND[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(self, a: _AsFloat64ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__(self, a: _ToFloat64OrND, b: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: ST, b: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self,
        a: onp.ToFloat64,
        b: op.JustComplex | np.complex64 | np.complex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw21fc1],
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToFloat64OrND, b: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw21fc1]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc21fc2[NameT: LiteralString](_UFunc21[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["ff->f", "dd->d", "FF->F", "DD->D"]]: ...
    #
    @overload
    def __call__(self, a: _ToSubFloat64, b: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], /, out: None = None) -> T1 | T2: ...
    @overload
    def __call__[ST: _Inexact_D](self, a: _ToFloat32, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__[ST: _Inexact_D](self, a: ST, b: _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__[ST: onp.ArrayND[npc.inexact64]](
        self, a: onp.ToFloat64, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: onp.ArrayND[npc.inexact64]](
        self, a: ST, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, a: _ToSubFloat64ND | _Float64ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToSubFloat64ND | _Float64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _SubFloat64 | npc.inexact64, b: _Complex | op.JustComplex, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self, a: _Complex | op.JustComplex, b: _SubFloat64 | npc.inexact64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex](self, a: ST, b: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]) -> ST: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc2]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self, a: _ToComplex128, b: _ToComplex128, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc2]
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc2]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc2]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: _ToComplex128ND, b: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc2]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, a: _ToComplex128_D, b: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw21fc2]
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToComplex128_D, b: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw21fc2]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc22f[NameT: LiteralString](_UFunc22[NameT]):
    # `pb{dv,vv,wa}`
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["ff->ff", "dd->dd"]]: ...
    #
    @overload
    def __call__(
        self, v: _ToSubFloat64, x: _ToSubFloat64, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[np.float64]: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, v: _XPOrFloat[T1], x: _XPOrFloat[T2], /) -> _Tuple2[T1 | T2]: ...
    @overload
    def __call__[ST: _Float_D](self, v: _ToFloat32, x: ST, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](self, v: ST, x: _ToFloat32, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float64ND](self, v: onp.ToFloat64, x: ST, /, out: _None2 = ..., **kw: Unpack[_KwBase]) -> _Tuple2[ST]: ...
    @overload
    def __call__(
        self,
        v: _ToND[_SubFloat64 | np.float64, op.Just[float] | op.JustInt],
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        v: _ToFloat64OrND,
        x: _ToND[_SubFloat64 | np.float64, op.Just[float] | op.JustInt],
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self, v: onp.ToFloat64, x: onp.ToFloat64, /, out: _None2 = ..., **kw: Unpack[_Kw22f]
    ) -> _Tuple2[np.float64 | Any]: ...
    @overload
    def __call__(
        self, v: _ToFloat64OrND, x: onp.ToFloat64_ND, /, out: _None2 = ..., **kw: Unpack[_Kw22f]
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self, v: onp.ToFloat64_ND, x: _ToFloat64OrND, /, out: _None2 = ..., **kw: Unpack[_Kw22f]
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self, v: _ToFloat64OrND, x: _ToFloat64OrND, /, out: tuple[OutT1, OutT2], **kw: Unpack[_Kw22f]
    ) -> tuple[OutT1, OutT2]: ...

@final
@type_check_only
class _UFunc24f[NameT: LiteralString](_UFunc24[NameT]):
    # `ellipj`
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["ff->ffff", "dd->dddd"]]: ...
    #
    @overload
    def __call__(
        self, u: _ToSubFloat64, m: _ToSubFloat64, /, out: _None4 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple4[np.float64]: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](self, u: _XPOrFloat[T1], m: _XPOrFloat[T2], /) -> _Tuple4[T1 | T2]: ...
    @overload
    def __call__[ST: _Float](
        self, u: op.Just[ST] | _JustND[ST] | _ToFloat32, m: _JustND[ST], /, out: _None4 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple4[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self, u: _JustND[ST], m: op.Just[ST] | _JustND[ST] | _ToFloat32, /, out: _None4 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple4[onp.ArrayND[ST]]: ...
    @overload
    def __call__(
        self, u: _AsFloat64ND, m: _ToFloat64OrND, /, out: _None4 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple4[_Float64ND]: ...
    @overload
    def __call__(
        self, u: _ToFloat64OrND, m: _AsFloat64ND, /, out: _None4 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple4[_Float64ND]: ...
    @overload
    def __call__[ST: _Float_D](
        self, u: op.Just[ST] | _ToFloat32, m: ST, /, out: _None4 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple4[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self, u: ST, m: op.Just[ST] | _ToFloat32, /, out: _None4 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple4[ST]: ...
    @overload
    def __call__(
        self, u: onp.ToFloat64, m: onp.ToFloat64, /, out: _None4 = ..., **kw: Unpack[_Kw24f]
    ) -> _Tuple4[np.float64 | Any]: ...
    @overload
    def __call__(
        self, u: _ToFloat64OrND, m: onp.ToFloat64_ND, /, out: _None4 = ..., **kw: Unpack[_Kw24f]
    ) -> _Tuple4[_FloatND]: ...
    @overload
    def __call__(
        self, u: onp.ToFloat64_ND, m: _ToFloat64OrND, /, out: _None4 = ..., **kw: Unpack[_Kw24f]
    ) -> _Tuple4[_FloatND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray, OutT3: _OutArray, OutT4: _OutArray](
        self, u: _ToFloat64OrND, m: _ToFloat64OrND, /, out: tuple[OutT1, OutT2, OutT3, OutT4], **kw: Unpack[_Kw24f]
    ) -> tuple[OutT1, OutT2, OutT3, OutT4]: ...

@final
@type_check_only
class _UFunc31f[NameT: LiteralString](_UFunc31[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2, 3]: ...
    @property
    @override
    def types(self, /) -> list[L["fff->f", "ddd->d"]] | list[L["fff->f", "dld->d", "ddd->d"]]: ...
    #
    @overload
    def __call__(
        self, a: _ToSubFloat64, b: _ToSubFloat64, x: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray](
        self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], x: _XPOrFloat[T3], /, out: None = None
    ) -> T1 | T2 | T3: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        a: ST,
        b: _JustFloating[ST] | _ToFloat32,
        x: _JustFloating[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        a: _JustFloating[ST] | _ToFloat32,
        b: op.Just[ST],
        x: _JustFloating[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        a: _JustFloating[ST] | _ToFloat32,
        b: _JustFloating[ST] | _ToFloat32,
        x: op.Just[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self,
        a: _JustND[ST],
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self, a: _AsFloat64ND, b: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _AsFloat64ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, x: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: onp.ToFloat64, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: onp.ToFloat64_ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> _FloatND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[OutT], **kw: Unpack[_Kw31f]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc31ldf[NameT: LiteralString](_UFunc31[NameT]):
    # `nbdtr`, `nbdtrc`, and `nbdtri`
    @property
    @override
    def ntypes(self, /) -> L[3]: ...
    @property
    @override
    def types(self, /) -> list[L["lld->d", "fff->f", "ddd->d"]]: ...
    #
    @overload
    def __call__(
        self, a: _ToSubFloat64, b: _ToSubFloat64, x: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray](
        self, a: _XPOrFloat[T1], b: _XPOrFloat[T2], x: _XPOrFloat[T3], /, out: None = None
    ) -> T1 | T2 | T3: ...
    @overload
    def __call__(
        self, a: onp.ToInt, b: onp.ToInt, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload
    def __call__(
        self, a: onp.ToIntND, b: _ToInt_D, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _ToInt_D, b: onp.ToIntND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _ToInt_D, b: _ToInt_D, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: ST, b: op.Just[ST] | _ToFloat32, x: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: op.Just[ST] | _ToFloat32, b: ST, x: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, a: op.Just[ST] | _ToFloat32, b: op.Just[ST] | _ToFloat32, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, a: _AsFloat64ND, b: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _AsFloat64ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, x: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64, b: onp.ToFloat64, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: _ToFloat64OrND, b: onp.ToFloat64_ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, a: onp.ToFloat64_ND, b: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31f]
    ) -> _FloatND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, a: _ToFloat64OrND, b: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[OutT], **kw: Unpack[_Kw31f]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc31fc1[NameT: LiteralString](_UFunc31[NameT]):
    # `hyp1f1`
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["fff->f", "ddd->d", "ffF->F", "ddD->D"]]: ...
    #
    @overload
    def __call__(
        self, n: _ToSubFloat64, a: _ToSubFloat64, x: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray](
        self, n: _XPOrFloat[T1], a: _XPOrFloat[T2], x: _XPOrFloat[T3], /, out: None = None
    ) -> T1 | T2 | T3: ...
    @overload
    def __call__[ST: _Double_D](
        self, n: onp.ToFloat64, a: onp.ToFloat64, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, n: _SubFloat64 | np.float64, a: onp.ToFloat64, x: np.complex64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64, a: _SubFloat64 | np.float64, x: np.complex64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64NoF32,
        a: _ToFloat64NoF32,
        x: op.JustComplex | np.complex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex_D](
        self, n: _ToFloat32, a: _ToFloat32, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: _JustFloating[ST] | _ToFloat32,
        a: _JustFloating[ST] | _ToFloat32,
        x: op.Just[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: _JustND[ST],
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self, n: _AsFloat64ND, a: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _AsFloat64ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self, n: op.Just[ST] | _ToFloat32, a: ST, x: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, n: ST, a: op.Just[ST] | _ToFloat32, x: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64, a: onp.ToFloat64, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64, a: onp.ToFloat64, x: _ToComplex128, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: onp.ToFloat64_ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64_ND, a: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: onp.ToFloat64_ND, x: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64_ND, a: _ToFloat64OrND, x: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw31fc1]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc31ldfc1[NameT: LiteralString](_UFunc31[NameT]):
    # `eval_{gegenbauer,genlaguerre}`
    @property
    @override
    def ntypes(self, /) -> L[7]: ...
    @property
    @override
    def types(self, /) -> list[L["idd->d", "ldd->d", "qdd->d", "fff->f", "ffF->F", "ddd->d", "ddD->D"]]: ...
    #
    @overload
    def __call__(
        self, n: _ToSubFloat64, a: _ToSubFloat64, x: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray](
        self, n: _XPOrFloat[T1], a: _XPOrFloat[T2], x: _XPOrFloat[T3], /, out: None = None
    ) -> T1 | T2 | T3: ...
    @overload
    def __call__(
        self, n: onp.ToInt, a: onp.ToFloat64, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload
    def __call__(
        self, n: onp.ToIntND, a: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, n: _ToInt_D, a: onp.ToFloat64_ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, n: _ToInt_D, a: _ToFloat64OrND, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Double_D](
        self, n: onp.ToFloat64, a: onp.ToFloat64, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, n: _SubFloat64 | np.float64, a: onp.ToFloat64, x: np.complex64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64, a: _SubFloat64 | np.float64, x: np.complex64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64NoF32,
        a: _ToFloat64NoF32,
        x: op.JustComplex | np.complex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex_D](
        self, n: _ToFloat32, a: _ToFloat32, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: _JustFloating[ST] | _ToFloat32,
        a: _JustFloating[ST] | _ToFloat32,
        x: op.Just[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: _JustND[ST],
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self, n: _AsFloat64ND, a: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _AsFloat64ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self, n: op.Just[ST] | _ToFloat32, a: ST, x: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self, n: ST, a: op.Just[ST] | _ToFloat32, x: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64, a: onp.ToFloat64, x: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64, a: onp.ToFloat64, x: _ToComplex128, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: onp.ToFloat64_ND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64_ND, a: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, n: _ToFloat64OrND, a: onp.ToFloat64_ND, x: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, n: onp.ToFloat64_ND, a: _ToFloat64OrND, x: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc1]
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, n: _ToFloat64OrND, a: _ToFloat64OrND, x: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw31fc1]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc31fc3[NameT: LiteralString](_UFunc31[NameT]):
    # `ellipr{d,f,g}``
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["fff->f", "ddd->d", "FFF->F", "DDD->D"]]: ...
    #
    @overload
    def __call__(
        self, x: _ToSubFloat64, y: _ToSubFloat64, z: _ToSubFloat64, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray](
        self, x: _XPOrFloat[T1], y: _XPOrFloat[T2], z: _XPOrFloat[T3], /, out: None = None
    ) -> T1 | T2 | T3: ...
    @overload
    def __call__[ST: _Inexact](
        self,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        y: op.Just[ST] | _JustND[ST] | _ToFloat32,
        z: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Inexact](
        self,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        y: _JustND[ST],
        z: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Inexact](
        self,
        x: _JustND[ST],
        y: op.Just[ST] | _JustND[ST] | _ToFloat32,
        z: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self, x: _AsFloat64ND, y: _ToFloat64OrND, z: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, x: _ToFloat64OrND, y: _AsFloat64ND, z: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self, x: _ToFloat64OrND, y: _ToFloat64OrND, z: _AsFloat64ND, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Inexact_D](
        self, x: op.Just[ST] | _ToFloat32, y: op.Just[ST] | _ToFloat32, z: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Inexact_D](
        self, x: op.Just[ST] | _ToFloat32, y: ST, z: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Inexact_D](
        self, x: ST, y: op.Just[ST] | _ToFloat32, z: op.Just[ST] | _ToFloat32, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self, x: onp.ToFloat64, y: onp.ToFloat64, z: onp.ToFloat64, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self, x: _ToComplex128, y: _ToComplex128, z: _ToComplex128, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self, x: _ToFloat64OrND, y: _ToFloat64OrND, z: onp.ToFloat64_ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, x: _ToFloat64OrND, y: onp.ToFloat64_ND, z: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, x: onp.ToFloat64_ND, y: _ToFloat64OrND, z: _ToFloat64OrND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> _FloatND: ...
    @overload
    def __call__(
        self, x: _ToComplex128_D, y: _ToComplex128_D, z: _ToComplex128ND, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, x: _ToComplex128_D, y: _ToComplex128ND, z: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self, x: _ToComplex128ND, y: _ToComplex128_D, z: _ToComplex128_D, /, out: _Out1[None] = None, **kw: Unpack[_Kw31fc3]
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self, x: _ToComplex128_D, y: _ToComplex128_D, z: _ToComplex128_D, /, out: _Out1[OutT], **kw: Unpack[_Kw31fc3]
    ) -> OutT: ...

@final
@type_check_only
class _UFunc32f[NameT: LiteralString](_UFunc32[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["fff->ff", "ddd->dd"]]: ...
    #
    @overload
    def __call__(
        self, m: _ToSubFloat64, q: _ToSubFloat64, x: _ToSubFloat64, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[np.float64]: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray](
        self, m: _XPOrFloat[T1], q: _XPOrFloat[T2], x: _XPOrFloat[T3], /
    ) -> _Tuple2[T1 | T2 | T3]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        q: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        q: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: _JustND[ST],
        q: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__(
        self, m: _AsFloat64ND, q: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self, m: _ToFloat64OrND, q: _AsFloat64ND, x: _ToFloat64OrND, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self, m: _ToFloat64OrND, q: _ToFloat64OrND, x: _AsFloat64ND, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__[ST: _Float_D](
        self, m: op.Just[ST] | _ToFloat32, q: op.Just[ST] | _ToFloat32, x: ST, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self, m: op.Just[ST] | _ToFloat32, q: ST, x: op.Just[ST] | _ToFloat32, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self, m: ST, q: op.Just[ST] | _ToFloat32, x: op.Just[ST] | _ToFloat32, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__(
        self, m: onp.ToFloat64, q: onp.ToFloat64, x: onp.ToFloat64, /, out: _None2 = ..., **kw: Unpack[_Kw32f]
    ) -> _Tuple2[np.float64 | Any]: ...
    @overload
    def __call__(
        self, m: _ToFloat64OrND, q: _ToFloat64OrND, x: onp.ToFloat64_ND, /, out: _None2 = ..., **kw: Unpack[_Kw32f]
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self, m: _ToFloat64OrND, q: onp.ToFloat64_ND, x: _ToFloat64OrND, /, out: _None2 = ..., **kw: Unpack[_Kw32f]
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self, m: onp.ToFloat64_ND, q: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _None2 = ..., **kw: Unpack[_Kw32f]
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self, m: _ToFloat64OrND, q: _ToFloat64OrND, x: _ToFloat64OrND, /, out: tuple[OutT1, OutT2], **kw: Unpack[_Kw32f]
    ) -> tuple[OutT1, OutT2]: ...

@final
@type_check_only
class _UFunc32fDeprecated[NameT: LiteralString](_UFunc32[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["fff->ff", "ddd->dd"]]: ...
    #
    @overload  # scalar
    @deprecated("This function will be removed in SciPy 2.2.0. Use `mathieu_{ce,se}` with `x` in radians instead.")
    def __call__(
        self, m: onp.ToFloat64, q: onp.ToFloat64, x: onp.ToFloat64, /, out: _None2 = ..., **kw: Unpack[_Kw32f]
    ) -> _Tuple2[np.float64 | Any]: ...
    @overload  # Nd
    @deprecated("This function will be removed in SciPy 2.2.0. Use `mathieu_{ce,se}` with `x` in radians instead.")
    def __call__(
        self, m: _ToFloat64OrND, q: _ToFloat64OrND, x: _ToFloat64OrND, /, out: _None2 = ..., **kw: Unpack[_Kw32f]
    ) -> _Tuple2[onp.ArrayND[np.float64 | Any]]: ...
    @overload  # out=<given>
    @deprecated("This function will be removed in SciPy 2.2.0. Use `mathieu_{ce,se}` with `x` in radians instead.")
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self, m: _ToFloat64OrND, q: _ToFloat64OrND, x: _ToFloat64OrND, /, out: tuple[OutT1, OutT2], **kw: Unpack[_Kw32f]
    ) -> tuple[OutT1, OutT2]: ...

@final
@type_check_only
class _UFunc41f[NameT: LiteralString](_UFunc41[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["ffff->f", "dddd->d"]]: ...
    #
    @overload
    def __call__(
        self,
        dfn: _ToSubFloat64,
        dfd: _ToSubFloat64,
        nc: _ToSubFloat64,
        f: _ToSubFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, dfn: _XPOrFloat[T1], dfd: _XPOrFloat[T2], nc: _XPOrFloat[T3], f: _XPOrFloat[T4], /, out: None = None
    ) -> T1 | T2 | T3 | T4: ...
    @overload
    def __call__[ST: _Float](
        self,
        dfn: op.Just[ST] | _JustND[ST] | _ToFloat32,
        dfd: op.Just[ST] | _JustND[ST] | _ToFloat32,
        nc: op.Just[ST] | _JustND[ST] | _ToFloat32,
        f: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        dfn: op.Just[ST] | _JustND[ST] | _ToFloat32,
        dfd: op.Just[ST] | _JustND[ST] | _ToFloat32,
        nc: _JustND[ST],
        f: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        dfn: op.Just[ST] | _JustND[ST] | _ToFloat32,
        dfd: _JustND[ST],
        nc: op.Just[ST] | _JustND[ST] | _ToFloat32,
        f: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        dfn: _JustND[ST],
        dfd: op.Just[ST] | _JustND[ST] | _ToFloat32,
        nc: op.Just[ST] | _JustND[ST] | _ToFloat32,
        f: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self,
        dfn: _AsFloat64ND,
        dfd: _ToFloat64OrND,
        nc: _ToFloat64OrND,
        f: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        dfn: _ToFloat64OrND,
        dfd: _AsFloat64ND,
        nc: _ToFloat64OrND,
        f: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        dfn: _ToFloat64OrND,
        dfd: _ToFloat64OrND,
        nc: _AsFloat64ND,
        f: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        dfn: _ToFloat64OrND,
        dfd: _ToFloat64OrND,
        nc: _ToFloat64OrND,
        f: _AsFloat64ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        dfn: op.Just[ST] | _ToFloat32,
        dfd: op.Just[ST] | _ToFloat32,
        nc: op.Just[ST] | _ToFloat32,
        f: ST,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        dfn: op.Just[ST] | _ToFloat32,
        dfd: op.Just[ST] | _ToFloat32,
        nc: ST,
        f: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        dfn: op.Just[ST] | _ToFloat32,
        dfd: ST,
        nc: op.Just[ST] | _ToFloat32,
        f: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        dfn: ST,
        dfd: op.Just[ST] | _ToFloat32,
        nc: op.Just[ST] | _ToFloat32,
        f: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__(
        self,
        dfn: onp.ToFloat64,
        dfd: onp.ToFloat64,
        nc: onp.ToFloat64,
        f: onp.ToFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41f],
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self,
        dfn: _ToFloat64OrND,
        dfd: _ToFloat64OrND,
        nc: _ToFloat64OrND,
        f: onp.ToFloat64_ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41f],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        dfn: _ToFloat64OrND,
        dfd: _ToFloat64OrND,
        nc: onp.ToFloat64_ND,
        f: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41f],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        dfn: _ToFloat64OrND,
        dfd: onp.ToFloat64_ND,
        nc: _ToFloat64OrND,
        f: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41f],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        dfn: onp.ToFloat64_ND,
        dfd: _ToFloat64OrND,
        nc: _ToFloat64OrND,
        f: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41f],
    ) -> _FloatND: ...
    @overload
    def __call__[OutT: _OutArray](
        self,
        dfn: _ToFloat64OrND,
        dfd: _ToFloat64OrND,
        nc: _ToFloat64OrND,
        f: _ToFloat64OrND,
        /,
        out: _Out1[OutT],
        **kw: Unpack[_Kw41f],
    ) -> OutT: ...

@final
@type_check_only
class _UFunc41fc1[NameT: LiteralString](_UFunc41[NameT]):
    # `hyp2f1`
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["ffff->f", "dddd->d", "fffF->F", "dddD->D"]]: ...
    #
    @overload
    def __call__(
        self,
        n: _ToSubFloat64,
        a: _ToSubFloat64,
        b: _ToSubFloat64,
        x: _ToSubFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, n: _XPOrFloat[T1], a: _XPOrFloat[T2], b: _XPOrFloat[T3], x: _XPOrFloat[T4], /, out: None = None
    ) -> T1 | T2 | T3 | T4: ...
    @overload
    def __call__[ST: _Double_D](
        self, n: onp.ToFloat64, a: onp.ToFloat64, b: onp.ToFloat64, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self,
        n: _SubFloat64 | np.float64,
        a: onp.ToFloat64,
        b: onp.ToFloat64,
        x: np.complex64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: _SubFloat64 | np.float64,
        b: onp.ToFloat64,
        x: np.complex64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: onp.ToFloat64,
        b: _SubFloat64 | np.float64,
        x: np.complex64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64NoF32,
        a: _ToFloat64NoF32,
        b: _ToFloat64NoF32,
        x: op.JustComplex | np.complex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex_D](
        self, n: _ToFloat32, a: _ToFloat32, b: _ToFloat32, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: _JustFloating[ST] | _ToFloat32,
        a: _JustFloating[ST] | _ToFloat32,
        b: _JustFloating[ST] | _ToFloat32,
        x: op.Just[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: _JustND[ST],
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: _JustND[ST],
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self,
        n: _AsFloat64ND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _AsFloat64ND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _AsFloat64ND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _AsFloat64ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: op.Just[ST] | _ToFloat32,
        a: op.Just[ST] | _ToFloat32,
        b: ST,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: op.Just[ST] | _ToFloat32,
        a: ST,
        b: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: ST,
        a: op.Just[ST] | _ToFloat32,
        b: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: onp.ToFloat64,
        b: onp.ToFloat64,
        x: onp.ToFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: onp.ToFloat64,
        b: onp.ToFloat64,
        x: _ToComplex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: onp.ToFloat64_ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: onp.ToFloat64_ND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: onp.ToFloat64_ND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64_ND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToComplex128ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: onp.ToFloat64_ND,
        x: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: onp.ToFloat64_ND,
        b: _ToFloat64OrND,
        x: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64_ND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToComplex128_D,
        /,
        out: _Out1[OutT],
        **kw: Unpack[_Kw41fc1],
    ) -> OutT: ...

@final
@type_check_only
class _UFunc41ldfc1[NameT: LiteralString](_UFunc41[NameT]):
    # `eval_[sh_]jacobi`
    @property
    @override
    def ntypes(self, /) -> L[7]: ...
    @property
    @override
    def types(self, /) -> list[L["iddd->d", "lddd->d", "qddd->d", "ffff->f", "fffF->F", "dddd->d", "dddD->D"]]: ...
    #
    @overload
    def __call__(
        self,
        n: _ToSubFloat64,
        a: _ToSubFloat64,
        b: _ToSubFloat64,
        x: _ToSubFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, n: _XPOrFloat[T1], a: _XPOrFloat[T2], b: _XPOrFloat[T3], x: _XPOrFloat[T4], /, out: None = None
    ) -> T1 | T2 | T3 | T4: ...
    @overload
    def __call__(
        self,
        n: onp.ToInt,
        a: onp.ToFloat64,
        b: onp.ToFloat64,
        x: onp.ToFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.float64: ...
    @overload
    def __call__(
        self,
        n: onp.ToIntND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToInt_D,
        a: onp.ToFloat64_ND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToInt_D,
        a: _ToFloat64OrND,
        b: onp.ToFloat64_ND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToInt_D,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: onp.ToFloat64_ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Double_D](
        self, n: onp.ToFloat64, a: onp.ToFloat64, b: onp.ToFloat64, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__(
        self,
        n: _SubFloat64 | np.float64,
        a: onp.ToFloat64,
        b: onp.ToFloat64,
        x: np.complex64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: _SubFloat64 | np.float64,
        b: onp.ToFloat64,
        x: np.complex64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: onp.ToFloat64,
        b: _SubFloat64 | np.float64,
        x: np.complex64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64NoF32,
        a: _ToFloat64NoF32,
        b: _ToFloat64NoF32,
        x: op.JustComplex | np.complex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.complex128: ...
    @overload
    def __call__[ST: _Complex_D](
        self, n: _ToFloat32, a: _ToFloat32, b: _ToFloat32, x: ST, /, out: _Out1[None] = None, **kw: Unpack[_KwBase]
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: _JustFloating[ST] | _ToFloat32,
        a: _JustFloating[ST] | _ToFloat32,
        b: _JustFloating[ST] | _ToFloat32,
        x: op.Just[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        a: _JustND[ST],
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Float](
        self,
        n: _JustND[ST],
        a: op.Just[ST] | _JustND[ST] | _ToFloat32,
        b: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self,
        n: _AsFloat64ND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _AsFloat64ND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _AsFloat64ND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _AsFloat64ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: op.Just[ST] | _ToFloat32,
        a: op.Just[ST] | _ToFloat32,
        b: ST,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: op.Just[ST] | _ToFloat32,
        a: ST,
        b: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        n: ST,
        a: op.Just[ST] | _ToFloat32,
        b: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: onp.ToFloat64,
        b: onp.ToFloat64,
        x: onp.ToFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64,
        a: onp.ToFloat64,
        b: onp.ToFloat64,
        x: _ToComplex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: onp.ToFloat64_ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: onp.ToFloat64_ND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: onp.ToFloat64_ND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64_ND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToComplex128ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: onp.ToFloat64_ND,
        x: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        n: _ToFloat64OrND,
        a: onp.ToFloat64_ND,
        b: _ToFloat64OrND,
        x: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        n: onp.ToFloat64_ND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc1],
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self,
        n: _ToFloat64OrND,
        a: _ToFloat64OrND,
        b: _ToFloat64OrND,
        x: _ToComplex128_D,
        /,
        out: _Out1[OutT],
        **kw: Unpack[_Kw41fc1],
    ) -> OutT: ...

@final
@type_check_only
class _UFunc41fc4[NameT: LiteralString](_UFunc41[NameT]):
    # `elliprj``
    @property
    @override
    def ntypes(self, /) -> L[4]: ...
    @property
    @override
    def types(self, /) -> list[L["ffff->f", "dddd->d", "FFFF->F", "DDDD->D"]]: ...
    #
    @overload
    def __call__(
        self,
        x: _ToSubFloat64,
        y: _ToSubFloat64,
        z: _ToSubFloat64,
        p: _ToSubFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> np.float64: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, x: _XPOrFloat[T1], y: _XPOrFloat[T2], z: _XPOrFloat[T3], p: _XPOrFloat[T4], /, out: None = None
    ) -> T1 | T2 | T3 | T4: ...
    @overload
    def __call__[ST: _Inexact](
        self,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        y: op.Just[ST] | _JustND[ST] | _ToFloat32,
        z: op.Just[ST] | _JustND[ST] | _ToFloat32,
        p: _JustND[ST],
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Inexact](
        self,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        y: op.Just[ST] | _JustND[ST] | _ToFloat32,
        z: _JustND[ST],
        p: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Inexact](
        self,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        y: _JustND[ST],
        z: op.Just[ST] | _JustND[ST] | _ToFloat32,
        p: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: _Inexact](
        self,
        x: _JustND[ST],
        y: op.Just[ST] | _JustND[ST] | _ToFloat32,
        z: op.Just[ST] | _JustND[ST] | _ToFloat32,
        p: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> onp.ArrayND[ST]: ...
    @overload
    def __call__(
        self,
        x: _AsFloat64ND,
        y: _ToFloat64OrND,
        z: _ToFloat64OrND,
        p: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        x: _ToFloat64OrND,
        y: _AsFloat64ND,
        z: _ToFloat64OrND,
        p: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        x: _ToFloat64OrND,
        y: _ToFloat64OrND,
        z: _AsFloat64ND,
        p: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__(
        self,
        x: _ToFloat64OrND,
        y: _ToFloat64OrND,
        z: _ToFloat64OrND,
        p: _AsFloat64ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> _Float64ND: ...
    @overload
    def __call__[ST: _Inexact_D](
        self,
        x: op.Just[ST] | _ToFloat32,
        y: op.Just[ST] | _ToFloat32,
        z: op.Just[ST] | _ToFloat32,
        p: ST,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Inexact_D](
        self,
        x: op.Just[ST] | _ToFloat32,
        y: op.Just[ST] | _ToFloat32,
        z: ST,
        p: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Inexact_D](
        self,
        x: op.Just[ST] | _ToFloat32,
        y: ST,
        z: op.Just[ST] | _ToFloat32,
        p: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__[ST: _Inexact_D](
        self,
        x: ST,
        y: op.Just[ST] | _ToFloat32,
        z: op.Just[ST] | _ToFloat32,
        p: op.Just[ST] | _ToFloat32,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_KwBase],
    ) -> ST: ...
    @overload
    def __call__(
        self,
        x: onp.ToFloat64,
        y: onp.ToFloat64,
        z: onp.ToFloat64,
        p: onp.ToFloat64,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> np.float64 | Any: ...
    @overload
    def __call__(
        self,
        x: _ToComplex128,
        y: _ToComplex128,
        z: _ToComplex128,
        p: _ToComplex128,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> np.complex128 | Any: ...
    @overload
    def __call__(
        self,
        x: _ToFloat64OrND,
        y: _ToFloat64OrND,
        z: _ToFloat64OrND,
        p: onp.ToFloat64_ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        x: _ToFloat64OrND,
        y: _ToFloat64OrND,
        z: onp.ToFloat64_ND,
        p: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        x: _ToFloat64OrND,
        y: onp.ToFloat64_ND,
        z: _ToFloat64OrND,
        p: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        x: onp.ToFloat64_ND,
        y: _ToFloat64OrND,
        z: _ToFloat64OrND,
        p: _ToFloat64OrND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _FloatND: ...
    @overload
    def __call__(
        self,
        x: _ToComplex128_D,
        y: _ToComplex128_D,
        z: _ToComplex128_D,
        p: _ToComplex128ND,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        x: _ToComplex128_D,
        y: _ToComplex128_D,
        z: _ToComplex128ND,
        p: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        x: _ToComplex128_D,
        y: _ToComplex128ND,
        z: _ToComplex128_D,
        p: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _ComplexND: ...
    @overload
    def __call__(
        self,
        x: _ToComplex128ND,
        y: _ToComplex128_D,
        z: _ToComplex128_D,
        p: _ToComplex128_D,
        /,
        out: _Out1[None] = None,
        **kw: Unpack[_Kw41fc4],
    ) -> _ComplexND: ...
    @overload
    def __call__[OutT: _OutArray](
        self,
        x: _ToComplex128_D,
        y: _ToComplex128_D,
        z: _ToComplex128_D,
        p: _ToComplex128_D,
        /,
        out: _Out1[OutT],
        **kw: Unpack[_Kw41fc4],
    ) -> OutT: ...

@final
@type_check_only
class _UFunc42f[NameT: LiteralString](_UFunc42[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["ffff->ff", "dddd->dd"]]: ...
    #
    @overload
    def __call__(
        self, m: _ToSubFloat64, n: _ToSubFloat64, c: _ToSubFloat64, x: _ToSubFloat64, /, out: _None2 = ..., **kw: Unpack[_KwBase]
    ) -> _Tuple2[np.float64]: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, m: _XPOrFloat[T1], n: _XPOrFloat[T2], c: _XPOrFloat[T3], x: _XPOrFloat[T4], /
    ) -> _Tuple2[T1 | T2 | T3 | T4]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: _JustND[ST],
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        c: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        n: _JustND[ST],
        c: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        c: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        c: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__(
        self,
        m: _AsFloat64ND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _AsFloat64ND,
        c: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _AsFloat64ND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        x: _AsFloat64ND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: ST,
        n: op.Just[ST] | _ToFloat32,
        c: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: op.Just[ST] | _ToFloat32,
        n: ST,
        c: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: op.Just[ST] | _ToFloat32,
        n: op.Just[ST] | _ToFloat32,
        c: ST,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: op.Just[ST] | _ToFloat32,
        n: op.Just[ST] | _ToFloat32,
        c: op.Just[ST] | _ToFloat32,
        x: ST,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__(
        self, m: onp.ToFloat64, n: onp.ToFloat64, c: onp.ToFloat64, x: onp.ToFloat64, /, out: _None2 = ..., **kw: Unpack[_Kw42f]
    ) -> _Tuple2[np.float64 | Any]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        x: onp.ToFloat64_ND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw42f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: onp.ToFloat64_ND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw42f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: onp.ToFloat64_ND,
        c: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw42f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self,
        m: onp.ToFloat64_ND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw42f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: tuple[OutT1, OutT2],
        **kw: Unpack[_Kw42f],
    ) -> tuple[OutT1, OutT2]: ...

@final
@type_check_only
class _UFunc52f[NameT: LiteralString](_UFunc52[NameT]):
    @property
    @override
    def ntypes(self, /) -> L[2]: ...
    @property
    @override
    def types(self, /) -> list[L["fffff->ff", "ddddd->dd"]]: ...
    #
    @overload
    def __call__(
        self,
        m: _ToSubFloat64,
        n: _ToSubFloat64,
        c: _ToSubFloat64,
        cv: _ToSubFloat64,
        x: _ToSubFloat64,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[np.float64]: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray, T5: XPArray](
        self, m: _XPOrFloat[T1], n: _XPOrFloat[T2], c: _XPOrFloat[T3], cv: _XPOrFloat[T4], x: _XPOrFloat[T5], /
    ) -> _Tuple2[T1 | T2 | T3 | T4 | T5]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: _JustND[ST],
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        c: op.Just[ST] | _JustND[ST] | _ToFloat32,
        cv: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        n: _JustND[ST],
        c: op.Just[ST] | _JustND[ST] | _ToFloat32,
        cv: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        c: _JustND[ST],
        cv: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        c: op.Just[ST] | _JustND[ST] | _ToFloat32,
        cv: _JustND[ST],
        x: op.Just[ST] | _JustND[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__[ST: _Float](
        self,
        m: op.Just[ST] | _JustND[ST] | _ToFloat32,
        n: op.Just[ST] | _JustND[ST] | _ToFloat32,
        c: op.Just[ST] | _JustND[ST] | _ToFloat32,
        cv: op.Just[ST] | _JustND[ST] | _ToFloat32,
        x: _JustND[ST],
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[onp.ArrayND[ST]]: ...
    @overload
    def __call__(
        self,
        m: _AsFloat64ND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        cv: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _AsFloat64ND,
        c: _ToFloat64OrND,
        cv: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _AsFloat64ND,
        cv: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        cv: _AsFloat64ND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        cv: _ToFloat64OrND,
        x: _AsFloat64ND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[_Float64ND]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: ST,
        n: op.Just[ST] | _ToFloat32,
        c: op.Just[ST] | _ToFloat32,
        cv: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: op.Just[ST] | _ToFloat32,
        n: ST,
        c: op.Just[ST] | _ToFloat32,
        cv: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: op.Just[ST] | _ToFloat32,
        n: op.Just[ST] | _ToFloat32,
        c: ST,
        cv: op.Just[ST] | _ToFloat32,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: op.Just[ST] | _ToFloat32,
        n: op.Just[ST] | _ToFloat32,
        c: op.Just[ST] | _ToFloat32,
        cv: ST,
        x: op.Just[ST] | _ToFloat32,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__[ST: _Float_D](
        self,
        m: op.Just[ST] | _ToFloat32,
        n: op.Just[ST] | _ToFloat32,
        c: op.Just[ST] | _ToFloat32,
        cv: op.Just[ST] | _ToFloat32,
        x: ST,
        /,
        out: _None2 = ...,
        **kw: Unpack[_KwBase],
    ) -> _Tuple2[ST]: ...
    @overload
    def __call__(
        self,
        m: onp.ToFloat64,
        n: onp.ToFloat64,
        c: onp.ToFloat64,
        cv: onp.ToFloat64,
        x: onp.ToFloat64,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw52f],
    ) -> _Tuple2[np.float64 | Any]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        cv: _ToFloat64OrND,
        x: onp.ToFloat64_ND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw52f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        cv: onp.ToFloat64_ND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw52f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: onp.ToFloat64_ND,
        cv: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw52f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self,
        m: _ToFloat64OrND,
        n: onp.ToFloat64_ND,
        c: _ToFloat64OrND,
        cv: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw52f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__(
        self,
        m: onp.ToFloat64_ND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        cv: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: _None2 = ...,
        **kw: Unpack[_Kw52f],
    ) -> _Tuple2[_FloatND]: ...
    @overload
    def __call__[OutT1: _OutArray, OutT2: _OutArray](
        self,
        m: _ToFloat64OrND,
        n: _ToFloat64OrND,
        c: _ToFloat64OrND,
        cv: _ToFloat64OrND,
        x: _ToFloat64OrND,
        /,
        out: tuple[OutT1, OutT2],
        **kw: Unpack[_Kw52f],
    ) -> tuple[OutT1, OutT2]: ...

###

type _ErrOption = L["ignore", "warn", "raise"]

@type_check_only
class _ErrDict(TypedDict, closed=True):
    singular: _ErrOption
    underflow: _ErrOption
    overflow: _ErrOption
    slow: _ErrOption
    loss: _ErrOption
    no_result: _ErrOption
    domain: _ErrOption
    arg: _ErrOption
    other: _ErrOption
    memory: _ErrOption

@type_check_only
class _ErrKwargs(TypedDict, total=False):
    all: _ErrOption
    singular: _ErrOption
    underflow: _ErrOption
    overflow: _ErrOption
    slow: _ErrOption
    loss: _ErrOption
    no_result: _ErrOption
    domain: _ErrOption
    arg: _ErrOption
    other: _ErrOption
    memory: _ErrOption

###

def geterr() -> _ErrDict: ...
def seterr(**kwargs: Unpack[_ErrKwargs]) -> _ErrDict: ...

class errstate(ExitMixin):
    def __init__(self, /, **kwargs: Unpack[_ErrKwargs]) -> None: ...
    def __enter__(self, /) -> None: ...

###

# l->l
_sf_error_test_function: np.ufunc  # undocumented

# f->f; d->d
_cosine_cdf: _UFunc11f[L["_cosine_cdf"]] = ...  # undocumented
_cosine_invcdf: _UFunc11f[L["_cosine_invcdf"]] = ...  # undocumented
_kolmogc: _UFunc11f[L["_kolmogc"]] = ...  # undocumented
_kolmogci: _UFunc11f[L["_kolmogci"]] = ...  # undocumented
_kolmogp: _UFunc11f[L["_kolmogp"]] = ...  # undocumented
_lgam1p: _UFunc11f[L["_lgam1p"]] = ...  # undocumented
_log1pmx: _UFunc11f[L["_log1pmx"]] = ...  # undocumented
_scaled_exp1: _UFunc11f[L["_scaled_exp1"]] = ...  # undocumented
round: _UFunc11f[L["round"]] = ...
cbrt: _UFunc11f[L["cbrt"]] = ...
cosm1: _UFunc11f[L["cosm1"]] = ...
exp2: _UFunc11f[L["exp2"]] = ...
exp10: _UFunc11f[L["exp10"]] = ...
exprel: _UFunc11f[L["exprel"]] = ...
gammaln: _UFunc11f[L["gammaln"]] = ...
gammasgn: _UFunc11f[L["gammasgn"]] = ...
cosdg: _UFunc11f[L["cosdg"]] = ...
cotdg: _UFunc11f[L["cotdg"]] = ...
sindg: _UFunc11f[L["sindg"]] = ...
tandg: _UFunc11f[L["tandg"]] = ...
ellipe: _UFunc11f[L["ellipe"]] = ...
ellipk: _UFunc11f[L["ellipk"]] = ...
ellipkm1: _UFunc11f[L["ellipkm1"]] = ...
entr: _UFunc11f[L["entr"]] = ...
erfinv: _UFunc11f[L["erfinv"]] = ...
erfcinv: _UFunc11f[L["erfcinv"]] = ...
digammainv: _UFunc11f[L["digammainv"]] = ...
i0: _UFunc11f[L["i0"]] = ...
i0e: _UFunc11f[L["i0e"]] = ...
i1: _UFunc11f[L["i1"]] = ...
i1e: _UFunc11f[L["i1e"]] = ...
j0: _UFunc11f[L["j0"]] = ...
j1: _UFunc11f[L["j1"]] = ...
y0: _UFunc11f[L["y0"]] = ...
y1: _UFunc11f[L["y1"]] = ...
k0: _UFunc11f[L["k0"]] = ...
k0e: _UFunc11f[L["k0e"]] = ...
k1: _UFunc11f[L["k1"]] = ...
bei: _UFunc11f[L["bei"]] = ...
beip: _UFunc11f[L["beip"]] = ...
ber: _UFunc11f[L["ber"]] = ...
berp: _UFunc11f[L["berp"]] = ...
k1e: _UFunc11f[L["k1e"]] = ...
kei: _UFunc11f[L["kei"]] = ...
keip: _UFunc11f[L["keip"]] = ...
ker: _UFunc11f[L["ker"]] = ...
kerp: _UFunc11f[L["kerp"]] = ...
itstruve0: _UFunc11f[L["itstruve0"]] = ...
it2struve0: _UFunc11f[L["it2struve0"]] = ...
itmodstruve0: _UFunc11f[L["itmodstruve0"]] = ...
kolmogi: _UFunc11f[L["kolmogi"]] = ...
kolmogorov: _UFunc11f[L["kolmogorov"]] = ...
ndtri: _UFunc11f[L["ndtri"]] = ...
ndtri_exp: _UFunc11f[L["ndtri_exp"]] = ...
zetac: _UFunc11f[L["zetac"]] = ...

# d->d; f->f; g->g
logit: _UFunc11dfg[L["logit"]] = ...

# f->f; d->d; g->g
expit: _UFunc11g[L["expit"]] = ...
log_expit: _UFunc11g[L["log_expit"]] = ...

# F->F; D->D
wofz: _UFunc11c[L["wofz"]] = ...

# f->f; d->d; F->F; D->D
_cospi: _UFunc11fc[L["_cospi"]] = ...  # undocumented
_sinpi: _UFunc11fc[L["_sinpi"]] = ...  # undocumented
_riemann_zeta: _UFunc11fc[L["_riemann_zeta"]] = ...  # undocumented
dawsn: _UFunc11fc[L["dawsn"]] = ...
erf: _UFunc11fc[L["erf"]] = ...
erfi: _UFunc11fc[L["erfi"]] = ...
erfc: _UFunc11fc[L["erfc"]] = ...
erfcx: _UFunc11fc[L["erfcx"]] = ...
exp1: _UFunc11fc[L["exp1"]] = ...
expi: _UFunc11fc[L["expi"]] = ...
gamma: _UFunc11fc[L["gamma"]] = ...
rgamma: _UFunc11fc[L["rgamma"]] = ...
loggamma: _UFunc11fc[L["loggamma"]] = ...
expm1: _UFunc11fc[L["expm1"]] = ...
log1p: _UFunc11fc[L["log1p"]] = ...
ndtr: _UFunc11fc[L["ndtr"]] = ...
log_ndtr: _UFunc11fc[L["log_ndtr"]] = ...
psi: _UFunc11fc[L["psi"]] = ...
spence: _UFunc11fc[L["spence"]] = ...
wrightomega: _UFunc11fc[L["wrightomega"]] = ...

# f->ff; d->dd
iti0k0: _UFunc12f[L["iti0k0"]] = ...
itj0y0: _UFunc12f[L["itj0y0"]] = ...
it2i0k0: _UFunc12f[L["it2i0k0"]] = ...
it2j0y0: _UFunc12f[L["it2j0y0"]] = ...

# f->ff; d->dd; f->FF; D->DD
sici: _UFunc12fc[L["sici"]] = ...
shichi: _UFunc12fc[L["shichi"]] = ...
fresnel: _UFunc12fc[L["fresnel"]] = ...

# f->FF; d->DD
modfresnelm: _UFunc12c[L["modfresnelm"]] = ...
modfresnelp: _UFunc12c[L["modfresnelp"]] = ...

# f->ffff; d->dddd
itairy: _UFunc14f[L["itairy"]] = ...

# f->ffff; d->dddd; F->FFFF; D->DDDD
airy: _UFunc14fc[L["airy"]] = ...
airye: _UFunc14fc[L["airye"]] = ...

# f->FFFF; d->DDDD
kelvin: _UFunc14c[L["kelvin"]] = ...

# ld->d
eval_hermite: _UFunc21ld[L["eval_hermite"]] = ...
eval_hermitenorm: _UFunc21ld[L["eval_hermitenorm"]] = ...

# ff->f; (l|d)d->d
_igam_fac: _UFunc21f[L["_igam_fac"]] = ...  # undocumented
_iv_ratio: _UFunc21f[L["_iv_ratio"]] = ...  # undocumented
_iv_ratio_c: _UFunc21f[L["_iv_ratio_c"]] = ...  # undocumented
_nbinom_mean: _UFunc21f[L["_nbinom_mean"]] = ...  # undocumented
_nbinom_variance: _UFunc21f[L["_nbinom_variance"]] = ...  # undocumented
_nbinom_skewness: _UFunc21f[L["_nbinom_skewness"]] = ...  # undocumented
_nbinom_kurtosis_excess: _UFunc21f[L["_nbinom_kurtosis_excess"]] = ...  # undocumented
_nct_mean: _UFunc21f[L["_nct_mean"]] = ...  # undocumented
_nct_variance: _UFunc21f[L["_nct_variance"]] = ...  # undocumented
_nct_skewness: _UFunc21f[L["_nct_skewness"]] = ...  # undocumented
_nct_kurtosis_excess: _UFunc21f[L["_nct_kurtosis_excess"]] = ...  # undocumented
_stirling2_inexact: _UFunc21f[L["_stirling2_inexact"]] = ...  # undocumented
powm1: _UFunc21f[L["powm1"]] = ...
binom: _UFunc21f[L["binom"]] = ...
beta: _UFunc21f[L["beta"]] = ...
betaln: _UFunc21f[L["betaln"]] = ...
gammainc: _UFunc21f[L["gammainc"]] = ...
gammaincinv: _UFunc21f[L["gammaincinv"]] = ...
gammaincc: _UFunc21f[L["gammaincc"]] = ...
gammainccinv: _UFunc21f[L["gammainccinv"]] = ...
log_gammainc: _UFunc21f[L["log_gammainc"]] = ...
log_gammaincc: _UFunc21f[L["log_gammaincc"]] = ...
poch: _UFunc21f[L["poch"]] = ...
boxcox: _UFunc21f[L["boxcox"]] = ...
inv_boxcox: _UFunc21f[L["inv_boxcox"]] = ...
boxcox1p: _UFunc21f[L["boxcox1p"]] = ...
inv_boxcox1p: _UFunc21f[L["inv_boxcox1p"]] = ...
expn: _UFunc21ldf[L["expn"]] = ...
ellipeinc: _UFunc21f[L["ellipeinc"]] = ...
ellipkinc: _UFunc21f[L["ellipkinc"]] = ...
agm: _UFunc21f[L["agm"]] = ...
huber: _UFunc21f[L["huber"]] = ...
pseudo_huber: _UFunc21f[L["pseudo_huber"]] = ...
mathieu_a: _UFunc21f[L["mathieu_a"]] = ...
mathieu_b: _UFunc21f[L["mathieu_b"]] = ...
struve: _UFunc21f[L["struve"]] = ...
modstruve: _UFunc21f[L["modstruve"]] = ...
owens_t: _UFunc21f[L["owens_t"]] = ...
kl_div: _UFunc21f[L["kl_div"]] = ...
rel_entr: _UFunc21f[L["rel_entr"]] = ...
_smirnovc: _UFunc21ldf[L["_smirnovc"]] = ...
_smirnovci: _UFunc21ldf[L["_smirnovci"]] = ...
_smirnovp: _UFunc21ldf[L["_smirnovp"]] = ...
smirnov: _UFunc21ldf[L["smirnov"]] = ...
smirnovi: _UFunc21ldf[L["smirnovi"]] = ...
tklmbda: _UFunc21f[L["tklmbda"]] = ...
kn: _UFunc21ldf[L["kn"]] = ...
yn: _UFunc21ldf[L["yn"]] = ...
chdtr: _UFunc21f[L["chdtr"]] = ...
chdtrc: _UFunc21f[L["chdtrc"]] = ...
chdtri: _UFunc21f[L["chdtri"]] = ...
chdtriv: _UFunc21f[L["chdtriv"]] = ...
pdtr: _UFunc21f[L["pdtr"]] = ...
pdtrc: _UFunc21f[L["pdtrc"]] = ...
pdtri: _UFunc21ldf[L["pdtri"]] = ...
pdtrik: _UFunc21f[L["pdtrik"]] = ...
stdtr: _UFunc21f[L["stdtr"]] = ...
stdtridf: _UFunc21f[L["stdtridf"]] = ...
stdtrit: _UFunc21f[L["stdtrit"]] = ...

# fF->F; dD->D
hankel1: _UFunc21c1[L["hankel1"]] = ...
hankel2: _UFunc21c1[L["hankel2"]] = ...
hankel1e: _UFunc21c1[L["hankel1e"]] = ...
hankel2e: _UFunc21c1[L["hankel2e"]] = ...

# ff->f; (l|d)d->d; fF->F; dD->D
eval_chebyc: _UFunc21ldfc1[L["eval_chebyc"]] = ...
eval_chebys: _UFunc21ldfc1[L["eval_chebys"]] = ...
eval_chebyt: _UFunc21ldfc1[L["eval_chebyt"]] = ...
eval_sh_chebyt: _UFunc21ldfc1[L["eval_sh_chebyt"]] = ...
eval_chebyu: _UFunc21ldfc1[L["eval_chebyu"]] = ...
eval_sh_chebyu: _UFunc21ldfc1[L["eval_sh_chebyu"]] = ...
eval_legendre: _UFunc21ldfc1[L["eval_legendre"]] = ...
eval_sh_legendre: _UFunc21ldfc1[L["eval_sh_legendre"]] = ...
eval_laguerre: _UFunc21ldfc1[L["eval_laguerre"]] = ...
hyp0f1: _UFunc21fc1[L["hyp0f1"]] = ...
jn: _UFunc21fc1[L["jv"]] = ...
iv: _UFunc21fc1[L["iv"]] = ...
jv: _UFunc21fc1[L["jv"]] = ...
kv: _UFunc21fc1[L["kv"]] = ...
yv: _UFunc21fc1[L["yv"]] = ...
ive: _UFunc21fc1[L["ive"]] = ...
jve: _UFunc21fc1[L["jve"]] = ...
kve: _UFunc21fc1[L["kve"]] = ...
yve: _UFunc21fc1[L["yve"]] = ...

# lf->f; ld->d; lF->F; lD->D
_spherical_in: np.ufunc = ...  # undocumented
_spherical_in_d: np.ufunc = ...  # undocumented
_spherical_jn: np.ufunc = ...  # undocumented
_spherical_jn_d: np.ufunc = ...  # undocumented
_spherical_kn: np.ufunc = ...  # undocumented
_spherical_kn_d: np.ufunc = ...  # undocumented
_spherical_yn: np.ufunc = ...  # undocumented
_spherical_yn_d: np.ufunc = ...  # undocumented

# ff->f; dd->d; FF->F; DD->D
xlogy: _UFunc21fc2[L["xlogy"]] = ...
xlog1py: _UFunc21fc2[L["xlog1py"]] = ...
elliprc: _UFunc21fc2[L["elliprc"]] = ...

# ff->f; dd->d; Ff->F; Dd->D
_zeta: np.ufunc = ...

# ff->ff; dd->dd
pbdv: _UFunc22f[L["pbdv"]] = ...
pbvv: _UFunc22f[L["pbvv"]] = ...
pbwa: _UFunc22f[L["pbwa"]] = ...

# ff->ffff; dd->dddd
ellipj: _UFunc24f[L["ellipj"]] = ...

# fff->f; (ll|dl|dd)d->d
_beta_pdf: _UFunc31f[L["_beta_pdf"]] = ...  # undocumented
_binom_pmf: _UFunc31f[L["_binom_pmf"]] = ...  # undocumented
_binom_cdf: _UFunc31f[L["_binom_cdf"]] = ...  # undocumented
_binom_ppf: _UFunc31f[L["_binom_ppf"]] = ...  # undocumented
_binom_sf: _UFunc31f[L["_binom_sf"]] = ...  # undocumented
_binom_isf: _UFunc31f[L["_binom_isf"]] = ...  # undocumented
_cauchy_ppf: _UFunc31f[L["_cauchy_ppf"]] = ...  # undocumented
_cauchy_isf: _UFunc31f[L["_cauchy_isf"]] = ...  # undocumented
_hypergeom_mean: _UFunc31f[L["_hypergeom_mean"]] = ...  # undocumented
_hypergeom_variance: _UFunc31f[L["_hypergeom_variance"]] = ...  # undocumented
_hypergeom_skewness: _UFunc31f[L["_hypergeom_skewness"]] = ...  # undocumented
_invgauss_ppf: _UFunc31f[L["_invgauss_ppf"]] = ...  # undocumented
_invgauss_isf: _UFunc31f[L["_invgauss_isf"]] = ...  # undocumented
_landau_pdf: _UFunc31f[L["_landau_pdf"]] = ...  # undocumented
_landau_cdf: _UFunc31f[L["_landau_cdf"]] = ...  # undocumented
_landau_ppf: _UFunc31f[L["_landau_ppf"]] = ...  # undocumented
_landau_sf: _UFunc31f[L["_landau_sf"]] = ...  # undocumented
_landau_isf: _UFunc31f[L["_landau_isf"]] = ...  # undocumented
_nbinom_cdf: _UFunc31f[L["_nbinom_cdf"]] = ...  # undocumented
_nbinom_isf: _UFunc31f[L["_nbinom_isf"]] = ...  # undocumented
_nbinom_pmf: _UFunc31f[L["_nbinom_pmf"]] = ...  # undocumented
_nbinom_ppf: _UFunc31f[L["_nbinom_ppf"]] = ...  # undocumented
_nbinom_sf: _UFunc31f[L["_nbinom_sf"]] = ...  # undocumented
_ncf_mean: _UFunc31f[L["_ncf_mean"]] = ...  # undocumented
_ncf_variance: _UFunc31f[L["_ncf_variance"]] = ...  # undocumented
_ncf_skewness: _UFunc31f[L["_ncf_skewness"]] = ...  # undocumented
_ncf_kurtosis_excess: _UFunc31f[L["_ncf_kurtosis_excess"]] = ...  # undocumented
_nct_sf: _UFunc31f[L["_nct_sf"]] = ...  # undocumented
_nct_isf: _UFunc31f[L["_nct_isf"]] = ...  # undocumented
_ncx2_pdf: _UFunc31f[L["_ncx2_pdf"]] = ...  # undocumented
_ncx2_sf: _UFunc31f[L["_ncx2_sf"]] = ...  # undocumented
_ncx2_isf: _UFunc31f[L["_ncx2_isf"]] = ...  # undocumented
radian: _UFunc31f[L["radian"]] = ...
lpmv: _UFunc31f[L["lpmv"]] = ...
hyperu: _UFunc31f[L["hyperu"]] = ...
besselpoly: _UFunc31f[L["besselpoly"]] = ...
obl_cv: _UFunc31f[L["obl_cv"]] = ...
pro_cv: _UFunc31f[L["pro_cv"]] = ...
wright_bessel: _UFunc31f[L["wright_bessel"]] = ...
log_wright_bessel: _UFunc31f[L["log_wright_bessel"]] = ...
voigt_profile: _UFunc31f[L["voigt_profile"]] = ...
bdtr: _UFunc31f[L["bdtr"]] = ...
bdtrc: _UFunc31f[L["bdtrc"]] = ...
bdtri: _UFunc31f[L["bdtri"]] = ...
bdtrik: _UFunc31f[L["bdtrik"]] = ...
bdtrin: _UFunc31f[L["bdtrin"]] = ...
betainc: _UFunc31f[L["betainc"]] = ...
betaincc: _UFunc31f[L["betaincc"]] = ...
betainccinv: _UFunc31f[L["betainccinv"]] = ...
betaincinv: _UFunc31f[L["betaincinv"]] = ...
btdtria: _UFunc31f[L["btdtria"]] = ...
btdtrib: _UFunc31f[L["btdtrib"]] = ...
chndtr: _UFunc31f[L["chndtr"]] = ...
chndtridf: _UFunc31f[L["chndtridf"]] = ...
chndtrinc: _UFunc31f[L["chndtrinc"]] = ...
chndtrix: _UFunc31f[L["chndtrix"]] = ...
fdtr: _UFunc31f[L["fdtr"]] = ...
fdtrc: _UFunc31f[L["fdtrc"]] = ...
fdtri: _UFunc31f[L["fdtri"]] = ...
fdtridfd: _UFunc31f[L["fdtridfd"]] = ...
gdtr: _UFunc31f[L["gdtr"]] = ...
gdtrc: _UFunc31f[L["gdtrc"]] = ...
gdtria: _UFunc31f[L["gdtria"]] = ...
gdtrib: _UFunc31f[L["gdtrib"]] = ...
gdtrix: _UFunc31f[L["gdtrix"]] = ...
nbdtr: _UFunc31ldf[L["nbdtr"]] = ...
nbdtrc: _UFunc31ldf[L["nbdtrc"]] = ...
nbdtri: _UFunc31ldf[L["nbdtri"]] = ...
nbdtrik: _UFunc31f[L["nbdtrik"]] = ...
nbdtrin: _UFunc31f[L["nbdtrin"]] = ...
nctdtr: _UFunc31f[L["nctdtr"]] = ...
nctdtridf: _UFunc31f[L["nctdtridf"]] = ...
nctdtrinc: _UFunc31f[L["nctdtrinc"]] = ...
nctdtrit: _UFunc31f[L["nctdtrit"]] = ...
nrdtrimn: _UFunc31f[L["nrdtrimn"]] = ...
nrdtrisd: _UFunc31f[L["nrdtrisd"]] = ...

# fff->f; (l|d)dd->d; ffF->F; ddD->D
eval_gegenbauer: _UFunc31ldfc1[L["eval_gegenbauer"]] = ...
eval_genlaguerre: _UFunc31ldfc1[L["eval_genlaguerre"]] = ...
hyp1f1: _UFunc31fc1[L["hyp1f1"]] = ...

# fff->f; ddd->d; FFF->F; DDD->D
elliprd: _UFunc31fc3[L["elliprd"]] = ...
elliprf: _UFunc31fc3[L["elliprf"]] = ...
elliprg: _UFunc31fc3[L["elliprg"]] = ...

# Flf->F; Dld->D
_lambertw: np.ufunc = ...

# fff->ff; ddd->dd
mathieu_modcem1: _UFunc32f[L["mathieu_modcem1"]] = ...
mathieu_modcem2: _UFunc32f[L["mathieu_modcem2"]] = ...
mathieu_modsem1: _UFunc32f[L["mathieu_modsem1"]] = ...
mathieu_modsem2: _UFunc32f[L["mathieu_modsem2"]] = ...

# ffff->f; dddd->d
_hypergeom_pmf: _UFunc41f[L["_hypergeom_pmf"]] = ...  # undocumented
_hypergeom_cdf: _UFunc41f[L["_hypergeom_cdf"]] = ...  # undocumented
_hypergeom_sf: _UFunc41f[L["_hypergeom_sf"]] = ...  # undocumented
_ncf_pdf: _UFunc41f[L["_ncf_pdf"]] = ...  # undocumented
_ncf_sf: _UFunc41f[L["_ncf_sf"]] = ...  # undocumented
_ncf_isf: _UFunc41f[L["_ncf_isf"]] = ...  # undocumented
_skewnorm_cdf: _UFunc41f[L["_skewnorm_cdf"]] = ...  # undocumented
_skewnorm_ppf: _UFunc41f[L["_skewnorm_ppf"]] = ...  # undocumented
_skewnorm_isf: _UFunc41f[L["_skewnorm_isf"]] = ...  # undocumented
ncfdtr: _UFunc41f[L["ncfdtr"]] = ...
ncfdtri: _UFunc41f[L["ncfdtri"]] = ...
ncfdtridfd: _UFunc41f[L["ncfdtridfd"]] = ...
ncfdtridfn: _UFunc41f[L["ncfdtridfn"]] = ...
ncfdtrinc: _UFunc41f[L["ncfdtrinc"]] = ...

# ffff->f; (l|d)ddd->d; fffF->F; dddD->D
eval_jacobi: _UFunc41ldfc1[L["eval_jacobi"]] = ...
eval_sh_jacobi: _UFunc41ldfc1[L["eval_sh_jacobi"]] = ...
hyp2f1: _UFunc41fc1[L["hyp2f1"]] = ...

# ffff->f; dddd->d; FFFF->F; DDDD->D
elliprj: _UFunc41fc4[L["elliprj"]] = ...

# ffff->ff; dddd->dd
obl_ang1: _UFunc42f[L["obl_ang1"]] = ...
pro_ang1: _UFunc42f[L["pro_ang1"]] = ...
obl_rad1: _UFunc42f[L["obl_rad1"]] = ...
pro_rad1: _UFunc42f[L["pro_rad1"]] = ...
obl_rad2: _UFunc42f[L["obl_rad2"]] = ...
pro_rad2: _UFunc42f[L["pro_rad2"]] = ...

# fffff->ff; ddddd->dd
obl_ang1_cv: _UFunc52f[L["obl_ang1_cv"]] = ...
pro_ang1_cv: _UFunc52f[L["pro_ang1_cv"]] = ...
obl_rad1_cv: _UFunc52f[L["obl_rad1_cv"]] = ...
pro_rad1_cv: _UFunc52f[L["pro_rad1_cv"]] = ...
obl_rad2_cv: _UFunc52f[L["obl_rad2_cv"]] = ...
pro_rad2_cv: _UFunc52f[L["pro_rad2_cv"]] = ...

# fffffff->f; dd(ll|dd)ddd->d
_ellip_harm: np.ufunc = ...  # undocumented
