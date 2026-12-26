from typing import Any, Literal as L, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from optype.test import assert_subtype

import scipy.special as sp
from scipy.special._ufuncs import _UFunc

###

type _Float32ND = onp.ArrayND[np.float32]
type _Float64ND = onp.ArrayND[np.float64]
type _Complex64ND = onp.ArrayND[np.complex64]
type _Complex128ND = onp.ArrayND[np.complex128]
type _ErrOption = L["ignore", "warn", "raise"]

###

_b1: np.bool
_i1: np.int8
_i4: np.int32
_f: npc.floating
_f2: np.float16
_f4: np.float32
_f8: np.float64
_c8: np.complex64
_c16: np.complex128
_f_f8: float | np.float64
_c_c16: complex | np.complex128
_f8_c16: np.float64 | np.complex128

_any_nd: onp.ArrayND[Any]
_f_nd: onp.ArrayND[npc.floating]
_b1_nd: onp.ArrayND[np.bool]
_i1_nd: onp.ArrayND[np.uint8 | np.int8]
_i4_nd: onp.ArrayND[np.int32]
_f2_nd: onp.ArrayND[np.float16]
_f4_nd: _Float32ND
_f8_nd: _Float64ND
_c8_nd: _Complex64ND
_c16_nd: _Complex128ND
_f4_1d: onp.Array1D[np.float32]
_f8_1d: onp.Array1D[np.float64]
_c8_1d: onp.Array1D[np.complex64]
_c16_1d: onp.Array1D[np.complex128]
_f8_list: list[np.float64]

# NOTE: `[c]longdouble` can't be tested, because it's typed as `floating` on `numpy<2.2`

###

# _UFunc
assert_type(sp.cbrt.__name__, L["cbrt"])
assert_type(sp.cbrt.__qualname__, L["cbrt"])
assert_type(sp.cbrt.resolve_dtypes((np.dtype(np.float32), None), signature=(np.float32, None)), tuple[np.dtype[Any], ...])
assert_type(sp.geterr()["singular"], _ErrOption)
assert_type(sp.geterr()["underflow"], _ErrOption)
assert_type(sp.geterr()["memory"], _ErrOption)
assert_type(sp.seterr()["overflow"], _ErrOption)
assert_type(sp.seterr(all="ignore", singular="raise", underflow="raise", memory="raise")["singular"], _ErrOption)
assert_type(sp.errstate(all="ignore", singular="raise", memory="raise"), sp.errstate)

# _UFunc11
assert_type(sp.cbrt.nin, L[1])
assert_type(sp.cbrt.nout, L[1])
assert_type(sp.cbrt.nargs, L[2])
assert_type(sp.cbrt.ntypes, L[2])
assert_type(sp.cbrt.types, list[L["f->f", "d->d"]])

# _UFunc11f
assert_type(sp.cbrt(_b1), np.float32)
assert_type(sp.cbrt(_b1_nd), _Float32ND)
assert_type(sp.cbrt(_i1), np.float32)
assert_type(sp.cbrt(_i1_nd), _Float32ND)
assert_type(sp.cbrt(_i4), np.float64)
assert_type(sp.cbrt(_i4_nd), _Float64ND)
# NOTE: an abstract `npc.integer` has no known width, so its precision is checker-dependent (gradual `Any` parameter)
assert_type(sp.cbrt(_f2), np.float32)
assert_type(sp.cbrt(_f2_nd), _Float32ND)
assert_type(sp.cbrt(_f4), np.float32)
assert_type(sp.cbrt(_f4_nd), _Float32ND)
assert_type(sp.cbrt(_f8), np.float64)
assert_type(sp.cbrt(_f8_nd), _Float64ND)
# pyrefly: ignore [no-matching-overload]
sp.cbrt(_c16)  # type:ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
sp.cbrt(_c16_nd)  # type:ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(sp.cbrt(False), np.float32)
assert_type(sp.cbrt([False]), _Float32ND)
assert_type(sp.cbrt(0), np.float64)
assert_type(sp.cbrt([0]), _Float64ND)
assert_type(sp.cbrt(0.0), np.float64)
assert_type(sp.cbrt([0.0]), _Float64ND)
assert_type(sp.cbrt(_f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.cbrt(_f_f8), np.float64)
assert_type(sp.cbrt(_f8, dtype=None), np.float64 | Any)
assert_type(sp.cbrt(_f8_nd, where=_b1), _Float64ND)
assert_type(sp.cbrt(_f8_list), onp.ArrayND[np.float64 | Any])
# pyrefly: ignore [no-matching-overload]
sp.cbrt(0j)  # type:ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
sp.cbrt([0j])  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(sp.cbrt.nin, L[1])
assert_subtype[_Float64ND](sp.cbrt(_any_nd))
assert_type(sp.cbrt(_f_nd), onp.ArrayND[npc.floating])

# _UFunc11g
assert_type(sp.expit.ntypes, L[3])
assert_type(sp.expit.types, list[L["f->f", "d->d", "g->g"]])
assert_type(sp.expit(_b1), np.float32)
assert_type(sp.expit(_b1_nd), _Float32ND)
assert_type(sp.expit(_i1), np.float32)
assert_type(sp.expit(_i1_nd), _Float32ND)
assert_type(sp.expit(_i4), np.float64)
assert_type(sp.expit(_i4_nd), _Float64ND)
assert_type(sp.expit(_f2), np.float32)
assert_type(sp.expit(_f2_nd), _Float32ND)
assert_type(sp.expit(_f4), np.float32)
assert_type(sp.expit(_f4_nd), _Float32ND)
assert_type(sp.expit(_f8), np.float64)
assert_type(sp.expit(_f8_nd), _Float64ND)
assert_type(sp.expit(False), np.float32)
assert_type(sp.expit([False]), _Float32ND)
assert_type(sp.expit(0), np.float64)
assert_type(sp.expit([0]), _Float64ND)
assert_type(sp.expit(0.0), np.float64)
assert_type(sp.expit([0.0]), _Float64ND)
# pyrefly: ignore [no-matching-overload]
sp.expit(_c16)  # type:ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_subtype[_Float64ND](sp.expit(_any_nd))

# _UFunc11dfg: `d->d` comes first, so sub-f32 promotes to float64 instead of float32
assert_type(sp.logit.ntypes, L[3])
assert_type(sp.logit.types, list[L["d->d", "f->f", "g->g"]])
assert_type(sp.logit(_b1), np.float64)
assert_type(sp.logit(_b1_nd), _Float64ND)
assert_type(sp.logit(_i1), np.float64)
assert_type(sp.logit(_i1_nd), _Float64ND)
assert_type(sp.logit(_f2), np.float64)
assert_type(sp.logit(_f2_nd), _Float64ND)
assert_type(sp.logit(False), np.float64)
assert_type(sp.logit([False]), _Float64ND)
assert_type(sp.logit(_f4), np.float32)
assert_type(sp.logit(_f4_nd), _Float32ND)
assert_type(sp.logit(_f8), np.float64)
assert_type(sp.logit(_f8_nd), _Float64ND)
# pyrefly: ignore [no-matching-overload]
sp.logit(_c16)  # type:ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
sp.logit(_c16_nd)  # type:ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(sp.logit(0), np.float64)
assert_type(sp.logit([0]), _Float64ND)
assert_type(sp.logit(0.0), np.float64)
assert_type(sp.logit([0.0]), _Float64ND)
assert_type(sp.logit(_f_f8), np.float64)

# _UFunc11c - TODO: wofz
assert_type(sp.wofz(_f8), np.complex128)
assert_type(sp.wofz(1j), np.complex128)
assert_type(sp.wofz(_i4_nd), _Complex128ND)
assert_type(sp.wofz(_f8_nd), _Complex128ND)
assert_type(sp.wofz(_c16, dtype=np.complex64), np.complex128 | Any)
assert_type(sp.wofz(_c_c16), np.complex128)

# _UFunc11fc - TODO: erf
assert_type(sp.erf(_i4), np.float64)
assert_type(sp.erf(_i4_nd), _Float64ND)
assert_type(sp.erf(_f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.erf(_c16, dtype=np.complex64), np.complex128 | Any)
assert_type(sp.erf(_c_c16), np.complex128)
assert_type(sp.erf(_f8_nd, dtype=complex), onp.ArrayND[np.float64 | Any])

# _UFunc12 - TODO

# _UFunc12f
assert_type(sp.it2i0k0(1.0), tuple[np.float64, np.float64])
assert_type(sp.it2i0k0(_i4_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.it2i0k0(_f8, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any])

# _UFunc12c
assert_type(sp.modfresnelm(1.0), tuple[np.complex128, np.complex128])
assert_type(sp.modfresnelm(_i4_nd), tuple[_Complex128ND, _Complex128ND])
assert_type(sp.modfresnelm(_f8_nd), tuple[_Complex128ND, _Complex128ND])

# _UFunc12fc
assert_type(sp.fresnel(1.0), tuple[np.float64, np.float64])
assert_type(sp.fresnel(_i4_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.fresnel(_f8, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any])
assert_type(sp.fresnel(_f8, dtype=None), tuple[np.float64 | Any, np.float64 | Any])
assert_type(sp.sici(_f8_nd, (_f4_nd, _f8_nd)), tuple[_Float32ND, _Float64ND])

# _UFunc14 - TODO

# _UFunc14f
assert_type(sp.itairy(1.0), tuple[np.float64, np.float64, np.float64, np.float64])
assert_type(sp.itairy(_i4_nd), tuple[_Float64ND, _Float64ND, _Float64ND, _Float64ND])
assert_type(sp.itairy(_f8, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any, np.float64 | Any, np.float64 | Any])

# _UFunc14c
assert_type(sp.kelvin(1.0), tuple[np.complex128, np.complex128, np.complex128, np.complex128])
assert_type(sp.kelvin(_i4_nd), tuple[_Complex128ND, _Complex128ND, _Complex128ND, _Complex128ND])
assert_type(sp.kelvin(_f8_nd), tuple[_Complex128ND, _Complex128ND, _Complex128ND, _Complex128ND])

# _UFunc14fc
assert_type(sp.airy(1.0), tuple[np.float64, np.float64, np.float64, np.float64])
assert_type(sp.airy(_i4_nd), tuple[_Float64ND, _Float64ND, _Float64ND, _Float64ND])
assert_type(sp.airy(_f8, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any, np.float64 | Any, np.float64 | Any])
assert_type(
    sp.airy(_f8_nd, dtype=complex),
    tuple[
        onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any]
    ],
)

###

# _UFunc21f
assert_type(sp.beta(_f4, 2.0), np.float32)
assert_type(sp.beta(2.0, _f4), np.float32)
assert_type(sp.beta(1, _f4), np.float32)
assert_type(sp.beta(_f8, 2.0), np.float64)
assert_type(sp.beta(2.0, _f8), np.float64)
assert_type(sp.beta(1, 2.0), np.float64)
assert_type(sp.beta(_i4_nd, 2.0), _Float64ND)
assert_type(sp.beta(_i1_nd, _i4_nd), _Float64ND)
assert_type(sp.beta(_f8_nd, _f8), _Float64ND)
assert_type(sp.beta(_f8, _f8_nd), _Float64ND)
assert_type(sp.beta(_i4, _f4), np.float64)
assert_type(sp.beta(_f4, _i4), np.float64)
assert_type(sp.beta(_f8_nd, _i4), _Float64ND)
assert_type(sp.beta(_i4, _f8_nd), _Float64ND)
assert_type(sp.beta(2.0, _f8_1d), onp.Array1D[np.float64])
assert_type(sp.beta(_f4_1d, 5), onp.Array1D[np.float32])
assert_type(sp.beta(_f8_1d, _f8_nd), _Float64ND)
assert_type(sp.beta(_f8, 2.0, dtype=np.float32), np.float64 | Any)
assert_type(sp.beta(_f4_nd, _f8_nd), _Float64ND)

# _UFunc21ldf
assert_type(sp.yn.ntypes, L[3])
assert_type(sp.yn.types, list[L["ld->d", "ff->f", "dd->d"]])
assert_type(sp.yn(1, _f4), np.float64)
assert_type(sp.yn(True, _f4), np.float64)
assert_type(sp.yn(_i4, _f4), np.float64)
assert_type(sp.yn(_i1_nd, _f4), _Float64ND)
assert_type(sp.yn(1, _f4_nd), _Float64ND)
assert_type(sp.yn(2.0, _f4), np.float32)
assert_type(sp.yn(_f2, _f4), np.float32)
assert_type(sp.yn(_f4, 1), np.float32)
assert_type(sp.yn(1.0, 2.0), np.float64)
assert_type(sp.yn(_i4_nd, 2.0), _Float64ND)
assert_type(sp.yn(_i1_nd, _i4_nd), _Float64ND)
assert_type(sp.yn(_f8_nd, _f8), _Float64ND)
assert_type(sp.yn(_f8, _f8_nd), _Float64ND)
assert_type(sp.yn(_f8, 2.0, dtype=np.float32), np.float64 | Any)
assert_type(sp.yn(_f4_nd, _f8_nd), _Float64ND)
assert_type(sp.yn(_f4, _i4), np.float64 | Any)

# _UFunc21c1
assert_type(sp.hankel1(1, _f8), np.complex128)
assert_type(sp.hankel1(_f8, _c8), np.complex128)
assert_type(sp.hankel1(1, 2j), np.complex128)
assert_type(sp.hankel1(_i4_nd, _c8), _Complex128ND)
assert_type(sp.hankel1(1.0, _i4_nd), _Complex128ND)
assert_type(sp.hankel1(1.0, _f8_nd), _Complex128ND)
assert_type(sp.hankel1(_f8_nd, _c8), _Complex128ND)
assert_type(sp.hankel1(_i4, _c8), np.complex128)
assert_type(sp.hankel1(_i4, _c8_1d), onp.Array1D[np.complex128])
assert_type(sp.hankel1(_i4, _c16_1d), onp.Array1D[np.complex128])
assert_type(sp.hankel1(1.0, _c16, signature="fF->F"), np.complex128 | Any)

# _UFunc21ld
assert_type(sp.eval_hermite.ntypes, L[2])
assert_type(sp.eval_hermite.types, list[L["ld->d", "qd->d"]])

# _UFunc21fc1
assert_type(sp.jn.__name__, L["jv"])
assert_type(sp.jv(2.0, _f4), np.float32)
assert_type(sp.jv(_f4, 2.0), np.float32)
assert_type(sp.jv(2.0, _c8), np.complex64)
assert_type(sp.jv(2.0, _c16), np.complex128)
assert_type(sp.jv(_f8, _c16), np.complex128)
assert_type(sp.jv(_f8, _c8), np.complex128)
assert_type(sp.jv(_f8, 1j), np.complex128)
assert_type(sp.jv(1, 2.0), np.float64)
assert_type(sp.jv(_i4_nd, 2.0), _Float64ND)
assert_type(sp.jv(_i1_nd, _i4_nd), _Float64ND)
assert_type(sp.jv(_f8_nd, _f8), _Float64ND)
assert_type(sp.jv(_f8, _f8_nd), _Float64ND)
assert_type(sp.jv(_i4, _f4), np.float64)
assert_type(sp.jv(_f4, _i4), np.float64)
assert_type(sp.jv(_f8_nd, _i4), _Float64ND)
assert_type(sp.jv(_i4, _f8_nd), _Float64ND)
assert_type(sp.jv(_i4, _c8), np.complex128)
assert_type(sp.jv(_i4, _c8_1d), onp.Array1D[np.complex128])
assert_type(sp.jv(_i4, _c16_1d), onp.Array1D[np.complex128])
assert_type(sp.jv(0, _f8_1d), onp.Array1D[np.float64])
assert_type(sp.jv(_f4_1d, 2.0), onp.Array1D[np.float32])
assert_type(sp.jv(_f8_1d, _f8_nd), _Float64ND)
assert_type(sp.jv(2.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.jv(2.0, _c8, dtype=np.complex64), np.complex128 | Any)
assert_type(sp.jv(2.0, _c_c16), np.complex128)
assert_type(sp.jv(2.0, _f8_c16), np.float64 | np.complex128)
assert_type(sp.jv(_f8_nd, _c16_nd), onp.ArrayND[np.complex128 | Any])
assert_type(sp.jv(_f8_nd, _f4_nd), _Float64ND)

# _UFunc21ldfc1
assert_type(sp.eval_legendre.ntypes, L[7])
assert_type(sp.eval_legendre.types, list[L["id->d", "ld->d", "qd->d", "ff->f", "fF->F", "dd->d", "dD->D"]])
assert_type(sp.eval_legendre(1, _f4), np.float64)
assert_type(sp.eval_legendre(_i4_nd, _f4), _Float64ND)
assert_type(sp.eval_legendre(1, _f4_nd), _Float64ND)
assert_type(sp.eval_legendre(2.0, _f4), np.float32)
assert_type(sp.eval_legendre(_f4, _f4), np.float32)
assert_type(sp.eval_legendre(1, _c8), np.complex64)
assert_type(sp.eval_legendre(1, _c8_nd), _Complex64ND)
assert_type(sp.eval_legendre(_f8, _c16), np.complex128)
assert_type(sp.eval_legendre(_f8, _c8), np.complex128)
assert_type(sp.eval_legendre(1, 1j), np.complex128)
assert_type(sp.eval_legendre(1.0, 0.5), np.float64)
assert_type(sp.eval_legendre(_i4_nd, 0.5), _Float64ND)
assert_type(sp.eval_legendre(1.0, _i4_nd), _Float64ND)
assert_type(sp.eval_legendre(_f8_nd, _f8), _Float64ND)
assert_type(sp.eval_legendre(_f8, _f8_nd), _Float64ND)
assert_type(sp.eval_legendre(2.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.eval_legendre(_f8, _c16, signature="fF->F"), np.complex128 | Any)
assert_type(sp.eval_legendre(2.0, _c_c16), np.complex128)
assert_type(sp.eval_legendre(1, _f8, dtype=complex), np.float64 | Any)
assert_type(sp.eval_legendre(_f4_nd, _f8_nd), _Float64ND)
assert_type(sp.eval_legendre(_i4, _c8), np.complex128)

# _UFunc21fc2
assert_type(sp.xlogy(_f4_nd, 2.0), _Float32ND)
assert_type(sp.xlogy(_f8_nd, 2.0), _Float64ND)
assert_type(sp.xlogy(_f8, _f8), np.float64)
assert_type(sp.xlogy(_c16, _c16), np.complex128)
assert_type(sp.xlogy(_f8, _c16), np.complex128)
assert_type(sp.xlogy(_c16, _f8), np.complex128)
assert_type(sp.xlogy(1, 2.0), np.float64)
assert_type(sp.xlogy(_i4_nd, 2.0), _Float64ND)
assert_type(sp.xlogy(2.0, _i4_nd), _Float64ND)
assert_type(sp.xlogy(_f8_nd, _f4_nd), _Float64ND)
assert_type(sp.xlogy(_f8, _f8_nd), _Float64ND)
assert_type(sp.xlogy(_f8, 2.0, dtype=np.float32), np.float64 | Any)
assert_type(sp.xlogy(_c16, 2.0, dtype=np.complex64), np.complex128 | Any)
assert_type(sp.xlogy(_i4, _f4), np.float64 | Any)
assert_type(sp.xlogy(_i4, _c8), np.complex128)
assert_type(sp.xlogy(_i4, _f8_1d), onp.Array1D[np.float64])

# _UFunc22 - TODO

# _UFunc22f
assert_type(sp.pbdv(_f8, _f8), tuple[np.float64, np.float64])
assert_type(sp.pbdv(1, 2.0), tuple[np.float64, np.float64])
assert_type(sp.pbdv(_i4_nd, 2.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pbdv(2.0, _i4_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pbdv(_f8_nd, _f4_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pbdv(_f8, _f8_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pbdv(_f8, 2.0, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any])
assert_type(sp.pbdv(_i4, _f4), tuple[np.float64 | Any, np.float64 | Any])

# _UFunc24 - TODO

# _UFunc24f
assert_type(sp.ellipj(1.0, 0.5), tuple[np.float64, np.float64, np.float64, np.float64])
assert_type(sp.ellipj(_i4_nd, 0.5), tuple[_Float64ND, _Float64ND, _Float64ND, _Float64ND])
assert_type(sp.ellipj(1.0, _i4_nd), tuple[_Float64ND, _Float64ND, _Float64ND, _Float64ND])
assert_type(sp.ellipj(_f8_nd, _f8), tuple[_Float64ND, _Float64ND, _Float64ND, _Float64ND])
assert_type(sp.ellipj(_f8, _f8_nd), tuple[_Float64ND, _Float64ND, _Float64ND, _Float64ND])
assert_type(sp.ellipj(_f8, 0.5, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any, np.float64 | Any, np.float64 | Any])
assert_type(sp.ellipj(_f8_nd, _f4_nd), tuple[_Float64ND, _Float64ND, _Float64ND, _Float64ND])
assert_type(sp.ellipj(_f4, _i4), tuple[np.float64 | Any, np.float64 | Any, np.float64 | Any, np.float64 | Any])

###

# _UFunc31f
assert_type(sp.betainc.types, list[L["fff->f", "ddd->d"]] | list[L["fff->f", "dld->d", "ddd->d"]])
assert_type(sp.voigt_profile(_f4, 1.0, 1.0), np.float32)
assert_type(sp.voigt_profile(_f8, 1.0, _f4), np.float64)
assert_type(sp.voigt_profile(1, 1.0, 1.0), np.float64)
assert_type(sp.voigt_profile(_i4_nd, 1.0, 1.0), _Float64ND)
assert_type(sp.voigt_profile(1.0, _i4_nd, 1.0), _Float64ND)
assert_type(sp.voigt_profile(1.0, 1.0, _i4_nd), _Float64ND)
assert_type(sp.voigt_profile(_f8_nd, _f8, _f8), _Float64ND)
assert_type(sp.voigt_profile(_f8, _f8_nd, _f8), _Float64ND)
assert_type(sp.voigt_profile(_f8, _f8, _f8_nd), _Float64ND)
assert_type(sp.voigt_profile(_f8, 1.0, 1.0, dtype=np.float32), np.float64 | Any)
assert_type(sp.voigt_profile(_f4_nd, _f8_nd, 1.0), _Float64ND)

# _UFunc32 - TODO

# _UFunc32f
assert_type(sp.mathieu_ce(1.0, 2.0, 0.5), tuple[np.float64, np.float64])
assert_type(sp.mathieu_ce(_i4_nd, 2.0, 0.5), tuple[_Float64ND, _Float64ND])
assert_type(sp.mathieu_ce(1.0, _i4_nd, 0.5), tuple[_Float64ND, _Float64ND])
assert_type(sp.mathieu_ce(1.0, 2.0, _i4_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.mathieu_ce(_f8_nd, _f8, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.mathieu_ce(_f8, _f8_nd, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.mathieu_ce(_f8, _f8, _f8_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.mathieu_se(1.0, 2.0, 0.5), tuple[np.float64, np.float64])
assert_type(sp.mathieu_se(1.0, 2.0, _f8, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any])
assert_type(sp.mathieu_cem(1.0, 2.0, _f8), tuple[np.float64 | Any, np.float64 | Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sp.mathieu_cem(_f8_nd, _f8, _f8), tuple[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sp.mathieu_cem(_f8, _f8, _f8, out=(_f8_nd, _f8_nd)), tuple[_Float64ND, _Float64ND])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# _UFunc42f
assert_type(sp.pro_ang1(_f4, 1.0, 1.0, 1.0), tuple[np.float32, np.float32])
assert_type(sp.pro_ang1(_f8, 1.0, 1.0, _f4), tuple[np.float64, np.float64])
assert_type(sp.pro_ang1(_f8_nd, 1.0, 1.0, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(1, 1.0, 1.0, 1.0), tuple[np.float64, np.float64])
assert_type(sp.pro_ang1(_i4_nd, 1.0, 1.0, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(1.0, _i4_nd, 1.0, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(1.0, 1.0, _i4_nd, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(1.0, 1.0, 1.0, _i4_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(_f8_nd, _f8, _f8, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(_f8, _f8_nd, _f8, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(_f8, _f8, _f8_nd, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(_f8, _f8, _f8, _f8_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(_f8, 1.0, 1.0, 1.0, dtype=np.float32), tuple[np.float64 | Any, np.float64 | Any])
assert_type(sp.pro_ang1(_f4_nd, 1.0, 1.0, _f8_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1(_i4, 1.0, 1.0, _f4), tuple[np.float64 | Any, np.float64 | Any])

# _UFunc52f
assert_type(sp.pro_ang1_cv(_f4, 1.0, 1.0, 1.0, 1.0), tuple[np.float32, np.float32])
assert_type(sp.pro_ang1_cv(_f8, 1.0, 1.0, 1.0, _f4), tuple[np.float64, np.float64])
assert_type(sp.pro_ang1_cv(_f8_nd, 1.0, 1.0, 1.0, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(1, 1.0, 1.0, 1.0, 1.0), tuple[np.float64, np.float64])
assert_type(sp.pro_ang1_cv(_i4_nd, 1.0, 1.0, 1.0, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(1.0, _i4_nd, 1.0, 1.0, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(1.0, 1.0, _i4_nd, 1.0, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(1.0, 1.0, 1.0, _i4_nd, 1.0), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(1.0, 1.0, 1.0, 1.0, _i4_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(_f8_nd, _f8, _f8, _f8, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(_f8, _f8_nd, _f8, _f8, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(_f8, _f8, _f8_nd, _f8, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(_f8, _f8, _f8, _f8_nd, _f8), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(_f8, _f8, _f8, _f8, _f8_nd), tuple[_Float64ND, _Float64ND])
assert_type(sp.pro_ang1_cv(_f8_nd, 1.0, 1.0, 1.0, _f4_nd), tuple[_Float64ND, _Float64ND])

# _UFunc31lldf
assert_type(sp.nbdtr.ntypes, L[3])
assert_type(sp.nbdtr.types, list[L["lld->d", "fff->f", "ddd->d"]])
assert_type(sp.nbdtr(1, 2, _f4), np.float64)
assert_type(sp.nbdtr(_i4_nd, 1, _f4), _Float64ND)
assert_type(sp.nbdtr(1, 2, _f4_nd), _Float64ND)
assert_type(sp.nbdtr(1, _f4, _f4), np.float32)
assert_type(sp.nbdtr(_f8, 2.0, _f4), np.float64)
assert_type(sp.nbdtr(1.0, 2.0, 0.5), np.float64)
assert_type(sp.nbdtr(_i4_nd, 2.0, 0.5), _Float64ND)
assert_type(sp.nbdtr(1.0, _i4_nd, 0.5), _Float64ND)
assert_type(sp.nbdtr(1.0, 2.0, _i4_nd), _Float64ND)
assert_type(sp.nbdtr(1.0, 2.0, _f4), np.float32)
assert_type(sp.nbdtr(1.0, 2.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.nbdtr(_f8_nd, 2.0, _f4_nd), _Float64ND)
assert_type(sp.nbdtr(_i4, 2.0, _f4), np.float64 | Any)

# _UFunc31fc1
assert_type(sp.hyp1f1(_f8, 2.0, _c16), np.complex128)
assert_type(sp.hyp1f1(_f8, _i4, _c8), np.complex128)
assert_type(sp.hyp1f1(2.0, _f8, _c8), np.complex128)
assert_type(sp.hyp1f1(_f8, 2.0, 1j), np.complex128)
assert_type(sp.hyp1f1(1, 2.0, 0.5), np.float64)
assert_type(sp.hyp1f1(_i4_nd, 2.0, 0.5), _Float64ND)
assert_type(sp.hyp1f1(1.0, _i4_nd, 0.5), _Float64ND)
assert_type(sp.hyp1f1(1.0, 2.0, _i4_nd), _Float64ND)
assert_type(sp.hyp1f1(_f8_nd, _f8, _f8), _Float64ND)
assert_type(sp.hyp1f1(_f8, _f8_nd, _f8), _Float64ND)
assert_type(sp.hyp1f1(_f8, _f8, _f8_nd), _Float64ND)
assert_type(sp.hyp1f1(1.0, 2.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.hyp1f1(1.0, 2.0, _c_c16), np.complex128)
assert_type(sp.hyp1f1(_f4_nd, _f8_nd, 0.5), _Float64ND)
assert_type(sp.hyp1f1(_i4, 2.0, _f4), np.float64 | Any)
assert_type(sp.hyp1f1(_i4, 2.0, _c8), np.complex128)

# _UFunc31lddfc1
assert_type(sp.eval_gegenbauer.ntypes, L[7])
assert_type(sp.eval_gegenbauer.types, list[L["idd->d", "ldd->d", "qdd->d", "fff->f", "ffF->F", "ddd->d", "ddD->D"]])
assert_type(sp.eval_gegenbauer(1, 2.0, _f4), np.float64)
assert_type(sp.eval_gegenbauer(_i4_nd, 2.0, _f4), _Float64ND)
assert_type(sp.eval_gegenbauer(1, 2.0, _f4_nd), _Float64ND)
assert_type(sp.eval_gegenbauer(2.0, 2.0, _f4), np.float32)
assert_type(sp.eval_gegenbauer(1, 2.0, _c8), np.complex64)
assert_type(sp.eval_gegenbauer(1, _f8, _c16), np.complex128)
assert_type(sp.eval_gegenbauer(_f8, 2.0, _c8), np.complex128)
assert_type(sp.eval_gegenbauer(_i4, _f8, _c8), np.complex128)
assert_type(sp.eval_gegenbauer(1, _f8, 1j), np.complex128)
assert_type(sp.eval_gegenbauer(1.0, 2.0, 0.5), np.float64)
assert_type(sp.eval_gegenbauer(_i4_nd, 2.0, 0.5), _Float64ND)
assert_type(sp.eval_gegenbauer(1.0, _i4_nd, 0.5), _Float64ND)
assert_type(sp.eval_gegenbauer(1.0, 2.0, _i4_nd), _Float64ND)
assert_type(sp.eval_gegenbauer(_f8_nd, _f8, _f8), _Float64ND)
assert_type(sp.eval_gegenbauer(_f8, _f8_nd, _f8), _Float64ND)
assert_type(sp.eval_gegenbauer(_f8, _f8, _f8_nd), _Float64ND)
assert_type(sp.eval_gegenbauer(1.0, 2.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.eval_gegenbauer(1.0, 2.0, _c_c16), np.complex128)
assert_type(sp.eval_gegenbauer(2.0, _f8_nd, _f4_nd), _Float64ND)

# _UFunc31fc3
assert_type(sp.elliprd(1, 2.0, 3.0), np.float64)
assert_type(sp.elliprd(_i4_nd, 2.0, 3.0), _Float64ND)
assert_type(sp.elliprd(1.0, _i4_nd, 3.0), _Float64ND)
assert_type(sp.elliprd(1.0, 2.0, _i4_nd), _Float64ND)
assert_type(sp.elliprd(_c16_nd, _c16, _c16), _Complex128ND)
assert_type(sp.elliprd(_c16, _c16_nd, _c16), _Complex128ND)
assert_type(sp.elliprd(_c16, _c16, _c16_nd), _Complex128ND)
assert_type(sp.elliprd(1.0, _f8, 1j), np.complex128 | Any)
assert_type(sp.elliprd(1.0, _f8, _c8), np.complex128 | Any)
assert_type(sp.elliprd(1.0, _f8_nd, _c8_nd), onp.ArrayND[np.complex128 | Any])
assert_type(sp.elliprd(_i4, 2.0, _f4), np.float64 | Any)
assert_type(sp.elliprd(1.0, 2.0, _f8, dtype=np.float32), np.float64 | Any)

###

# _UFunc41f
assert_type(sp.ncfdtr(1, 2.0, 3.0, 0.5), np.float64)
assert_type(sp.ncfdtr(_i4_nd, 2.0, 3.0, 0.5), _Float64ND)
assert_type(sp.ncfdtr(1.0, _i4_nd, 3.0, 0.5), _Float64ND)
assert_type(sp.ncfdtr(1.0, 2.0, _i4_nd, 0.5), _Float64ND)
assert_type(sp.ncfdtr(1.0, 2.0, 3.0, _i4_nd), _Float64ND)
assert_type(sp.ncfdtr(_f8_nd, _f8, _f8, _f8), _Float64ND)
assert_type(sp.ncfdtr(_f8, _f8_nd, _f8, _f8), _Float64ND)
assert_type(sp.ncfdtr(_f8, _f8, _f8_nd, _f8), _Float64ND)
assert_type(sp.ncfdtr(_f8, _f8, _f8, _f8_nd), _Float64ND)
assert_type(sp.ncfdtr(1.0, 2.0, 3.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.ncfdtr(_f4_nd, 2.0, 3.0, _f8_nd), _Float64ND)
assert_type(sp.ncfdtr(_i4, 2.0, 3.0, _f4), np.float64 | Any)

# _UFunc41fc1
assert_type(sp.hyp2f1(1.0, 2.0, _f8, _c16), np.complex128)
assert_type(sp.hyp2f1(_f8, _f8, _i4, _c8), np.complex128)
assert_type(sp.hyp2f1(1.0, _f8, 2.0, _c8), np.complex128)
assert_type(sp.hyp2f1(1.0, 2.0, _f8, _c8), np.complex128)
assert_type(sp.hyp2f1(1.0, 2.0, _f8, 1j), np.complex128)
assert_type(sp.hyp2f1(1, 2.0, 3.0, 0.5), np.float64)
assert_type(sp.hyp2f1(_i4_nd, 2.0, 3.0, 0.5), _Float64ND)
assert_type(sp.hyp2f1(1.0, _i4_nd, 3.0, 0.5), _Float64ND)
assert_type(sp.hyp2f1(1.0, 2.0, _i4_nd, 0.5), _Float64ND)
assert_type(sp.hyp2f1(1.0, 2.0, 3.0, _i4_nd), _Float64ND)
assert_type(sp.hyp2f1(_f8_nd, _f8, _f8, _f8), _Float64ND)
assert_type(sp.hyp2f1(_f8, _f8_nd, _f8, _f8), _Float64ND)
assert_type(sp.hyp2f1(_f8, _f8, _f8_nd, _f8), _Float64ND)
assert_type(sp.hyp2f1(_f8, _f8, _f8, _f8_nd), _Float64ND)
assert_type(sp.hyp2f1(1.0, 2.0, 3.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.hyp2f1(1.0, 2.0, 3.0, _c_c16), np.complex128)
assert_type(sp.hyp2f1(_f4_nd, 2.0, _f8_nd, 0.5), _Float64ND)
assert_type(sp.hyp2f1(1.0, 2.0, _i4, _f4), np.float64 | Any)

# _UFunc41ldfc1
assert_type(sp.eval_jacobi.ntypes, L[7])
assert_type(sp.eval_jacobi.types, list[L["iddd->d", "lddd->d", "qddd->d", "ffff->f", "fffF->F", "dddd->d", "dddD->D"]])
assert_type(sp.eval_jacobi(1, 2.0, 3.0, _f4), np.float64)
assert_type(sp.eval_jacobi(_i4_nd, 2.0, 3.0, _f4), _Float64ND)
assert_type(sp.eval_jacobi(1, 2.0, 3.0, _f4_nd), _Float64ND)
assert_type(sp.eval_jacobi(2.0, 2.0, 3.0, _f4), np.float32)
assert_type(sp.eval_jacobi(2.0, 2.0, 3.0, _f8, dtype=np.float32), np.float64 | Any)
assert_type(sp.eval_jacobi(2.0, 2.0, 3.0, _c_c16), np.complex128)
assert_type(sp.eval_jacobi(1, 2.0, 3.0, _c8), np.complex64)
assert_type(sp.eval_jacobi(1, _f8, 3.0, _c16), np.complex128)
assert_type(sp.eval_jacobi(_f8, 2.0, 3.0, _c8), np.complex128)
assert_type(sp.eval_jacobi(_i4, _f8, _f8, _c8), np.complex128)
assert_type(sp.eval_jacobi(1, 2.0, _f8, _c8), np.complex128)
assert_type(sp.eval_jacobi(1, _f8, 3.0, 1j), np.complex128)
assert_type(sp.eval_jacobi(1.0, 2.0, 3.0, 0.5), np.float64)
assert_type(sp.eval_jacobi(_i4_nd, 2.0, 3.0, 0.5), _Float64ND)
assert_type(sp.eval_jacobi(1.0, _i4_nd, 3.0, 0.5), _Float64ND)
assert_type(sp.eval_jacobi(1.0, 2.0, _i4_nd, 0.5), _Float64ND)
assert_type(sp.eval_jacobi(1.0, 2.0, 3.0, _i4_nd), _Float64ND)
assert_type(sp.eval_jacobi(_f8_nd, _f8, _f8, _f8), _Float64ND)
assert_type(sp.eval_jacobi(_f8, _f8_nd, _f8, _f8), _Float64ND)
assert_type(sp.eval_jacobi(_f8, _f8, _f8_nd, _f8), _Float64ND)
assert_type(sp.eval_jacobi(_f8, _f8, _f8, _f8_nd), _Float64ND)
assert_type(sp.eval_jacobi(2.0, _f4_nd, _f8_nd, 0.5), _Float64ND)
assert_type(sp.eval_jacobi(2.0, 2.0, _i4, _f4), np.float64 | Any)

# _UFunc41fc4
assert_type(sp.elliprj(1, 2.0, 3.0, 4.0), np.float64)
assert_type(sp.elliprj(_i4_nd, 2.0, 3.0, 4.0), _Float64ND)
assert_type(sp.elliprj(1.0, _i4_nd, 3.0, 4.0), _Float64ND)
assert_type(sp.elliprj(1.0, 2.0, _i4_nd, 4.0), _Float64ND)
assert_type(sp.elliprj(1.0, 2.0, 3.0, _i4_nd), _Float64ND)
assert_type(sp.elliprj(_c16_nd, _c16, _c16, _c16), _Complex128ND)
assert_type(sp.elliprj(_c16, _c16_nd, _c16, _c16), _Complex128ND)
assert_type(sp.elliprj(_c16, _c16, _c16_nd, _c16), _Complex128ND)
assert_type(sp.elliprj(_c16, _c16, _c16, _c16_nd), _Complex128ND)
assert_type(sp.elliprj(1.0, 2.0, _f8, 1j), np.complex128 | Any)
assert_type(sp.elliprj(1.0, 2.0, _f8, _c8), np.complex128 | Any)
assert_type(sp.elliprj(1.0, 2.0, _f8_nd, _c8_nd), onp.ArrayND[np.complex128 | Any])
assert_type(sp.elliprj(1.0, 2.0, 3.0, 4.0, dtype=np.float32), np.float64 | Any)
assert_type(sp.elliprj(1.0, 2.0, 3.0, _f8_nd, dtype=complex), onp.ArrayND[np.float64 | Any])

# _UFunc42 - TODO

###

# _UFunc52 - TODO

###

assert_subtype[_UFunc[Any]](sp.agm)
assert_subtype[_UFunc[Any]](sp.airy)
assert_subtype[_UFunc[Any]](sp.airye)
assert_subtype[_UFunc[Any]](sp.bdtr)
assert_subtype[_UFunc[Any]](sp.bdtrc)
assert_subtype[_UFunc[Any]](sp.bdtri)
assert_subtype[_UFunc[Any]](sp.bdtrik)
assert_subtype[_UFunc[Any]](sp.bdtrin)
assert_subtype[_UFunc[Any]](sp.bei)
assert_subtype[_UFunc[Any]](sp.beip)
assert_subtype[_UFunc[Any]](sp.ber)
assert_subtype[_UFunc[Any]](sp.berp)
assert_subtype[_UFunc[Any]](sp.besselpoly)
assert_subtype[_UFunc[Any]](sp.beta)
assert_subtype[_UFunc[Any]](sp.betainc)
assert_subtype[_UFunc[Any]](sp.betaincc)
assert_subtype[_UFunc[Any]](sp.betainccinv)
assert_subtype[_UFunc[Any]](sp.betaincinv)
assert_subtype[_UFunc[Any]](sp.betaln)
assert_subtype[_UFunc[Any]](sp.binom)
assert_subtype[_UFunc[Any]](sp.boxcox)
assert_subtype[_UFunc[Any]](sp.boxcox1p)
assert_subtype[_UFunc[Any]](sp.btdtria)
assert_subtype[_UFunc[Any]](sp.btdtrib)
assert_subtype[_UFunc[Any]](sp.cbrt)
assert_subtype[_UFunc[Any]](sp.chdtr)
assert_subtype[_UFunc[Any]](sp.chdtrc)
assert_subtype[_UFunc[Any]](sp.chdtri)
assert_subtype[_UFunc[Any]](sp.chdtriv)
assert_subtype[_UFunc[Any]](sp.chndtr)
assert_subtype[_UFunc[Any]](sp.chndtridf)
assert_subtype[_UFunc[Any]](sp.chndtrinc)
assert_subtype[_UFunc[Any]](sp.chndtrix)
assert_subtype[_UFunc[Any]](sp.cosdg)
assert_subtype[_UFunc[Any]](sp.cosm1)
assert_subtype[_UFunc[Any]](sp.cotdg)
assert_subtype[_UFunc[Any]](sp.dawsn)
assert_subtype[_UFunc[Any]](sp.digammainv)
assert_subtype[_UFunc[Any]](sp.ellipe)
assert_subtype[_UFunc[Any]](sp.ellipeinc)
assert_subtype[_UFunc[Any]](sp.ellipj)
assert_subtype[_UFunc[Any]](sp.ellipk)
assert_subtype[_UFunc[Any]](sp.ellipkinc)
assert_subtype[_UFunc[Any]](sp.ellipkm1)
assert_subtype[_UFunc[Any]](sp.elliprc)
assert_subtype[_UFunc[Any]](sp.elliprd)
assert_subtype[_UFunc[Any]](sp.elliprf)
assert_subtype[_UFunc[Any]](sp.elliprg)
assert_subtype[_UFunc[Any]](sp.elliprj)
assert_subtype[_UFunc[Any]](sp.entr)
assert_subtype[_UFunc[Any]](sp.erf)
assert_subtype[_UFunc[Any]](sp.erfc)
assert_subtype[_UFunc[Any]](sp.erfcinv)
assert_subtype[_UFunc[Any]](sp.erfcx)
assert_subtype[_UFunc[Any]](sp.erfi)
assert_subtype[_UFunc[Any]](sp.erfinv)
assert_subtype[_UFunc[Any]](sp.eval_chebyc)
assert_subtype[_UFunc[Any]](sp.eval_chebys)
assert_subtype[_UFunc[Any]](sp.eval_chebyt)
assert_subtype[_UFunc[Any]](sp.eval_chebyu)
assert_subtype[_UFunc[Any]](sp.eval_gegenbauer)
assert_subtype[_UFunc[Any]](sp.eval_genlaguerre)
assert_subtype[_UFunc[Any]](sp.eval_hermite)
assert_subtype[_UFunc[Any]](sp.eval_hermitenorm)
assert_subtype[_UFunc[Any]](sp.eval_jacobi)
assert_subtype[_UFunc[Any]](sp.eval_laguerre)
assert_subtype[_UFunc[Any]](sp.eval_legendre)
assert_subtype[_UFunc[Any]](sp.eval_sh_chebyt)
assert_subtype[_UFunc[Any]](sp.eval_sh_chebyu)
assert_subtype[_UFunc[Any]](sp.eval_sh_jacobi)
assert_subtype[_UFunc[Any]](sp.eval_sh_legendre)
assert_subtype[_UFunc[Any]](sp.exp1)
assert_subtype[_UFunc[Any]](sp.exp2)
assert_subtype[_UFunc[Any]](sp.exp10)
assert_subtype[_UFunc[Any]](sp.expi)
assert_subtype[_UFunc[Any]](sp.expit)
assert_subtype[_UFunc[Any]](sp.expm1)
assert_subtype[_UFunc[Any]](sp.expn)
assert_subtype[_UFunc[Any]](sp.exprel)
assert_subtype[_UFunc[Any]](sp.fdtr)
assert_subtype[_UFunc[Any]](sp.fdtrc)
assert_subtype[_UFunc[Any]](sp.fdtri)
assert_subtype[_UFunc[Any]](sp.fdtridfd)
assert_subtype[_UFunc[Any]](sp.fresnel)
assert_subtype[_UFunc[Any]](sp.gamma)
assert_subtype[_UFunc[Any]](sp.gammainc)
assert_subtype[_UFunc[Any]](sp.gammaincc)
assert_subtype[_UFunc[Any]](sp.gammainccinv)
assert_subtype[_UFunc[Any]](sp.gammaincinv)
assert_subtype[_UFunc[Any]](sp.gammaln)
assert_subtype[_UFunc[Any]](sp.gammasgn)
assert_subtype[_UFunc[Any]](sp.gdtr)
assert_subtype[_UFunc[Any]](sp.gdtrc)
assert_subtype[_UFunc[Any]](sp.gdtria)
assert_subtype[_UFunc[Any]](sp.gdtrib)
assert_subtype[_UFunc[Any]](sp.gdtrix)
assert_subtype[_UFunc[Any]](sp.hankel1)
assert_subtype[_UFunc[Any]](sp.hankel1e)
assert_subtype[_UFunc[Any]](sp.hankel2)
assert_subtype[_UFunc[Any]](sp.hankel2e)
assert_subtype[_UFunc[Any]](sp.huber)
assert_subtype[_UFunc[Any]](sp.hyp0f1)
assert_subtype[_UFunc[Any]](sp.hyp1f1)
assert_subtype[_UFunc[Any]](sp.hyp2f1)
assert_subtype[_UFunc[Any]](sp.hyperu)
assert_subtype[_UFunc[Any]](sp.i0)
assert_subtype[_UFunc[Any]](sp.i0e)
assert_subtype[_UFunc[Any]](sp.i1)
assert_subtype[_UFunc[Any]](sp.i1e)
assert_subtype[_UFunc[Any]](sp.inv_boxcox)
assert_subtype[_UFunc[Any]](sp.inv_boxcox1p)
assert_subtype[_UFunc[Any]](sp.it2i0k0)
assert_subtype[_UFunc[Any]](sp.it2j0y0)
assert_subtype[_UFunc[Any]](sp.it2struve0)
assert_subtype[_UFunc[Any]](sp.itairy)
assert_subtype[_UFunc[Any]](sp.iti0k0)
assert_subtype[_UFunc[Any]](sp.itj0y0)
assert_subtype[_UFunc[Any]](sp.itmodstruve0)
assert_subtype[_UFunc[Any]](sp.itstruve0)
assert_subtype[_UFunc[Any]](sp.iv)
assert_subtype[_UFunc[Any]](sp.ive)
assert_subtype[_UFunc[Any]](sp.j0)
assert_subtype[_UFunc[Any]](sp.j1)
assert_subtype[_UFunc[Any]](sp.jn)
assert_subtype[_UFunc[Any]](sp.jv)
assert_subtype[_UFunc[Any]](sp.jve)
assert_subtype[_UFunc[Any]](sp.k0)
assert_subtype[_UFunc[Any]](sp.k0e)
assert_subtype[_UFunc[Any]](sp.k1)
assert_subtype[_UFunc[Any]](sp.k1e)
assert_subtype[_UFunc[Any]](sp.kei)
assert_subtype[_UFunc[Any]](sp.keip)
assert_subtype[_UFunc[Any]](sp.kelvin)
assert_subtype[_UFunc[Any]](sp.ker)
assert_subtype[_UFunc[Any]](sp.kerp)
assert_subtype[_UFunc[Any]](sp.kl_div)
assert_subtype[_UFunc[Any]](sp.kn)
assert_subtype[_UFunc[Any]](sp.kolmogi)
assert_subtype[_UFunc[Any]](sp.kolmogorov)
assert_subtype[_UFunc[Any]](sp.kv)
assert_subtype[_UFunc[Any]](sp.kve)
assert_subtype[_UFunc[Any]](sp.log1p)
assert_subtype[_UFunc[Any]](sp.log_expit)
assert_subtype[_UFunc[Any]](sp.log_gammainc)
assert_subtype[_UFunc[Any]](sp.log_gammaincc)
assert_subtype[_UFunc[Any]](sp.log_ndtr)
assert_subtype[_UFunc[Any]](sp.log_wright_bessel)
assert_subtype[_UFunc[Any]](sp.loggamma)
assert_subtype[_UFunc[Any]](sp.logit)
assert_subtype[_UFunc[Any]](sp.lpmv)
assert_subtype[_UFunc[Any]](sp.mathieu_a)
assert_subtype[_UFunc[Any]](sp.mathieu_b)
assert_subtype[_UFunc[Any]](sp.mathieu_ce)
assert_subtype[_UFunc[Any]](sp.mathieu_cem)
assert_subtype[_UFunc[Any]](sp.mathieu_modcem1)
assert_subtype[_UFunc[Any]](sp.mathieu_modcem2)
assert_subtype[_UFunc[Any]](sp.mathieu_modsem1)
assert_subtype[_UFunc[Any]](sp.mathieu_modsem2)
assert_subtype[_UFunc[Any]](sp.mathieu_se)
assert_subtype[_UFunc[Any]](sp.mathieu_sem)
assert_subtype[_UFunc[Any]](sp.modfresnelm)
assert_subtype[_UFunc[Any]](sp.modfresnelp)
assert_subtype[_UFunc[Any]](sp.modstruve)
assert_subtype[_UFunc[Any]](sp.nbdtr)
assert_subtype[_UFunc[Any]](sp.nbdtrc)
assert_subtype[_UFunc[Any]](sp.nbdtri)
assert_subtype[_UFunc[Any]](sp.nbdtrik)
assert_subtype[_UFunc[Any]](sp.nbdtrin)
assert_subtype[_UFunc[Any]](sp.ncfdtr)
assert_subtype[_UFunc[Any]](sp.ncfdtri)
assert_subtype[_UFunc[Any]](sp.ncfdtridfd)
assert_subtype[_UFunc[Any]](sp.ncfdtridfn)
assert_subtype[_UFunc[Any]](sp.ncfdtrinc)
assert_subtype[_UFunc[Any]](sp.nctdtr)
assert_subtype[_UFunc[Any]](sp.nctdtridf)
assert_subtype[_UFunc[Any]](sp.nctdtrinc)
assert_subtype[_UFunc[Any]](sp.nctdtrit)
assert_subtype[_UFunc[Any]](sp.ndtr)
assert_subtype[_UFunc[Any]](sp.ndtri)
assert_subtype[_UFunc[Any]](sp.ndtri_exp)
assert_subtype[_UFunc[Any]](sp.nrdtrimn)
assert_subtype[_UFunc[Any]](sp.nrdtrisd)
assert_subtype[_UFunc[Any]](sp.obl_ang1)
assert_subtype[_UFunc[Any]](sp.obl_ang1_cv)
assert_subtype[_UFunc[Any]](sp.obl_cv)
assert_subtype[_UFunc[Any]](sp.obl_rad1)
assert_subtype[_UFunc[Any]](sp.obl_rad1_cv)
assert_subtype[_UFunc[Any]](sp.obl_rad2)
assert_subtype[_UFunc[Any]](sp.obl_rad2_cv)
assert_subtype[_UFunc[Any]](sp.owens_t)
assert_subtype[_UFunc[Any]](sp.pbdv)
assert_subtype[_UFunc[Any]](sp.pbvv)
assert_subtype[_UFunc[Any]](sp.pbwa)
assert_subtype[_UFunc[Any]](sp.pdtr)
assert_subtype[_UFunc[Any]](sp.pdtrc)
assert_subtype[_UFunc[Any]](sp.pdtri)
assert_subtype[_UFunc[Any]](sp.pdtrik)
assert_subtype[_UFunc[Any]](sp.poch)
assert_subtype[_UFunc[Any]](sp.powm1)
assert_subtype[_UFunc[Any]](sp.pro_ang1)
assert_subtype[_UFunc[Any]](sp.pro_ang1_cv)
assert_subtype[_UFunc[Any]](sp.pro_cv)
assert_subtype[_UFunc[Any]](sp.pro_rad1)
assert_subtype[_UFunc[Any]](sp.pro_rad1_cv)
assert_subtype[_UFunc[Any]](sp.pro_rad2)
assert_subtype[_UFunc[Any]](sp.pro_rad2_cv)
assert_subtype[_UFunc[Any]](sp.pseudo_huber)
assert_subtype[_UFunc[Any]](sp.psi)
assert_subtype[_UFunc[Any]](sp.radian)
assert_subtype[_UFunc[Any]](sp.rel_entr)
assert_subtype[_UFunc[Any]](sp.rgamma)
assert_subtype[_UFunc[Any]](sp.round)
assert_subtype[_UFunc[Any]](sp.shichi)
assert_subtype[_UFunc[Any]](sp.sici)
assert_subtype[_UFunc[Any]](sp.sindg)
assert_subtype[_UFunc[Any]](sp.smirnov)
assert_subtype[_UFunc[Any]](sp.smirnovi)
assert_subtype[_UFunc[Any]](sp.spence)
assert_subtype[_UFunc[Any]](sp.stdtr)
assert_subtype[_UFunc[Any]](sp.stdtridf)
assert_subtype[_UFunc[Any]](sp.stdtrit)
assert_subtype[_UFunc[Any]](sp.struve)
assert_subtype[_UFunc[Any]](sp.tandg)
assert_subtype[_UFunc[Any]](sp.tklmbda)
assert_subtype[_UFunc[Any]](sp.voigt_profile)
assert_subtype[_UFunc[Any]](sp.wofz)
assert_subtype[_UFunc[Any]](sp.wright_bessel)
assert_subtype[_UFunc[Any]](sp.wrightomega)
assert_subtype[_UFunc[Any]](sp.xlog1py)
assert_subtype[_UFunc[Any]](sp.xlogy)
assert_subtype[_UFunc[Any]](sp.y0)
assert_subtype[_UFunc[Any]](sp.y1)
assert_subtype[_UFunc[Any]](sp.yn)
assert_subtype[_UFunc[Any]](sp.yv)
assert_subtype[_UFunc[Any]](sp.yve)
assert_subtype[_UFunc[Any]](sp.zetac)
assert_subtype[_UFunc[Any]]
