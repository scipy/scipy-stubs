from _typeshed import Unused
from collections.abc import Callable, Mapping
from typing import Any, Concatenate, Final, Generic, Literal, TypedDict, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._lib._util import _RichResult
from scipy._typing import XPArray

__all__ = ["nsum"]

type _ArgsND = tuple[onp.ToScalar | onp.ToArrayND, ...]
type _KwargsND = Mapping[str, onp.ToScalar | onp.ToArrayND]
type _Callback[ResultT] = Callable[[ResultT], Unused]

# workaround for https://github.com/python/mypy/issues/22723
type _Integrand[InT, OutT] = Callable[Concatenate[InT, ...], OutT] | Callable[[InT], OutT]
type _IntegrandReal = _Integrand[onp.ArrayND[np.float64], onp.ToFloat | onp.ToFloatND]
type _IntegrandComplex = _Integrand[onp.ArrayND[np.float64] | onp.ArrayND[np.complex128], onp.ToComplex | onp.ToComplexND]
type _Summand = _Integrand[onp.ArrayND[np.float64], onp.ToFloat | onp.ArrayND[npc.floating | npc.integer | np.bool]]

_ResultT_co = TypeVar("_ResultT_co", covariant=True)
_SuccessT_co = TypeVar("_SuccessT_co", covariant=True)
_StatusT_co = TypeVar("_StatusT_co", covariant=True)
_MaxLevelT_co = TypeVar("_MaxLevelT_co", covariant=True)

@type_check_only
class _TanhSinhResult(
    _RichResult[_ResultT_co | _SuccessT_co | _StatusT_co | _MaxLevelT_co],
    Generic[_ResultT_co, _SuccessT_co, _StatusT_co, _MaxLevelT_co],  # ruff: ignore[non-pep695-generic-class]
):
    integral: _ResultT_co
    error: _ResultT_co
    success: _SuccessT_co
    status: _StatusT_co
    nfev: _StatusT_co
    maxlevel: _MaxLevelT_co

type _TanhSinhResult0[ScalarT: np.generic] = _TanhSinhResult[ScalarT, np.bool, np.int32, np.int64]
type _TanhSinhResultN[ScalarT: np.generic] = _TanhSinhResult[
    onp.ArrayND[ScalarT],
    onp.ArrayND[np.bool],
    onp.ArrayND[np.int32],
    onp.ArrayND[np.int64],
]  # fmt: skip
type _TanhSinhResultN_[ScalarT: np.generic] = _TanhSinhResult[
    onp.ArrayND[ScalarT] | Any,
    onp.ArrayND[np.bool] | Any,
    onp.ArrayND[np.int32] | Any,
    onp.ArrayND[np.int64] | Any,
]  # fmt: skip

@type_check_only
class _TolerancesDict(TypedDict, total=False):
    rtol: float
    atol: float

type _Tolerances = _TolerancesDict | Mapping[str, onp.ToFloat]

@type_check_only
class _NSumResult0(_RichResult[np.bool | np.int32 | np.float64]):
    sum: Final[np.float64]
    error: Final[np.float64]
    success: Final[np.bool]
    status: Final[np.int32]
    nfev: Final[np.int32]

@type_check_only
class _NSumResultN(_RichResult[onp.ArrayND[np.bool] | onp.ArrayND[np.int32] | onp.ArrayND[np.float64]]):
    sum: Final[onp.ArrayND[np.float64]]
    error: Final[onp.ArrayND[np.float64]]
    success: Final[onp.ArrayND[np.bool]]
    status: Final[onp.ArrayND[np.int32]]
    nfev: Final[onp.ArrayND[np.int32]]

@type_check_only
class _NSumResultXP[ArrayT: XPArray](_RichResult[ArrayT]):
    sum: ArrayT
    error: ArrayT
    success: ArrayT
    status: ArrayT
    nfev: ArrayT

###

#
@overload  # array API
def tanhsinh[ArrayT: XPArray](
    f: _Integrand[Any, XPArray],
    a: ArrayT,
    b: onp.ToFloat | XPArray,
    *,
    args: tuple[onp.ToScalar | XPArray, ...] = (),
    kwargs: Mapping[str, onp.ToScalar | XPArray] | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResult[ArrayT, ArrayT, ArrayT, ArrayT]] | None = None,
) -> _TanhSinhResult[ArrayT, ArrayT, ArrayT, ArrayT]: ...
@overload  # array API
def tanhsinh[ArrayT: XPArray](
    f: _Integrand[Any, XPArray],
    a: onp.ToFloat,
    b: ArrayT,
    *,
    args: tuple[onp.ToScalar | XPArray, ...] = (),
    kwargs: Mapping[str, onp.ToScalar | XPArray] | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResult[ArrayT, ArrayT, ArrayT, ArrayT]] | None = None,
) -> _TanhSinhResult[ArrayT, ArrayT, ArrayT, ArrayT]: ...
@overload  # f16 | f32 scalar a, scalar b, preserve_shape=False
def tanhsinh[FloatT: npc.floating16 | npc.floating32, InexactT: npc.inexact](
    f: _Integrand[onp.ArrayND[FloatT], onp.ArrayND[InexactT]],
    a: FloatT,
    b: FloatT | op.Just[float] | int,
    *,
    args: tuple[onp.ToScalar, ...] = (),
    kwargs: Mapping[str, onp.ToScalar] | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: Literal[False] = False,
    callback: _Callback[_TanhSinhResult0[InexactT]] | None = None,
) -> _TanhSinhResult0[InexactT]: ...
@overload  # f16 | f32 a, fallback
def tanhsinh[FloatT: npc.floating16 | npc.floating32, InexactT: npc.inexact](
    f: _Integrand[onp.ArrayND[FloatT], onp.ArrayND[InexactT]],
    a: FloatT | onp.ArrayND[FloatT],
    b: FloatT | op.Just[float] | int | onp.ArrayND[FloatT],
    *,
    args: _ArgsND = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResultN_[InexactT]] | None = None,
) -> _TanhSinhResultN_[InexactT]: ...
@overload  # real f, scalar a, scalar b, preserve_shape=False
def tanhsinh(  # type: ignore[overload-overlap]  # mypy false positive
    f: _IntegrandReal,
    a: onp.ToFloat,
    b: onp.ToFloat,
    *,
    args: tuple[onp.ToScalar, ...] = (),
    kwargs: Mapping[str, onp.ToScalar] | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: Literal[False] = False,
    callback: _Callback[_TanhSinhResult0[np.float64]] | None = None,
) -> _TanhSinhResult0[np.float64]: ...
@overload  # real f, scalar/array a, array b
def tanhsinh(  # type: ignore[overload-overlap]  # mypy false positive
    f: _IntegrandReal,
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloatND,
    *,
    args: _ArgsND = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResultN[np.float64]] | None = None,
) -> _TanhSinhResultN[np.float64]: ...
@overload  # real f, array a, scalar/array b
def tanhsinh(  # type: ignore[overload-overlap]  # mypy false positive
    f: _IntegrandReal,
    a: onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    *,
    args: _ArgsND = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResultN[np.float64]] | None = None,
) -> _TanhSinhResultN[np.float64]: ...
@overload  # real f, fallback
def tanhsinh(  # type: ignore[overload-overlap]  # mypy false positive
    f: _IntegrandReal,
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    *,
    args: _ArgsND = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResultN_[np.float64]] | None = None,
) -> _TanhSinhResultN_[np.float64]: ...
@overload  # complex f, scalar a, scalar b
def tanhsinh(
    f: _IntegrandComplex,
    a: onp.ToFloat,
    b: onp.ToFloat,
    *,
    args: tuple[onp.ToScalar, ...] = (),
    kwargs: Mapping[str, onp.ToScalar] | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: Literal[False] = False,
    callback: _Callback[_TanhSinhResult0[np.complex128]] | None = None,
) -> _TanhSinhResult0[np.complex128]: ...
@overload  # complex f, scalar/array a, array b
def tanhsinh(
    f: _IntegrandComplex,
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloatND,
    *,
    args: _ArgsND = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResultN[np.complex128]] | None = None,
) -> _TanhSinhResultN[np.complex128]: ...
@overload  # complex f, array a, scalar/array b
def tanhsinh(
    f: _IntegrandComplex,
    a: onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    *,
    args: _ArgsND = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResultN[np.complex128]] | None = None,
) -> _TanhSinhResultN[np.complex128]: ...
@overload  # complex f, fallback
def tanhsinh(
    f: _IntegrandComplex,
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    *,
    args: _ArgsND = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxlevel: int | None = None,
    minlevel: int | None = 2,
    atol: float | None = None,
    rtol: float | None = None,
    preserve_shape: bool = False,
    callback: _Callback[_TanhSinhResultN_[np.complex128]] | None = None,
) -> _TanhSinhResultN_[np.complex128]: ...

#
@overload  # scalar a, scalar b, scalar step
def nsum(
    f: _Summand,
    a: onp.ToFloat,
    b: onp.ToFloat,
    *,
    step: onp.ToFloat = 1,
    args: tuple[onp.ToScalar, ...] | onp.ToComplex = (),
    kwargs: Mapping[str, onp.ToScalar] | None = None,
    log: bool = False,
    maxterms: float = 0x10_00_00,
    tolerances: _Tolerances | None = None,
) -> _NSumResult0: ...
@overload  # array API
def nsum[ArrayT: XPArray](
    f: _Integrand[Any, XPArray],
    a: ArrayT,
    b: onp.ToFloat | XPArray,
    *,
    step: onp.ToFloat | XPArray = 1,
    args: tuple[onp.ToScalar | XPArray, ...] | onp.ToComplex | XPArray = (),
    kwargs: Mapping[str, onp.ToScalar | XPArray] | None = None,
    log: bool = False,
    maxterms: float = 0x10_00_00,
    tolerances: _Tolerances | None = None,
) -> _NSumResultXP[ArrayT]: ...
@overload  # array API
def nsum[ArrayT: XPArray](
    f: _Integrand[Any, XPArray],
    a: onp.ToFloat,
    b: ArrayT,
    *,
    step: onp.ToFloat | XPArray = 1,
    args: tuple[onp.ToScalar | XPArray, ...] | onp.ToComplex | XPArray = (),
    kwargs: Mapping[str, onp.ToScalar | XPArray] | None = None,
    log: bool = False,
    maxterms: float = 0x10_00_00,
    tolerances: _Tolerances | None = None,
) -> _NSumResultXP[ArrayT]: ...
@overload  # scalar/array a, array b, scalar/array step
def nsum(
    f: _Summand,
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloatND,
    *,
    step: onp.ToFloat | onp.ToFloatND = 1,
    args: _ArgsND | onp.ToComplex = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxterms: float = 0x10_00_00,
    tolerances: _Tolerances | None = None,
) -> _NSumResultN: ...
@overload  # array a, scalar/array b, array step
def nsum(
    f: _Summand,
    a: onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    *,
    step: onp.ToFloat | onp.ToFloatND = 1,
    args: _ArgsND | onp.ToComplex = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxterms: float = 0x10_00_00,
    tolerances: _Tolerances | None = None,
) -> _NSumResultN: ...
@overload  # scalar/array a, scalar/array b, array step
def nsum(
    f: _Summand,
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    *,
    step: onp.ToFloatND,
    args: _ArgsND | onp.ToComplex = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxterms: float = 0x10_00_00,
    tolerances: _Tolerances | None = None,
) -> _NSumResultN: ...
@overload  # fallback
def nsum(
    f: _Summand,
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    *,
    step: onp.ToFloat | onp.ToFloatND = 1,
    args: _ArgsND | onp.ToComplex = (),
    kwargs: _KwargsND | None = None,
    log: bool = False,
    maxterms: float = 0x10_00_00,
    tolerances: _Tolerances | None = None,
) -> _NSumResultN | Any: ...
