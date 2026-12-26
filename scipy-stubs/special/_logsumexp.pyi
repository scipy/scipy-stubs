from collections.abc import Sequence
from typing import Any, Never, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import AnyShape, XPArray

__all__ = ["log_softmax", "logsumexp", "softmax"]

# `Just` keeps `ArrayND[Any]` gradual
type _ToBool_D = onp.ToBool | op.Just[onp.ArrayND[np.bool]] | Sequence[bool] | Sequence[Sequence[bool]]

# Mypy reports four false positive `overload-overlap` only with `numpy<2.1`
# mypy: disable-error-code="overload-overlap"

@overload  # array API
def logsumexp[ArrayT: XPArray](
    a: ArrayT,
    axis: AnyShape | None = None,
    b: XPArray | complex | None = None,
    keepdims: bool = False,
    return_sign: onp.ToFalse = False,
) -> ArrayT: ...
@overload  # array API, return_sign=True
def logsumexp[ArrayT: XPArray](
    a: ArrayT,
    axis: AnyShape | None = None,
    b: XPArray | complex | None = None,
    keepdims: bool = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # 0d/nd T@float, axis=None (default), keepdims=False (default)
def logsumexp[FloatingT: npc.floating](
    a: FloatingT | onp.ToArrayND[Never, FloatingT],
    axis: None = None,
    b: op.Just[FloatingT] | op.Just[onp.ArrayND[FloatingT]] | op.JustFloat | op.JustInt | None = None,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> FloatingT: ...
@overload  # 0d/nd T@complex, axis=None (default), keepdims=False (default)
def logsumexp[ComplexT: npc.complexfloating](
    a: ComplexT | onp.ToArrayND[Never, ComplexT],
    axis: None = None,
    b: op.Just[ComplexT] | op.Just[onp.ArrayND[ComplexT]] | op.JustComplex | op.JustFloat | op.JustInt | None = None,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> ComplexT: ...
@overload  # 0d/nd +float , axis=None (default), keepdims=False (default)
def logsumexp(
    a: onp.ToInt | onp.ToJustFloat64 | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: None = None,
    b: onp.ToFloat64 | onp.ToFloat64_ND | None = None,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> np.float64: ...
@overload  # 0d/nd ~complex, axis=None (default), keepdims=False (default)
def logsumexp(
    a: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: None = None,
    b: onp.ToComplex128 | onp.ToComplex128_ND | None = None,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> np.complex128: ...
@overload  # 0d/nd T@float, keepdims=True
def logsumexp[FloatingT: npc.floating](
    a: FloatingT | onp.ToArrayND[Never, FloatingT],
    axis: AnyShape | None = None,
    b: op.Just[FloatingT] | op.Just[onp.ArrayND[FloatingT]] | op.JustFloat | op.JustInt | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[FloatingT]: ...
@overload  # 0d/nd T@complex, keepdims=True
def logsumexp[ComplexT: npc.complexfloating](
    a: ComplexT | onp.ToArrayND[Never, ComplexT],
    axis: AnyShape | None = None,
    b: op.Just[ComplexT] | op.Just[onp.ArrayND[ComplexT]] | op.JustComplex | op.JustFloat | op.JustInt | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[ComplexT]: ...
@overload  # 0d/nd +float, keepdims=True
def logsumexp(
    a: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    axis: AnyShape | None = None,
    b: onp.ToFloat64 | onp.ToFloat64_ND | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # 0d/nd ~complex, keepdims=True
def logsumexp(
    a: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: AnyShape | None = None,
    b: onp.ToComplex128 | onp.ToComplex128_ND | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 0d/nd T@float, axis=<given>
def logsumexp[FloatingT: npc.floating](
    a: FloatingT | onp.ToArrayND[Never, FloatingT],
    axis: AnyShape,
    b: op.Just[FloatingT] | op.Just[onp.ArrayND[FloatingT]] | op.JustFloat | op.JustInt | None = None,
    *,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[FloatingT] | Any: ...
@overload  # 0d/nd T@complex, axis=<given>
def logsumexp[ComplexT: npc.complexfloating](
    a: ComplexT | onp.ToArrayND[Never, ComplexT],
    axis: AnyShape,
    b: op.Just[ComplexT] | op.Just[onp.ArrayND[ComplexT]] | op.JustComplex | op.JustFloat | op.JustInt | None = None,
    *,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[ComplexT] | Any: ...
@overload  # 0d/nd +float, axis=<given>
def logsumexp(
    a: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    axis: AnyShape,
    b: onp.ToFloat64 | onp.ToFloat64_ND | None = None,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # 0d/nd ~complex, axis=<given>
def logsumexp(
    a: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: AnyShape,
    b: onp.ToComplex128 | onp.ToComplex128_ND | None = None,
    keepdims: onp.ToFalse = False,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[np.complex128] | Any: ...
@overload  # float fallback, return_sign=False
def logsumexp(
    a: onp.ToFloat | onp.ToFloatND,
    axis: AnyShape | None = None,
    b: onp.ToFloat | onp.ToFloatND | None = None,
    keepdims: bool = False,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...
@overload  # complex fallback, return_sign=False
def logsumexp(
    a: onp.ToComplex | onp.ToComplexND,
    axis: AnyShape | None = None,
    b: onp.ToComplex | onp.ToComplexND | None = None,
    keepdims: bool = False,
    return_sign: onp.ToFalse = False,
) -> onp.ArrayND[np.complex128 | Any] | Any: ...
@overload  # 0d/nd T@float, axis=None (default), keepdims=False (default), return_sign=True
def logsumexp[FloatingT: npc.floating](
    a: FloatingT | onp.ToArrayND[Never, FloatingT],
    axis: None = None,
    b: op.Just[FloatingT] | op.Just[onp.ArrayND[FloatingT]] | op.JustFloat | op.JustInt | _ToBool_D | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[FloatingT, FloatingT]: ...
@overload  # 0d/nd +float , axis=None (default), keepdims=False (default), return_sign=True
def logsumexp(
    a: onp.ToInt | onp.ToJustFloat64 | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    axis: None = None,
    b: onp.ToFloat64 | onp.ToFloat64_ND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[np.float64, np.float64]: ...
@overload  # 0d/nd ~complex, axis=None (default), keepdims=False (default), return_sign=True
def logsumexp(
    a: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: None = None,
    b: onp.ToComplex128 | onp.ToComplex128_ND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[np.float64, np.complex128]: ...
@overload  # 0d/nd ~c64, axis=None (default), keepdims=False (default), return_sign=True
def logsumexp(
    a: onp.ToJustComplex64 | onp.ToJustComplex64_ND,
    axis: None = None,
    b: onp.ToFloat | onp.ToFloatND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[np.float32, np.complex64]: ...
@overload  # 0d/nd ~c160, axis=None (default), keepdims=False (default), return_sign=True
def logsumexp(
    a: onp.ToJustCLongDouble | onp.ToJustCLongDoubleND,
    axis: None = None,
    b: onp.ToFloat | onp.ToFloatND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[np.longdouble, np.clongdouble]: ...
@overload  # 0d/nd T@floatinv, keepdims=True, return_sign=True
def logsumexp[FloatingT: npc.floating](
    a: FloatingT | onp.ToArrayND[Never, FloatingT],
    axis: AnyShape | None = None,
    b: op.Just[FloatingT] | op.Just[onp.ArrayND[FloatingT]] | op.JustFloat | op.JustInt | _ToBool_D | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[FloatingT], onp.ArrayND[FloatingT]]: ...
@overload  # 0d/nd +float, keepdims=True, return_sign=True
def logsumexp(
    a: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    axis: AnyShape | None = None,
    b: onp.ToFloat64 | onp.ToFloat64_ND | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload  # 0d/nd ~complex, keepdims=True, return_sign=True
def logsumexp(
    a: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: AnyShape | None = None,
    b: onp.ToComplex128 | onp.ToComplex128_ND | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]]: ...
@overload  # 0d/nd ~c64, keepdims=True, return_sign=True
def logsumexp(
    a: onp.ToJustComplex64 | onp.ToJustComplex64_ND,
    axis: AnyShape | None = None,
    b: onp.ToComplex | onp.ToComplexND | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]]: ...
@overload  # 0d/nd ~c160, keepdims=True, return_sign=True
def logsumexp(
    a: onp.ToJustCLongDouble | onp.ToJustCLongDoubleND,
    axis: AnyShape | None = None,
    b: onp.ToComplex | onp.ToComplexND | None = None,
    *,
    keepdims: onp.ToTrue,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.longdouble], onp.ArrayND[np.clongdouble]]: ...
@overload  # 0d/nd T@floatinv, axis=<given>, return_sign=True
def logsumexp[FloatingT: npc.floating](
    a: FloatingT | onp.ToArrayND[Never, FloatingT],
    axis: AnyShape,
    b: op.Just[FloatingT] | op.Just[onp.ArrayND[FloatingT]] | op.JustFloat | op.JustInt | _ToBool_D | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[FloatingT] | Any, onp.ArrayND[FloatingT] | Any]: ...
@overload  # 0d/nd +float, axis=<given>, return_sign=True
def logsumexp(
    a: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    axis: AnyShape,
    b: onp.ToFloat64 | onp.ToFloat64_ND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64] | Any]: ...
@overload  # 0d/nd ~complex, axis=<given>, return_sign=True
def logsumexp(
    a: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
    axis: AnyShape,
    b: onp.ToComplex128 | onp.ToComplex128_ND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.complex128] | Any]: ...
@overload  # 0d/nd ~c64, axis=<given>, return_sign=True
def logsumexp(
    a: onp.ToJustComplex64 | onp.ToJustComplex64_ND,
    axis: AnyShape,
    b: onp.ToComplex | onp.ToComplexND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float32] | Any, onp.ArrayND[np.complex64] | Any]: ...
@overload  # 0d/nd ~c160, axis=<given>, return_sign=True
def logsumexp(
    a: onp.ToJustCLongDouble | onp.ToJustCLongDoubleND,
    axis: AnyShape,
    b: onp.ToComplex | onp.ToComplexND | None = None,
    keepdims: onp.ToFalse = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.longdouble] | Any, onp.ArrayND[np.clongdouble] | Any]: ...
@overload  # float fallback, return_sign=True
def logsumexp(
    a: onp.ToFloat | onp.ToFloatND,
    axis: AnyShape | None = None,
    b: onp.ToFloat | onp.ToFloatND | None = None,
    keepdims: bool = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.float64 | Any] | Any]: ...
@overload  # complex fallback, return_sign=True
def logsumexp(
    a: onp.ToComplex | onp.ToComplexND,
    axis: AnyShape | None = None,
    b: onp.ToComplex | onp.ToComplexND | None = None,
    keepdims: bool = False,
    *,
    return_sign: onp.ToTrue,
) -> tuple[onp.ArrayND[np.float64 | Any] | Any, onp.ArrayND[np.complex128 | Any] | Any]: ...

# NOTE: keep in sync with `log_softmax`
@overload  # array API
def softmax[ArrayT: XPArray](x: ArrayT, axis: AnyShape | None = None) -> ArrayT: ...
@overload  # T
def softmax[InexactOrArrayT: npc.inexact | onp.ArrayND[npc.inexact]](
    x: InexactOrArrayT, axis: AnyShape | None = None
) -> InexactOrArrayT: ...
@overload  # 0d +float64
def softmax(x: onp.ToInt | onp.ToJustFloat64, axis: AnyShape | None = None) -> np.float64: ...
@overload  # 0d ~complex128
def softmax(x: onp.ToJustComplex128, axis: AnyShape | None = None) -> np.complex128: ...
@overload  # nd T@inexact
def softmax[InexactT: npc.inexact](x: onp.ToArrayND[Never, InexactT], axis: AnyShape | None = None) -> onp.ArrayND[InexactT]: ...
@overload  # nd +float64
def softmax(x: onp.ToIntND | onp.ToJustFloat64_ND, axis: AnyShape | None = None) -> onp.ArrayND[np.float64]: ...
@overload  # nd ~complex128
def softmax(x: onp.ToJustComplex128_ND, axis: AnyShape | None = None) -> onp.ArrayND[np.complex128]: ...
@overload  # 0d float fallback
def softmax(x: onp.ToFloat, axis: AnyShape | None = None) -> np.float64 | Any: ...
@overload  # 0d complex fallback
def softmax(x: onp.ToComplex, axis: AnyShape | None = None) -> np.complex128 | Any: ...
@overload  # nd float fallback
def softmax(x: onp.ToFloatND, axis: AnyShape | None = None) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # nd complex fallback
def softmax(x: onp.ToComplexND, axis: AnyShape | None = None) -> onp.ArrayND[np.complex128 | Any]: ...

# NOTE: keep in sync with `softmax`
@overload  # array API
def log_softmax[ArrayT: XPArray](x: ArrayT, axis: AnyShape | None = None) -> ArrayT: ...
@overload  # T
def log_softmax[InexactOrArrayT: npc.inexact | onp.ArrayND[npc.inexact]](
    x: InexactOrArrayT, axis: AnyShape | None = None
) -> InexactOrArrayT: ...
@overload  # 0d +float64
def log_softmax(x: onp.ToInt | onp.ToJustFloat64, axis: AnyShape | None = None) -> np.float64: ...
@overload  # 0d ~complex128
def log_softmax(x: onp.ToJustComplex128, axis: AnyShape | None = None) -> np.complex128: ...
@overload  # nd T@inexact
def log_softmax[InexactT: npc.inexact](
    x: onp.ToArrayND[Never, InexactT], axis: AnyShape | None = None
) -> onp.ArrayND[InexactT]: ...
@overload  # nd +float64
def log_softmax(x: onp.ToIntND | onp.ToJustFloat64_ND, axis: AnyShape | None = None) -> onp.ArrayND[np.float64]: ...
@overload  # nd ~complex128
def log_softmax(x: onp.ToJustComplex128_ND, axis: AnyShape | None = None) -> onp.ArrayND[np.complex128]: ...
@overload  # 0d float fallback
def log_softmax(x: onp.ToFloat, axis: AnyShape | None = None) -> np.float64 | Any: ...
@overload  # 0d complex fallback
def log_softmax(x: onp.ToComplex, axis: AnyShape | None = None) -> np.complex128 | Any: ...
@overload  # nd float fallback
def log_softmax(x: onp.ToFloatND, axis: AnyShape | None = None) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # nd complex fallback
def log_softmax(x: onp.ToComplexND, axis: AnyShape | None = None) -> onp.ArrayND[np.complex128 | Any]: ...
