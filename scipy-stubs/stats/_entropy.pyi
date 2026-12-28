from typing import Any, Literal, Never, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._typing import NanPolicy
from scipy._typing import XPArray

__all__ = ["differential_entropy", "entropy"]

###

type _AsF32 = np.float16 | np.float32
type _AsF64 = np.float64 | npc.integer | np.bool
type _AsF64NoI16 = np.float64 | npc.integer64 | npc.integer32
type _ToInt16 = npc.integer16 | npc.integer8 | np.bool
type _ToPyFloat = op.Just[float] | int

type _DifferentialMethod = Literal["vasicek", "van es", "ebrahimi", "correa", "auto"]

type _JustAnyShape = tuple[Never, Never, Never, Never]  # workaround for https://github.com/microsoft/pyright/issues/10232

type _ToArrayMaxND[ScalarT: npc.number | np.bool, PyScalarT] = onp.ToArrayND[PyScalarT, ScalarT] | PyScalarT | ScalarT
type _ToArrayMax1D[ScalarT: npc.number | np.bool, PyScalarT] = onp.ToArrayStrict1D[PyScalarT, ScalarT] | PyScalarT | ScalarT
type _ToArrayMax2D[ScalarT: npc.number | np.bool, PyScalarT] = (
    onp.ToArrayStrict2D[PyScalarT, ScalarT] | _ToArrayMax1D[ScalarT, PyScalarT]
)
type _ToArrayMax3D[ScalarT: npc.number | np.bool, PyScalarT] = (
    onp.ToArrayStrict3D[PyScalarT, ScalarT] | _ToArrayMax2D[ScalarT, PyScalarT]
)

type _ToF64MaxND = onp.ToArrayND[float, _AsF64NoI16] | _AsF64NoI16
type _ToF64Max1D = onp.ToArrayStrict1D[float, _AsF64NoI16] | _AsF64NoI16
type _ToF64Max2D = onp.ToArrayStrict2D[float, _AsF64NoI16] | _ToF64Max1D
type _ToF64Max3D = onp.ToArrayStrict3D[float, _AsF64NoI16] | _ToF64Max2D

###

# NOTE: The (many) [overload-overlap] mypy errors in `entropy` are false positives, so we instead rely on pyright for this.
# mypy: disable-error-code=overload-overlap

# NOTE: in practice, `?d` input is mostly 1d (0d result), and `Nd` is mostly >3d input or a tuple `axis` (>0d result)
@overload  # array API
def entropy[ArrayT: XPArray](
    pk: ArrayT,
    qk: XPArray | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d float64 | int  (workaround)
def entropy(
    pk: onp.ArrayND[_AsF64, _JustAnyShape],
    qk: onp.ToFloat64_ND | onp.ToFloat64 | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # ?d float32 | float16  (workaround)
def entropy(
    pk: onp.ArrayND[_AsF32, _JustAnyShape],
    qk: _ToArrayMaxND[_AsF32 | _ToInt16, np.float32] | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float32 | Any: ...
@overload  # Nd int16 | int8 | bool, Nd float32 | float16 -> 0d float32 | Nd float32
def entropy(
    pk: onp.ArrayND[_ToInt16],
    qk: _ToArrayMaxND[_AsF32, np.float32],
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float32] | Any: ...
@overload  # nd float64 | int, axis=None (positional) -> 0d float64
def entropy(
    pk: _ToArrayMaxND[_AsF64, float],
    qk: onp.ToFloat64_ND | onp.ToFloat64 | None,
    base: onp.ToFloat | None,
    axis: None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload
def entropy(
    pk: onp.ToFloat64_ND | onp.ToFloat64,
    qk: _ToF64MaxND,
    base: onp.ToFloat | None,
    axis: None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # nd float64 | int, axis=None (keyword) -> 0d float64
def entropy(
    pk: _ToArrayMaxND[_AsF64, float],
    qk: onp.ToFloat64_ND | onp.ToFloat64 | None = None,
    base: onp.ToFloat | None = None,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload
def entropy(
    pk: onp.ToFloat64_ND | onp.ToFloat64,
    qk: _ToF64MaxND,
    base: onp.ToFloat | None = None,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # 0d or 1d float64 | int -> 0d float64
def entropy(
    pk: _ToArrayMax1D[_AsF64, float],
    qk: onp.ToFloat64Strict1D | onp.ToFloat64 | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload
def entropy(
    pk: onp.ToFloat64 | onp.ToFloat64Strict1D,
    qk: _ToF64Max1D,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # 2d float64 | int -> 1d float64
def entropy(
    pk: onp.ToArrayStrict2D[float, _AsF64],
    qk: onp.ToFloat64Strict2D | onp.ToFloat64Strict1D | onp.ToFloat64 | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload
def entropy(
    pk: onp.ToFloat64Strict2D | onp.ToFloat64Strict1D | onp.ToFloat64,
    qk: onp.ToArrayStrict2D[float, _AsF64NoI16],
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload
def entropy(
    pk: _ToArrayMax2D[_AsF64, float],
    qk: onp.ToFloat64Strict2D,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload
def entropy(
    pk: onp.ToFloat64Strict2D,
    qk: _ToF64Max2D,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 3d float64 | int -> 2d float64
def entropy(
    pk: onp.ToArrayStrict3D[float, _AsF64],
    qk: onp.ToFloat64Strict3D | onp.ToFloat64Strict2D | onp.ToFloat64Strict1D | onp.ToFloat64 | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload
def entropy(
    pk: onp.ToFloat64Strict3D | onp.ToFloat64Strict2D | onp.ToFloat64Strict1D | onp.ToFloat64,
    qk: onp.ToArrayStrict3D[float, _AsF64NoI16],
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload
def entropy(
    pk: _ToArrayMax3D[_AsF64, float],
    qk: onp.ToFloat64Strict3D,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload
def entropy(
    pk: onp.ToFloat64Strict3D,
    qk: _ToF64Max3D,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd float64 | int, keepdims=True -> Nd float64
def entropy(
    pk: _ToArrayMaxND[_AsF64, float],
    qk: onp.ToFloat64_ND | onp.ToFloat64 | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload
def entropy(
    pk: onp.ToFloat64_ND | onp.ToFloat64,
    qk: _ToF64MaxND,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd float64 | int -> 0d float64 | Nd float64
def entropy(
    pk: _ToArrayMaxND[_AsF64, float],
    qk: onp.ToFloat64_ND | onp.ToFloat64 | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload
def entropy(
    pk: onp.ToFloat64_ND | onp.ToFloat64,
    qk: _ToF64MaxND,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd float32 | float16, axis=None (positional) -> 0d float32
def entropy(
    pk: _ToArrayMaxND[_AsF32, np.float32],
    qk: _ToArrayMaxND[_AsF32 | _ToInt16, np.float32] | _ToPyFloat | None,
    base: onp.ToFloat | None,
    axis: None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float32: ...
@overload  # Nd float32 | float16, axis=None (keyword) -> 0d float32
def entropy(
    pk: _ToArrayMaxND[_AsF32, np.float32],
    qk: _ToArrayMaxND[_AsF32 | _ToInt16, np.float32] | _ToPyFloat | None = None,
    base: onp.ToFloat | None = None,
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float32: ...
@overload  # 1d float32 | float16 -> 0d float32
def entropy(
    pk: _ToArrayMax1D[_AsF32, np.float32],
    qk: _ToArrayMax1D[_AsF32 | _ToInt16, np.float32] | _ToPyFloat | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float32: ...
@overload  # 2d float32 | float16 -> 1d float32
def entropy(
    pk: onp.ToArrayStrict2D[np.float32, _AsF32],
    qk: _ToArrayMax2D[_AsF32 | _ToInt16, np.float32] | _ToPyFloat | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float32]: ...
@overload
def entropy(
    pk: _ToArrayMax2D[_AsF32, np.float32],
    qk: onp.ToArrayStrict2D[np.float32, _AsF32 | _ToInt16],
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float32]: ...
@overload  # 3d float32 | float16 -> 2d float32
def entropy(
    pk: onp.ToArrayStrict3D[np.float32, _AsF32],
    qk: _ToArrayMax3D[_AsF32 | _ToInt16, np.float32] | _ToPyFloat | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.float32]: ...
@overload
def entropy(
    pk: _ToArrayMax3D[_AsF32, np.float32],
    qk: onp.ToArrayStrict3D[np.float32, _AsF32 | _ToInt16],
    base: onp.ToFloat | None = None,
    axis: int = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.float32]: ...
@overload  # Nd float32 | float16, keepdims=True -> Nd float32
def entropy(
    pk: _ToArrayMaxND[_AsF32, np.float32],
    qk: _ToArrayMaxND[_AsF32 | _ToInt16, np.float32] | _ToPyFloat | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float32]: ...
@overload  # Nd float32 | float16 -> 0d float32 | Nd float32
def entropy(
    pk: _ToArrayMaxND[_AsF32, np.float32],
    qk: _ToArrayMaxND[_AsF32 | _ToInt16, np.float32] | _ToPyFloat | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float32] | Any: ...
@overload  # fallback
def entropy(
    pk: onp.ToFloat64 | onp.ToFloat64_ND,
    qk: onp.ToFloat64 | onp.ToFloat64_ND | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...

#
# NOTE: in practice, `?d` input is mostly 1d (0d result), and `Nd` is mostly >3d input or a tuple `axis` (>0d result)
@overload  # array API
def differential_entropy[ArrayT: XPArray](
    values: ArrayT,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # ?d known inexact dtype  (workaround)
def differential_entropy[InexactT: npc.inexact](
    values: onp.ArrayND[InexactT, _JustAnyShape],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> InexactT | Any: ...
@overload  # ?d +integer  (workaround)
def differential_entropy(
    values: onp.ArrayND[npc.integer | np.bool, _JustAnyShape],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # Nd known inexact dtype, axis=None
def differential_entropy[InexactT: npc.inexact](
    values: _ToArrayMaxND[InexactT, InexactT],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: None,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> InexactT: ...
@overload  # 0d or 1d known inexact dtype
def differential_entropy[InexactT: npc.inexact](
    values: _ToArrayMax1D[InexactT, InexactT],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> InexactT: ...
@overload  # 2d known inexact dtype
def differential_entropy[InexactT: npc.inexact](
    values: onp.ToArrayStrict2D[InexactT, InexactT],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[InexactT]: ...
@overload  # 2d known inexact dtype
def differential_entropy[InexactT: npc.inexact](
    values: onp.ToArrayStrict3D[InexactT, InexactT],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[InexactT]: ...
@overload  # Nd known inexact dtype, keepdims=True
def differential_entropy[InexactT: npc.inexact](
    values: onp.ToArrayND[InexactT, InexactT],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[InexactT]: ...
@overload  # Nd known inexact dtype
def differential_entropy[InexactT: npc.inexact](
    values: onp.ToArrayND[InexactT, InexactT],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[InexactT] | Any: ...
@overload  # Nd float64 | +integer, axis=None
def differential_entropy(
    values: _ToArrayMaxND[_AsF64, float],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: None,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # 0d or 1d float64 | +integer
def differential_entropy(
    values: _ToArrayMax1D[_AsF64, float],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # 2d float64 | +integer
def differential_entropy(
    values: onp.ToArrayStrict2D[float, _AsF64],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 3d float64 | +integer
def differential_entropy(
    values: onp.ToArrayStrict3D[float, _AsF64],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd float64 | +integer, keepdims=True
def differential_entropy(
    values: _ToArrayMaxND[_AsF64, float],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd float64 | +integer
def differential_entropy(
    values: _ToArrayMaxND[_AsF64, float],
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd ~complex, axis=None
def differential_entropy(
    values: onp.ToJustComplex128_ND | onp.ToJustComplex128,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: None,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.complex128: ...
@overload  # 0d or 1d ~complex
def differential_entropy(
    values: onp.ToJustComplex128Strict1D | onp.ToJustComplex128,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.complex128: ...
@overload  # 2d ~complex
def differential_entropy(
    values: onp.ToJustComplex128Strict2D,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # 3d ~complex
def differential_entropy(
    values: onp.ToJustComplex128Strict3D,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd ~complex, keepdims=True
def differential_entropy(
    values: onp.ToJustComplex128_ND | onp.ToJustComplex128,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~complex
def differential_entropy(
    values: onp.ToJustComplex128_ND | onp.ToJustComplex128,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.complex128] | Any: ...
@overload  # floating fallback, keepdims=True
def differential_entropy(
    values: onp.ToFloatND | onp.ToFloat,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # floating fallback
def differential_entropy(
    values: onp.ToFloatND | onp.ToFloat,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float64 | Any] | Any: ...
@overload  # inexact fallback, keepdims=True
def differential_entropy(
    values: onp.ToComplexND | onp.ToComplex,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.complex128 | Any]: ...
@overload  # inexact fallback
def differential_entropy(
    values: onp.ToComplexND | onp.ToComplex,
    *,
    window_length: onp.ToInt | None = None,
    base: onp.ToFloat | None = None,
    axis: int | tuple[int, ...] | None = 0,
    method: _DifferentialMethod = "auto",
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.complex128 | Any] | Any: ...
