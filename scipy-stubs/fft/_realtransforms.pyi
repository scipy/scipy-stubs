from typing import Any, SupportsIndex, overload

import numpy as np
import numpy_typing_compat as nptc
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._typing import DCTType, NormalizationMode
from scipy._typing import AnyShape, XPArray

__all__ = ["dct", "dctn", "dst", "dstn", "idct", "idctn", "idst", "idstn"]

###

# workaround for a strange bug in pyright's overlapping overload detection with `numpy<2.1`
type _WorkaroundForPyright = tuple[int] | tuple[Any, ...]

type _ToIntOrND = onp.ToInt | onp.ToIntND
type _AsComplex128ND = onp.SequenceND[list[complex] | op.JustComplex | npc.complexfloating128] | list[complex]
type _InexactND = onp.ArrayND[np.float64 | Any, _WorkaroundForPyright]

###
# NOTE: These have (almost) identical signatures, so be sure to keep them in sync.

@overload  # array API
def dctn[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def dctn[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def dctn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def dctn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def dctn(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def dctn(
    x: _AsComplex128ND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def dctn(
    x: onp.ToComplexND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> _InexactND: ...

#
@overload  # array API
def idctn[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def idctn[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def idctn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def idctn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def idctn(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def idctn(
    x: _AsComplex128ND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def idctn(
    x: onp.ToComplexND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> _InexactND: ...

#
@overload  # array API
def dstn[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def dstn[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def dstn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def dstn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def dstn(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def dstn(
    x: _AsComplex128ND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def dstn(
    x: onp.ToComplexND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> _InexactND: ...

#
@overload  # array API
def idstn[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def idstn[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def idstn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def idstn[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def idstn(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def idstn(
    x: _AsComplex128ND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def idstn(
    x: onp.ToComplexND,
    type: DCTType = 2,
    s: _ToIntOrND | None = None,
    axes: AnyShape | None = None,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    *,
    orthogonalize: bool | None = None,
) -> _InexactND: ...

#
@overload  # array API
def dct[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def dct[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def dct[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def dct[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def dct(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def dct(
    x: _AsComplex128ND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def dct(
    x: onp.ToComplexND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> _InexactND: ...

#
@overload  # array API
def idct[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def idct[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def idct[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def idct[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def idct(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def idct(
    x: _AsComplex128ND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def idct(
    x: onp.ToComplexND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> _InexactND: ...

#
@overload  # array API
def dst[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def dst[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def dst[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def dst[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def dst(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def dst(
    x: _AsComplex128ND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def dst(
    x: onp.ToComplexND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> _InexactND: ...

#
@overload  # array API
def idst[ArrayT: XPArray](
    x: ArrayT,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> ArrayT: ...
@overload
def idst[ShapeT: tuple[int, ...], DTypeT: np.dtype[np.float32 | np.float64 | npc.floating80 | npc.complexfloating]](
    x: nptc.CanArray[ShapeT, DTypeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload
def idst[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[npc.integer | np.bool, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def idst[ShapeT: tuple[int, ...]](
    x: onp.CanArrayND[np.float16, ShapeT],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.Array[ShapeT, np.float32]: ...
@overload
def idst(
    x: onp.SequenceND[float],
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload
def idst(
    x: _AsComplex128ND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload
def idst(
    x: onp.ToComplexND,
    type: DCTType = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: NormalizationMode | None = None,
    overwrite_x: bool = False,
    workers: SupportsIndex | None = None,
    orthogonalize: bool | None = None,
) -> _InexactND: ...
