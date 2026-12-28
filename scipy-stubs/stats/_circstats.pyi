# NOTE: mypy incorrectly sees disjoint dtypes as overlapping on numpy>=2.6
# mypy: disable-error-code=overload-overlap
from collections.abc import Sequence
from typing import Any, Generic, Literal, Never, SupportsIndex, final, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._typing import NanPolicy
from scipy._typing import XPArray

__all__ = ["circmean", "circmedian", "circstd", "circvar", "directional_stats"]

###

_DirectionT_co = TypeVar(
    "_DirectionT_co", bound=onp.ArrayND[npc.inexact] | XPArray, default=onp.ArrayND[np.float64 | Any], covariant=True
)
_LengthT_co = TypeVar(
    "_LengthT_co", bound=npc.floating | onp.ArrayND[npc.floating] | XPArray, default=onp.ArrayND[np.float64 | Any], covariant=True
)

type _AsF64 = op.Just[float] | int | npc.integer
type _AsF64_ND = onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool]
type _PyFloatOr[T] = op.Just[float] | int | op.Just[T]
type _CircularConvention = Literal["arc-distance", "bisecting", "geometric"]
type _JustAnyShape = tuple[Never, Never, Never, Never]  # workaround for https://github.com/microsoft/pyright/issues/10232

###

@final
class DirectionalStats(Generic[_DirectionT_co, _LengthT_co]):
    mean_direction: _DirectionT_co
    mean_resultant_length: _LengthT_co

    def __init__(self, /, mean_direction: _DirectionT_co, mean_resultant_length: _LengthT_co) -> None: ...

# NOTE: we assume that explicitly passing `axis` implies that the input is >1d; for 1d input this returns a scalar
@overload  # array API
def circmedian[ArrayT: XPArray](
    sample: ArrayT,
    *,
    convention: _CircularConvention = "arc-distance",
    high: onp.ToFloat = 6.283_185_307_179_586,
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # T:f32|f64, axis=None (default)
def circmedian[FloatT: np.float32 | np.float64](
    sample: FloatT | onp.ArrayND[FloatT],
    *,
    convention: _CircularConvention = "arc-distance",
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def circmedian[FloatT: np.float32 | np.float64](
    sample: FloatT | onp.ArrayND[FloatT],
    *,
    convention: _CircularConvention = "arc-distance",
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def circmedian(
    sample: _AsF64 | _AsF64_ND,
    *,
    convention: _CircularConvention = "arc-distance",
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def circmedian(
    sample: _AsF64 | _AsF64_ND,
    *,
    convention: _CircularConvention = "arc-distance",
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # axis=None (default), fallback
def circmedian(
    sample: onp.ToFloat | onp.ToFloatND,
    *,
    convention: _CircularConvention = "arc-distance",
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # fallback
def circmedian(
    sample: onp.ToFloat | onp.ToFloatND,
    *,
    convention: _CircularConvention = "arc-distance",
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...

# NOTE: we assume that explicitly passing `axis` implies that the input is >1d; for 1d input this returns a scalar
@overload  # array API
def circmean[ArrayT: XPArray](
    samples: ArrayT,
    high: onp.ToFloat = 6.283_185_307_179_586,
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # T:f32|f64, axis=None (default)
def circmean[FloatT: np.float32 | np.float64](
    samples: FloatT | onp.ArrayND[FloatT],
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def circmean[FloatT: np.float32 | np.float64](
    samples: FloatT | onp.ArrayND[FloatT],
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def circmean(
    samples: _AsF64 | _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def circmean(
    samples: _AsF64 | _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # axis=None (default), fallback
def circmean(
    samples: onp.ToFloat | onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # fallback
def circmean(
    samples: onp.ToFloat | onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...

# NOTE: we assume that explicitly passing `axis` implies that the input is >1d; for 1d input this returns a scalar
@overload  # array API
def circvar[ArrayT: XPArray](
    samples: ArrayT,
    high: onp.ToFloat = 6.283_185_307_179_586,
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # T:f32|f64, axis=None (default)
def circvar[FloatT: np.float32 | np.float64](
    samples: FloatT | onp.ArrayND[FloatT],
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def circvar[FloatT: np.float32 | np.float64](
    samples: FloatT | onp.ArrayND[FloatT],
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def circvar(
    samples: _AsF64 | _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def circvar(
    samples: _AsF64 | _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # axis=None (default), fallback
def circvar(
    samples: onp.ToFloat | onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # fallback
def circvar(
    samples: onp.ToFloat | onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...

# NOTE: we assume that explicitly passing `axis` implies that the input is >1d; for 1d input this returns a scalar
@overload  # array API
def circstd[ArrayT: XPArray](
    samples: ArrayT,
    high: onp.ToFloat = 6.283_185_307_179_586,
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # T:f32|f64, axis=None (default)
def circstd[FloatT: np.float32 | np.float64](
    samples: FloatT | onp.ArrayND[FloatT],
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[False] = False,
) -> FloatT: ...
@overload  # T:f32|f64, keepdims=True
def circstd[FloatT: np.float32 | np.float64](
    samples: FloatT | onp.ArrayND[FloatT],
    high: _PyFloatOr[FloatT] = 6.283_185_307_179_586,  # 2 * pi
    low: _PyFloatOr[FloatT] = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT]: ...
@overload  # ~f64, axis=None (default)
def circstd(
    samples: _AsF64 | _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # ~f64, keepdims=True
def circstd(
    samples: _AsF64 | _AsF64_ND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64]: ...
@overload  # axis=None (default), fallback
def circstd(
    samples: onp.ToFloat | onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # fallback
def circstd(
    samples: onp.ToFloat | onp.ToFloatND,
    high: onp.ToFloat = 6.283_185_307_179_586,  # 2 * pi
    low: onp.ToFloat = 0,
    axis: SupportsIndex | tuple[int, ...] | None = None,
    nan_policy: NanPolicy = "propagate",
    *,
    normalize: bool = False,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...

# NOTE: `?d` input can be 2d (0d length), but `Nd` input is mostly >3d (>0d length)
@overload  # array API
def directional_stats[ArrayT: XPArray](
    samples: ArrayT, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[ArrayT, ArrayT]: ...
@overload  # ?d +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.ArrayND[ScalarT, _JustAnyShape] | Sequence[onp.ArrayND[ScalarT, _JustAnyShape]],
    *,
    axis: SupportsIndex = 0,
    normalize: bool = True,
) -> DirectionalStats[onp.ArrayND[ScalarT], ScalarT | Any]: ...
@overload  # ?d +integer
def directional_stats(
    samples: onp.ArrayND[npc.integer | np.bool, _JustAnyShape] | Sequence[onp.ArrayND[npc.integer | np.bool, _JustAnyShape]],
    *,
    axis: SupportsIndex = 0,
    normalize: bool = True,
) -> DirectionalStats[onp.ArrayND[np.float64], np.float64 | Any]: ...
@overload  # ?d ~c128
def directional_stats(
    samples: onp.ArrayND[npc.complexfloating128, _JustAnyShape] | Sequence[onp.ArrayND[npc.complexfloating128, _JustAnyShape]],
    *,
    axis: SupportsIndex = 0,
    normalize: bool = True,
) -> DirectionalStats[onp.ArrayND[np.complex128], np.float64 | Any]: ...
@overload  # ?d ~c64
def directional_stats(
    samples: onp.ArrayND[npc.complexfloating64, _JustAnyShape] | Sequence[onp.ArrayND[npc.complexfloating64, _JustAnyShape]],
    *,
    axis: SupportsIndex = 0,
    normalize: bool = True,
) -> DirectionalStats[onp.ArrayND[np.complex64], np.float32 | Any]: ...
@overload  # ?d ~c160
def directional_stats(
    samples: onp.ArrayND[npc.complexfloating160, _JustAnyShape] | Sequence[onp.ArrayND[npc.complexfloating160, _JustAnyShape]],
    *,
    axis: SupportsIndex = 0,
    normalize: bool = True,
) -> DirectionalStats[onp.ArrayND[np.clongdouble], np.longdouble | Any]: ...
@overload  # 2d +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.ToArrayStrict2D[ScalarT, ScalarT], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[ScalarT], ScalarT]: ...
@overload  # 2d +f64
def directional_stats(
    samples: onp.ToArrayStrict2D[float, npc.integer | np.bool], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.float64], np.float64]: ...
@overload  # 2d ~c128
def directional_stats(
    samples: onp.ToJustComplex128Strict2D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.complex128], np.float64]: ...
@overload  # 2d ~c64
def directional_stats(
    samples: onp.ToJustComplex64Strict2D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.complex64], np.float32]: ...
@overload  # 2d ~c160
def directional_stats(
    samples: onp.ToJustCLongDoubleStrict2D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array1D[np.clongdouble], np.longdouble]: ...
@overload  # 3d +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.ToArrayStrict3D[ScalarT, ScalarT], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[ScalarT], onp.Array1D[ScalarT]]: ...
@overload  # 3d +f64
def directional_stats(
    samples: onp.ToArrayStrict3D[float, npc.integer | np.bool], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.float64], onp.Array1D[np.float64]]: ...
@overload  # 3d ~c128
def directional_stats(
    samples: onp.ToJustComplex128Strict3D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.complex128], onp.Array1D[np.float64]]: ...
@overload  # 3d ~c64
def directional_stats(
    samples: onp.ToJustComplex64Strict3D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.complex64], onp.Array1D[np.float32]]: ...
@overload  # 3d ~c160
def directional_stats(
    samples: onp.ToJustCLongDoubleStrict3D, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.Array2D[np.clongdouble], onp.Array1D[np.longdouble]]: ...
@overload  # Nd +T@floating
def directional_stats[ScalarT: npc.floating](
    samples: onp.ToArrayND[ScalarT, ScalarT], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[ScalarT], onp.ArrayND[ScalarT] | Any]: ...
@overload  # Nd +f64
def directional_stats(
    samples: onp.ToArrayND[float, npc.integer | np.bool], *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.float64], onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~c128
def directional_stats(
    samples: onp.ToJustComplex128_ND, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.complex128], onp.ArrayND[np.float64] | Any]: ...
@overload  # Nd ~c64
def directional_stats(
    samples: onp.ToJustComplex64_ND, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.complex64], onp.ArrayND[np.float32] | Any]: ...
@overload  # Nd ~c160
def directional_stats(
    samples: onp.ToJustCLongDoubleND, *, axis: SupportsIndex = 0, normalize: bool = True
) -> DirectionalStats[onp.ArrayND[np.clongdouble], onp.ArrayND[np.longdouble] | Any]: ...
