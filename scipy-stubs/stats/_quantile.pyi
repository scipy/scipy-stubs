from typing import Any, Literal, Never, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._typing import NanPolicy
from scipy._typing import XPArray

###

type _QuantileMethod = Literal[
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",  # default
    "median_unbiased",
    "normal_unbiased",
]
type _QuantileMethodAll = _QuantileMethod | Literal["harrell-davis", "round_outward", "round_inward", "round_nearest"]

type _JustND = tuple[Never, Never, Never, Never]

###

# NOTE: There is a false positive `overload-overlap` mypy error for `quantile` that only occurs with `numpy<2.2`
# mypy: disable-error-code=overload-overlap

# NOTE: And of course, Pyright reports a different overload error (obvously a false positive) for `estimated_cdf` on `numpy<2.1`
# pyright: reportOverlappingOverload=false

@overload  # array API
def quantile[ArrayT: XPArray](
    x: ArrayT,
    p: XPArray | op.Just[float],
    *,
    method: _QuantileMethodAll = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
    weights: XPArray | None = None,
) -> ArrayT: ...
@overload  # ?d T, 0d float  (workaround)
def quantile[FloatT: npc.floating](
    x: onp.ArrayND[FloatT, _JustND],
    p: op.Just[float],
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: None = None,
) -> FloatT | Any: ...
@overload  # ?d, 0d  (workaround)
def quantile(
    x: onp.ArrayND[npc.floating | npc.integer, _JustND],
    p: onp.ToJustFloat,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: onp.ToFloatND | None = None,
) -> np.float64 | Any: ...
@overload  # 1d T, 0d float
def quantile[FloatT: npc.floating](
    x: onp.ToArrayStrict1D[FloatT, FloatT],
    p: op.Just[float],
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: None = None,
) -> FloatT: ...
@overload  # 1d, 0d
def quantile(
    x: onp.ToArrayStrict1D[float, npc.integer | npc.floating64],
    p: onp.ToJustFloat64,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: onp.ToFloatStrict1D | None = None,
) -> np.float64: ...
@overload  # 2d T, 0d float
def quantile[FloatT: npc.floating](
    x: onp.ToArrayStrict2D[FloatT, FloatT],
    p: op.Just[float],
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: None = None,
) -> onp.Array1D[FloatT]: ...
@overload  # 2d, 0d
def quantile(
    x: onp.ToArrayStrict2D[float, npc.integer | npc.floating64],
    p: onp.ToJustFloat64,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: onp.ToFloatStrict1D | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # 3d T, 0d float
def quantile[FloatT: npc.floating](
    x: onp.ToArrayStrict3D[FloatT, FloatT],
    p: op.Just[float],
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: None = None,
) -> onp.Array2D[FloatT]: ...
@overload  # 3d, 0d
def quantile(
    x: onp.ToArrayStrict3D[float, npc.integer | npc.floating64],
    p: onp.ToJustFloat64,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: onp.ToFloatStrict1D | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd, >0d
def quantile(
    x: onp.ToFloatND,
    p: onp.ToJustFloatND,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
    weights: onp.ToFloatND | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # axis=None, ?d T, 0d float
def quantile[FloatT: npc.floating](
    x: onp.ToArrayND[FloatT, FloatT],
    p: op.Just[float],
    *,
    method: _QuantileMethodAll = "linear",
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: None = None,
) -> FloatT: ...
@overload  # axis=None, ?d +f64, 0d float
def quantile(
    x: onp.ToArrayND[float, npc.integer | npc.floating64],
    p: onp.ToJustFloat,
    *,
    method: _QuantileMethodAll = "linear",
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
    weights: onp.ToFloatND | None = None,
) -> np.float64: ...
@overload  # keepdims=True, ?d T, 0d float
def quantile[FloatT: npc.floating, ShapeT: tuple[int, ...]](
    x: onp.ArrayND[FloatT, ShapeT],
    p: op.Just[float],
    *,
    method: _QuantileMethodAll = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
    weights: None = None,
) -> onp.ArrayND[FloatT, ShapeT]: ...
@overload  # keepdims=True, ?d +f64
def quantile(
    x: onp.ToArrayND[float, npc.integer | npc.floating64],
    p: onp.ToJustFloat | onp.ToJustFloatND,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
    weights: onp.ToFloatND | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # keepdims=True
def quantile(
    x: onp.ToFloatND,
    p: onp.ToJustFloat | onp.ToJustFloatND,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
    weights: onp.ToFloatND | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # ?d, 0d  (fallback)
def quantile(
    x: onp.ToFloatND,
    p: onp.ToJustFloat,
    *,
    method: _QuantileMethodAll = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
    weights: onp.ToFloatND | None = None,
) -> np.float64 | Any: ...

#
@overload  # array API
def estimated_cdf[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray | op.Just[float] | op.JustInt,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
) -> ArrayT: ...
@overload  # ?d T, 0d float (workaround)
def estimated_cdf[FloatT: npc.floating](
    x: onp.ArrayND[FloatT, _JustND],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> FloatT | Any: ...
@overload  # ?d +f64, 0d float (workaround)
def estimated_cdf(
    x: onp.ArrayND[npc.integer | npc.floating64, _JustND],
    y: float | npc.integer,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> np.float64 | Any: ...
@overload  # 1d T, 0d float
def estimated_cdf[FloatT: npc.floating](
    x: onp.ToArrayStrict1D[FloatT, FloatT],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> FloatT: ...
@overload  # 1d +f64, 0d float
def estimated_cdf(
    x: onp.ToArrayStrict1D[float, npc.integer | npc.floating64],
    y: float | npc.integer,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> np.float64: ...
@overload  # 1d +f64, 0d float, keepdims=True
def estimated_cdf(
    x: onp.ToArrayStrict1D[float, npc.integer],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.Array1D[np.float64]: ...
@overload  # 2d T, 0d float
def estimated_cdf[FloatT: npc.floating](
    x: onp.ToArrayStrict2D[FloatT, FloatT],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> onp.Array1D[FloatT]: ...
@overload  # 2d +f64, 0d float
def estimated_cdf(
    x: onp.ToArrayStrict2D[float, npc.integer | npc.floating64],
    y: float | npc.integer,
    *,
    method: _QuantileMethod = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d +f64, 0d float, keepdims=True
def estimated_cdf(
    x: onp.ToArrayStrict2D[float, npc.integer],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.Array2D[np.float64]: ...
@overload  # 3d T, 0d float
def estimated_cdf[FloatT: npc.floating](
    x: onp.ToArrayStrict3D[FloatT, FloatT],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> onp.Array2D[FloatT]: ...
@overload  # 3d +f64, 0d float
def estimated_cdf(
    x: onp.ToArrayStrict3D[float, npc.integer | npc.floating64],
    y: float | npc.integer,
    *,
    method: _QuantileMethod = "linear",
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # 3d +f64, 0d float, keepdims=True
def estimated_cdf(
    x: onp.ToArrayStrict3D[float, npc.integer],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.Array3D[np.float64]: ...
@overload  # Nd, 0d float, axis=None
def estimated_cdf(
    x: onp.ToFloatND,
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> np.float64 | Any: ...
@overload  # Nd T, 0d float
def estimated_cdf[FloatT: npc.floating](
    x: onp.ToArrayND[FloatT, FloatT],
    y: float,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> onp.ArrayND[FloatT] | Any: ...
@overload  # Nd +f64, 0d float
def estimated_cdf(
    x: onp.ToArrayND[float, npc.integer | npc.floating64],
    y: float | npc.integer,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[False] | None = None,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd T, 0d float, keepdims=True
def estimated_cdf[FloatT: npc.floating, ShapeT: tuple[int, ...]](
    x: onp.ArrayND[FloatT, ShapeT],
    y: float | onp.SequenceND[float],
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[FloatT, ShapeT]: ...
@overload  # Nd ^f64, Nd ^f64
def estimated_cdf(
    x: onp.ToArrayND[float, np.float64 | npc.integer],
    y: onp.ToArrayND[float, np.float64 | npc.integer],
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd +f64, Nd ~f64
def estimated_cdf(
    x: onp.ToFloat64_ND,
    y: onp.ToArrayND[float, npc.floating64],
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~f64, Nd +f64
def estimated_cdf(
    x: onp.ToArrayND[float, npc.floating64],
    y: onp.ToFloat64_ND,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd float, Nd T
def estimated_cdf[FloatT: npc.floating](
    x: onp.ToArrayND[float, FloatT],
    y: op.Just[onp.ArrayND[FloatT]],
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
) -> onp.ArrayND[FloatT]: ...
@overload  # Nd +floating, Nd +floating  (fallback)
def estimated_cdf(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # Nd +floating, 0d +floating, keepdims=True  (fallback)
def estimated_cdf(
    x: onp.ToFloatND,
    y: onp.ToFloat,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # Nd +floating, 0d +floating  (fallback)
def estimated_cdf(
    x: onp.ToFloatND,
    y: onp.ToFloat,
    *,
    method: _QuantileMethod = "linear",
    axis: int | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool | None = None,
) -> np.float64 | Any: ...
