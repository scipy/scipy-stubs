from collections.abc import Callable, Sequence
from typing import Any, Literal, Never, overload
from typing_extensions import deprecated

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

__all__ = [
    "braycurtis",
    "canberra",
    "cdist",
    "chebyshev",
    "cityblock",
    "correlation",
    "cosine",
    "dice",
    "directed_hausdorff",
    "euclidean",
    "hamming",
    "is_valid_dm",
    "is_valid_y",
    "jaccard",
    "jensenshannon",
    "mahalanobis",
    "minkowski",
    "num_obs_dm",
    "num_obs_y",
    "pdist",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalsneath",
    "sqeuclidean",
    "squareform",
    "yule",
]

type _MetricName = Literal[
    "braycurtis",
    "canberra",
    "chebychev",
    "chebyshev",
    "cheby",
    "cheb",
    "ch",
    "cityblock",
    "cblock",
    "cb",
    "c",
    "correlation",
    "co",
    "cosine",
    "cos",
    "dice",
    "euclidean",
    "euclid",
    "eu",
    "e",
    "hamming",
    "hamm",
    "ha",
    "h",
    "matching",
    "jaccard",
    "jacc",
    "ja",
    "j",
    "rogerstanimoto",
    "russellrao",
    "sokalsneath",
    "sqeuclidean",
    "sqe",
    "sqeuclid",
    "yule",
]
type _MetricNameCorrelation = Literal["correlation", "co"]
type _MetricNameMinkowski = Literal["minkowski", "mi", "m", "pnorm"]
type _MetricNameSEuclidean = Literal["seuclidean", "se", "s"]
type _MetricNameMahalanobis = Literal["mahalanobis", "mahal", "mah"]
type _MetricNameJS = Literal["jensenshannon", "js"]

###

type _MetricFunc = Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], onp.ToFloat | None]
type _Metric = _MetricName | _MetricNameMinkowski | _MetricNameSEuclidean | _MetricNameMahalanobis | _MetricNameJS | _MetricFunc  # ruff: ignore[unused-private-type-alias]

type _Force = Literal["NO", "No", "no", "TOMATRIX", "ToMatrix", "tomatrix", "TOVECTOR", "ToVector", "tovector"]

# workaround for mypy & pyright's failure to conform to the overload typing specification
type _JustAnyShape = tuple[Never, Never, Never, Never]

type _ToFloatStrictND = onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape]

###

# NOTE: on numpy<2.1, both mypy and pyright reports false positive overload-overlap errors for overload 2 of `jensenshannon`
# pyright: reportOverlappingOverload=false
# mypy: disable-error-code=overload-overlap

@overload  # weighted
def cdist(
    XA: onp.ToFloat2D,
    XB: onp.ToFloat2D,
    metric: _MetricName = "euclidean",
    *,
    out: onp.Array2D[np.float64] | None = None,
    w: onp.ToFloat1D | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # weighted correlation
def cdist(
    XA: onp.ToFloat2D,
    XB: onp.ToFloat2D,
    metric: _MetricNameCorrelation,
    *,
    out: onp.Array2D[np.float64] | None = None,
    w: onp.ToFloat1D,
    centered: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # minkowski
def cdist(
    XA: onp.ToFloat2D,
    XB: onp.ToFloat2D,
    metric: _MetricNameMinkowski,
    *,
    out: onp.Array2D[np.float64] | None = None,
    p: float = 2,
    w: onp.ToFloat1D | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # seuclidean
def cdist(
    XA: onp.ToFloat2D,
    XB: onp.ToFloat2D,
    metric: _MetricNameSEuclidean,
    *,
    out: onp.Array2D[np.float64] | None = None,
    w: None = None,
    V: onp.ToFloat1D | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # mahalanobis
def cdist(
    XA: onp.ToFloat2D,
    XB: onp.ToFloat2D,
    metric: _MetricNameMahalanobis,
    *,
    out: onp.Array2D[np.float64] | None = None,
    w: None = None,
    VI: onp.ToFloat2D | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # jensenshannon
def cdist(
    XA: onp.ToFloat2D, XB: onp.ToFloat2D, metric: _MetricNameJS, *, out: onp.Array2D[np.float64] | None = None, w: None = None
) -> onp.Array2D[np.float64]: ...
@overload  # custom metric
def cdist(
    XA: onp.ToFloat2D, XB: onp.ToFloat2D, metric: _MetricFunc, *, out: onp.Array2D[np.float64] | None = None, **kwds: object
) -> onp.Array2D[np.float64]: ...

#
@overload  # weighted
def pdist(
    X: onp.ToFloat2D,
    metric: _MetricName = "euclidean",
    *,
    out: onp.Array1D[np.float64] | None = None,
    w: onp.ToFloat1D | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # weighted correlation
def pdist(
    X: onp.ToFloat2D,
    metric: _MetricNameCorrelation,
    *,
    out: onp.Array1D[np.float64] | None = None,
    w: onp.ToFloat1D,
    centered: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # minkowski
def pdist(
    X: onp.ToFloat2D,
    metric: _MetricNameMinkowski,
    *,
    out: onp.Array1D[np.float64] | None = None,
    p: float = 2,
    w: onp.ToFloat1D | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # seuclidean
def pdist(
    X: onp.ToFloat2D,
    metric: _MetricNameSEuclidean,
    *,
    out: onp.Array1D[np.float64] | None = None,
    w: None = None,
    V: onp.ToFloat1D | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # mahalanobis
def pdist(
    X: onp.ToFloat2D,
    metric: _MetricNameMahalanobis,
    *,
    out: onp.Array1D[np.float64] | None = None,
    w: None = None,
    VI: onp.ToFloat2D | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # jensenshannon
def pdist(
    X: onp.ToFloat2D, metric: _MetricNameJS, *, out: onp.Array1D[np.float64] | None = None, w: None = None
) -> onp.Array1D[np.float64]: ...
@overload  # custom metric
def pdist(
    X: onp.ToFloat2D, metric: _MetricFunc, *, out: onp.Array1D[np.float64] | None = None, **kwargs: object
) -> onp.Array1D[np.float64]: ...

#
@overload  # ?d T@number
def squareform[NumberT: npc.number](
    X: onp.ArrayND[NumberT, _JustAnyShape], force: _Force = "no", checks: bool = True
) -> onp.ArrayND[NumberT]: ...
@overload  # 1d +int
def squareform(X: Sequence[int], force: _Force = "no", checks: bool = True) -> onp.Array2D[np.int_]: ...
@overload  # 1d ~float
def squareform(X: list[float], force: _Force = "no", checks: bool = True) -> onp.Array2D[np.float64]: ...
@overload  # 1d ~complex
def squareform(X: list[complex], force: _Force = "no", checks: bool = True) -> onp.Array2D[np.complex128]: ...
@overload  # 1d T@number
def squareform[NumberT: npc.number](
    X: onp.ToArrayStrict1D[NumberT, NumberT], force: _Force = "no", checks: bool = True
) -> onp.Array2D[NumberT]: ...
@overload  # 2d +int
def squareform(X: Sequence[Sequence[int]], force: _Force = "no", checks: bool = True) -> onp.Array1D[np.int_]: ...
@overload  # 2d ~float
def squareform(X: Sequence[list[float]], force: _Force = "no", checks: bool = True) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def squareform(X: Sequence[list[complex]], force: _Force = "no", checks: bool = True) -> onp.Array1D[np.complex128]: ...
@overload  # 2d T@number
def squareform[NumberT: npc.number](
    X: onp.ToArrayStrict2D[NumberT, NumberT], force: _Force = "no", checks: bool = True
) -> onp.Array1D[NumberT]: ...
@overload  # fallback
def squareform(X: onp.ToComplexND, force: _Force = "no", checks: bool = True) -> onp.ArrayND: ...

#
@overload  # ?d, nd  (workaround)
def correlation(
    u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None, centered: bool = True
) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def correlation(
    u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None, centered: bool = True
) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def correlation(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: None = None, centered: bool = True
) -> np.float32: ...
@overload  # 1d, 1d
def correlation(
    u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None, centered: bool = True
) -> np.float64: ...
@overload  # fallback
def correlation(
    u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None, centered: bool = True
) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def cosine(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def cosine(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def cosine(u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: None = None) -> np.float32: ...
@overload  # 1d, 1d
def cosine(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def cosine(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def mahalanobis(u: _ToFloatStrictND, v: onp.ToFloatND, VI: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def mahalanobis(u: onp.ToFloatND, v: _ToFloatStrictND, VI: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def mahalanobis(u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, VI: onp.ToJustFloat32Strict2D) -> np.float32: ...
@overload  # 1d, 1d
def mahalanobis(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, VI: onp.ToFloatStrict2D) -> np.float64: ...
@overload  # fallback
def mahalanobis(u: onp.ToComplexND, v: onp.ToComplexND, VI: onp.ToComplexND) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def sokalsneath(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def sokalsneath(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def sokalsneath(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def sokalsneath(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def sokalsneath(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, keepdims=False
def jensenshannon(
    p: _ToFloatStrictND, q: _ToFloatStrictND, base: float | None = None, *, axis: int = 0, keepdims: Literal[False] = False
) -> np.float64 | onp.ArrayND[np.float64]: ...
@overload  # ?d, keepdims=True
def jensenshannon[ShapeT: tuple[int, ...]](
    p: onp.ArrayND[npc.floating | npc.integer, ShapeT],
    q: onp.ArrayND[npc.floating | npc.integer, ShapeT],
    base: float | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # 1d, keepdims=False
def jensenshannon(
    p: onp.ToFloatStrict1D, q: onp.ToFloatStrict1D, base: float | None = None, *, axis: int = 0, keepdims: Literal[False] = False
) -> np.float64: ...
@overload  # 1d, keepdims=True
def jensenshannon(
    p: onp.ToFloatStrict1D, q: onp.ToFloatStrict1D, base: float | None = None, *, axis: int = 0, keepdims: Literal[True]
) -> onp.Array1D[np.float64]: ...
@overload  # 2d, keepdims=False
def jensenshannon(
    p: onp.ToFloatStrict2D, q: onp.ToFloatStrict2D, base: float | None = None, *, axis: int, keepdims: Literal[False] = False
) -> onp.Array1D[np.float64]: ...
@overload  # 2d, keepdims=True
def jensenshannon(
    p: onp.ToFloatStrict2D, q: onp.ToFloatStrict2D, base: float | None = None, *, axis: int, keepdims: Literal[True]
) -> onp.Array2D[np.float64]: ...
@overload  # 2d, axis=<default>
@deprecated("The default value for `axis` is changing to -1 in v2.2. Pass `axis` explicitly to silence this warning.")
def jensenshannon(
    p: onp.ToFloatStrict2D,
    q: onp.ToFloatStrict2D,
    base: float | None = None,
    *,
    axis: op.JustObject = ...,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # nd, keepdims=False
def jensenshannon(
    p: onp.ToFloatND, q: onp.ToFloatND, base: float | None = None, *, axis: int = 0, keepdims: Literal[False] = False
) -> np.float64 | onp.ArrayND[np.float64]: ...
@overload  # nd, keepdims=True
def jensenshannon(
    p: onp.ToFloatND, q: onp.ToFloatND, base: float | None = None, *, axis: int = 0, keepdims: Literal[True]
) -> onp.ArrayND[np.float64]: ...

#
@overload  # ?d, nd  (workaround)
def braycurtis(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def braycurtis(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def braycurtis(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def braycurtis(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def canberra(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def canberra(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def canberra(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def canberra(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def chebyshev(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def chebyshev(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def chebyshev(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def chebyshev(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def chebyshev(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def cityblock(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def cityblock(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def cityblock(u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: None = None) -> np.float32: ...
@overload  # 1d, 1d
def cityblock(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def cityblock(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def dice(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def dice(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def dice(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def dice(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def dice(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
def directed_hausdorff(
    u: onp.ToFloat2D, v: onp.ToFloat2D, rng: onp.random.ToRNG | None = 0, *, seed: onp.random.ToRNG | None = None
) -> tuple[float, int, int]: ...

#
@overload  # ?d, nd  (workaround)
def hamming(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def hamming(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def hamming(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def hamming(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def jaccard(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def jaccard(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def jaccard(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def jaccard(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def jaccard(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def rogerstanimoto(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def rogerstanimoto(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def rogerstanimoto(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def rogerstanimoto(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def rogerstanimoto(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def russellrao(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def russellrao(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def russellrao(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def russellrao(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def russellrao(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def seuclidean(u: _ToFloatStrictND, v: onp.ToFloatND, V: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def seuclidean(u: onp.ToFloatND, v: _ToFloatStrictND, V: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # 1d, 1d
def seuclidean(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, V: onp.ToFloatStrict1D) -> np.float64: ...
@overload  # fallback
def seuclidean(u: onp.ToFloatND, v: onp.ToFloatND, V: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def yule(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def yule(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f32, 1d ~f32
def yule(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def yule(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def yule(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

type _ToFloatMax2D = onp.ToFloatStrict2D | onp.ToFloatStrict1D
type _ToFloatMax3D = onp.ToFloatStrict3D | _ToFloatMax2D
type _ToComplexMax2D = onp.ToComplexStrict2D | onp.ToComplexStrict1D
type _ToJustComplexMax2D = onp.ToJustComplexStrict2D | onp.ToJustComplexStrict1D

#
@overload  # ?d, nd  (workaround)
def minkowski(u: _ToFloatStrictND, v: onp.ToFloatND, p: float = 2, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def minkowski(u: onp.ToFloatND, v: _ToFloatStrictND, p: float = 2, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def minkowski(
    u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, p: float = 2, w: onp.ToFloatStrict1D | None = None
) -> np.float64: ...
@overload  # 1d, 2d
def minkowski(
    u: onp.ToFloatStrict1D, v: onp.ToFloatStrict2D, p: float = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # 2d, {1,2}d
def minkowski(
    u: onp.ToFloatStrict2D, v: _ToFloatMax2D, p: float = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # {1,2}d, 3d
def minkowski(
    u: _ToFloatMax2D, v: onp.ToFloatStrict3D, p: float = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array2D[np.float64]: ...
@overload  # 3d, {1,2,3}d
def minkowski(
    u: onp.ToFloatStrict3D, v: _ToFloatMax3D, p: float = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array2D[np.float64]: ...
@overload  # fallback
def minkowski(
    u: onp.ToFloatND, v: onp.ToFloatND, p: float = 2, w: onp.ToFloatND | None = None
) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
def euclidean(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def euclidean(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def euclidean(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d, 2d
def euclidean(
    u: onp.ToFloatStrict1D, v: onp.ToFloatStrict2D, w: onp.ToFloatStrict1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # 2d, {1,2}d
def euclidean(u: onp.ToFloatStrict2D, v: _ToFloatMax2D, w: onp.ToFloatStrict1D | None = None) -> onp.Array1D[np.float64]: ...
@overload  # {1,2}d, 3d
def euclidean(u: _ToFloatMax2D, v: onp.ToFloatStrict3D, w: onp.ToFloatStrict1D | None = None) -> onp.Array2D[np.float64]: ...
@overload  # 3d, {1,2,3}d
def euclidean(u: onp.ToFloatStrict3D, v: _ToFloatMax3D, w: onp.ToFloatStrict1D | None = None) -> onp.Array2D[np.float64]: ...
@overload  # fallback
def euclidean(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # 1d float, 1d float
def sqeuclidean(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloat1D | None = None) -> np.float64: ...
@overload  # 1d complex, 1d +complex
def sqeuclidean(u: onp.ToJustComplexStrict1D, v: onp.ToComplexStrict1D, w: onp.ToFloat1D | None = None) -> np.complex128: ...
@overload  # 1d +complex, 1d complex
def sqeuclidean(u: onp.ToComplexStrict1D, v: onp.ToJustComplexStrict1D, w: onp.ToFloat1D | None = None) -> np.complex128: ...
@overload  # 1d +complex, 1d +complex
def sqeuclidean(
    u: onp.ToComplexStrict1D, v: onp.ToComplexStrict1D, w: onp.ToFloat1D | None = None
) -> np.float64 | np.complex128: ...
@overload  # 1d float, 2d float
def sqeuclidean(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict2D, w: onp.ToFloat1D | None = None) -> onp.Array1D[np.float64]: ...
@overload  # 1d complex, 2d +complex
def sqeuclidean(
    u: onp.ToJustComplexStrict1D, v: onp.ToComplexStrict2D, w: onp.ToFloat1D | None = None
) -> onp.Array1D[np.complex128]: ...
@overload  # 1d +complex, 2d complex
def sqeuclidean(
    u: onp.ToComplexStrict1D, v: onp.ToJustComplexStrict2D, w: onp.ToFloat1D | None = None
) -> onp.Array1D[np.complex128]: ...
@overload  # 1d +complex, 2d +complex
def sqeuclidean(
    u: onp.ToComplexStrict1D, v: onp.ToComplexStrict2D, w: onp.ToFloat1D | None = None
) -> onp.Array1D[np.float64 | np.complex128]: ...
@overload  # 2d float, {1,2}d float
def sqeuclidean(u: onp.ToFloatStrict2D, v: _ToFloatMax2D, w: onp.ToFloat1D | None = None) -> onp.Array1D[np.float64]: ...
@overload  # 2d complex, {1,2}d +complex
def sqeuclidean(
    u: onp.ToJustComplexStrict2D, v: _ToComplexMax2D, w: onp.ToFloat1D | None = None
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d +complex, {1,2}d complex
def sqeuclidean(
    u: onp.ToComplexStrict2D, v: _ToJustComplexMax2D, w: onp.ToFloat1D | None = None
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d +complex, {1,2}d +complex
def sqeuclidean(
    u: onp.ToComplexStrict2D, v: _ToComplexMax2D, w: onp.ToFloat1D | None = None
) -> onp.Array1D[np.float64 | np.complex128]: ...
@overload  # Nd float, Nd float
def sqeuclidean(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloat1D | None = None) -> onp.ArrayND[np.float64] | Any: ...
@overload  # Nd complex, Nd +complex
def sqeuclidean(
    u: onp.ToJustComplexND, v: onp.ToComplexND, w: onp.ToFloat1D | None = None
) -> onp.ArrayND[np.complex128] | Any: ...
@overload  # Nd +complex, Nd complex
def sqeuclidean(
    u: onp.ToComplexND, v: onp.ToJustComplexND, w: onp.ToFloat1D | None = None
) -> onp.ArrayND[np.complex128] | Any: ...
@overload  # Nd +complex, Nd +complex
def sqeuclidean(
    u: onp.ToComplexND, v: onp.ToComplexND, w: onp.ToFloat1D | None = None
) -> onp.ArrayND[np.float64 | np.complex128] | Any: ...

#
def num_obs_dm(d: onp.ToArray2D) -> int: ...
def num_obs_y(Y: onp.ToArray1D) -> int: ...
def is_valid_dm(D: onp.ToArray2D, tol: float = 0.0, throw: bool = False, name: str = "D", warning: bool = False) -> bool: ...
def is_valid_y(y: onp.ToArray1D, warning: bool = False, throw: bool = False, name: str | None = None) -> bool: ...
