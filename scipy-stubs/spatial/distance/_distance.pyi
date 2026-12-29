from collections.abc import Callable, Sequence
from typing import Any, Concatenate, Literal, Never, overload
from typing_extensions import deprecated

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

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

type _ToFloat0D = onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]
# workaround for https://github.com/python/mypy/issues/22723
type _MetricFunc = (
    Callable[Concatenate[onp.Array1D, onp.Array1D, ...], _ToFloat0D | None]
    | Callable[[onp.Array1D, onp.Array1D], _ToFloat0D | None]
)
type _Metric = _MetricName | _MetricNameMinkowski | _MetricNameSEuclidean | _MetricNameMahalanobis | _MetricNameJS | _MetricFunc

type _Force = Literal["NO", "No", "no", "TOMATRIX", "ToMatrix", "tomatrix", "TOVECTOR", "ToVector", "tovector"]

# workaround for mypy & pyright's failure to conform to the overload typing specification
type _JustAnyShape = tuple[Never, Never, Never, Never]

type _ToFloatStrictND = onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape]
type _ToComplexStrictND = onp.ArrayND[npc.number | np.bool, _JustAnyShape]
type _ToAnyStrictND = onp.ArrayND[np.generic, _JustAnyShape]
type _ToAnyStrict1D = onp.ToArrayStrict1D[complex | bytes | str, np.generic]
type _ToAnyND = onp.ToArrayND[complex | bytes | str, np.generic]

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
    p: onp.ToFloat = 2,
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
    XA: onp.ToArray2D, XB: onp.ToArray2D, metric: _MetricFunc, *, out: onp.Array2D[np.float64] | None = None, **kwds: object
) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def pdist[ArrayT: XPArray](
    X: ArrayT,
    metric: _Metric = "euclidean",
    *,
    out: XPArray | None = None,
    w: XPArray | None = None,
    V: XPArray | None = None,
    VI: XPArray | None = None,
    **kwargs: object,
) -> ArrayT: ...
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
    p: onp.ToFloat = 2,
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
    X: onp.ToComplex2D, metric: _MetricFunc, *, out: onp.Array1D[np.float64] | None = None, **kwargs: object
) -> onp.Array1D[np.float64]: ...

#
@overload  # array API
def squareform[ArrayT: XPArray](X: ArrayT, force: _Force = "no", checks: bool = True) -> ArrayT: ...
@overload  # ?d T@(bool | number)
def squareform[ScalarT: npc.number | np.bool](
    X: onp.ArrayND[ScalarT, _JustAnyShape], force: _Force = "no", checks: bool = True
) -> onp.ArrayND[ScalarT]: ...
@overload  # 1d +int
def squareform(X: Sequence[int], force: _Force = "no", checks: bool = True) -> onp.Array2D[np.int_]: ...
@overload  # 1d ~float
def squareform(X: list[float], force: _Force = "no", checks: bool = True) -> onp.Array2D[np.float64]: ...
@overload  # 1d ~complex
def squareform(X: list[complex], force: _Force = "no", checks: bool = True) -> onp.Array2D[np.complex128]: ...
@overload  # 1d T@(bool | number)
def squareform[ScalarT: npc.number | np.bool](
    X: onp.ToArrayStrict1D[ScalarT, ScalarT], force: _Force = "no", checks: bool = True
) -> onp.Array2D[ScalarT]: ...
@overload  # 2d +int
def squareform(X: Sequence[Sequence[int]], force: _Force = "no", checks: bool = True) -> onp.Array1D[np.int_]: ...
@overload  # 2d ~float
def squareform(X: Sequence[list[float]], force: _Force = "no", checks: bool = True) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~complex
def squareform(X: Sequence[list[complex]], force: _Force = "no", checks: bool = True) -> onp.Array1D[np.complex128]: ...
@overload  # 2d T@(bool | number)
def squareform[ScalarT: npc.number | np.bool](
    X: onp.ToArrayStrict2D[ScalarT, ScalarT], force: _Force = "no", checks: bool = True
) -> onp.Array1D[ScalarT]: ...
@overload  # fallback
def squareform(X: onp.ToComplexND, force: _Force = "no", checks: bool = True) -> onp.ArrayND: ...

#
@overload  # array API
def correlation[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None, centered: bool = True) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def correlation(
    u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None, centered: bool = True
) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def correlation(
    u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None, centered: bool = True
) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def correlation(
    u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None, centered: bool = True
) -> np.float64: ...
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
@overload  # array API
def cosine[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def cosine(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def cosine(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def cosine(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def cosine(u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: None = None) -> np.float32: ...
@overload  # 1d, 1d
def cosine(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def cosine(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def mahalanobis[ArrayT: XPArray](u: ArrayT, v: XPArray, VI: XPArray) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def mahalanobis(u: _ToFloatStrictND, v: onp.ToFloatND, VI: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def mahalanobis(u: onp.ToFloatND, v: _ToFloatStrictND, VI: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def mahalanobis(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, VI: onp.ToFloatStrict2D) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def mahalanobis(u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, VI: onp.ToJustFloat32Strict2D) -> np.float32: ...
@overload  # 1d, 1d
def mahalanobis(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, VI: onp.ToFloatStrict2D) -> np.float64: ...
@overload  # fallback
def mahalanobis(u: onp.ToComplexND, v: onp.ToComplexND, VI: onp.ToComplexND) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def sokalsneath[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def sokalsneath(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def sokalsneath(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def sokalsneath(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def sokalsneath(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def sokalsneath(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def sokalsneath(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def jensenshannon[ArrayT: XPArray](
    p: ArrayT, q: XPArray, base: onp.ToFloat | None = None, *, axis: int = 0, keepdims: bool = False
) -> ArrayT: ...
@overload  # ?d, {?,1}d, keepdims=False  (workaround)
def jensenshannon(
    p: _ToFloatStrictND,
    q: _ToFloatStrictND | onp.ToFloatStrict1D,
    base: onp.ToFloat | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # 1d, ?d, keepdims=False  (workaround)
def jensenshannon(
    p: onp.ToFloatStrict1D,
    q: _ToFloatStrictND,
    base: onp.ToFloat | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
) -> np.float64 | Any: ...
@overload  # ?d ~f32, keepdims=True
def jensenshannon[ShapeT: tuple[int, ...]](
    p: onp.ArrayND[np.float32, ShapeT],
    q: onp.ArrayND[np.float32, ShapeT],
    base: onp.ToFloat | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload  # ?d, keepdims=True
def jensenshannon[ShapeT: tuple[int, ...]](
    p: onp.ArrayND[npc.floating | npc.integer, ShapeT],
    q: onp.ArrayND[npc.floating | npc.integer, ShapeT],
    base: onp.ToFloat | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[True],
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # 1d ~f64, 1d, keepdims=False  (workaround)
def jensenshannon(
    p: onp.ToJustFloat64Strict1D,
    q: onp.ToFloatStrict1D,
    base: onp.ToFloat | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # 1d ~f32, keepdims=False
def jensenshannon(
    p: onp.ToJustFloat32Strict1D,
    q: onp.ToJustFloat32Strict1D,
    base: onp.ToFloat | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
) -> np.float32: ...
@overload  # 1d, keepdims=False
def jensenshannon(
    p: onp.ToFloatStrict1D,
    q: onp.ToFloatStrict1D,
    base: onp.ToFloat | None = None,
    *,
    axis: int = 0,
    keepdims: Literal[False] = False,
) -> np.float64: ...
@overload  # 1d, keepdims=True
def jensenshannon(
    p: onp.ToFloatStrict1D, q: onp.ToFloatStrict1D, base: onp.ToFloat | None = None, *, axis: int = 0, keepdims: Literal[True]
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~f64, 2d, keepdims=False  (workaround)
def jensenshannon(
    p: onp.ToJustFloat64Strict2D,
    q: onp.ToFloatStrict2D,
    base: onp.ToFloat | None = None,
    *,
    axis: int,
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~f32, keepdims=False
def jensenshannon(
    p: onp.ToJustFloat32Strict2D,
    q: onp.ToJustFloat32Strict2D,
    base: onp.ToFloat | None = None,
    *,
    axis: int,
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float32]: ...
@overload  # 2d, keepdims=False
def jensenshannon(
    p: onp.ToFloatStrict2D,
    q: onp.ToFloatStrict2D,
    base: onp.ToFloat | None = None,
    *,
    axis: int,
    keepdims: Literal[False] = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d, keepdims=True
def jensenshannon(
    p: onp.ToFloatStrict2D, q: onp.ToFloatStrict2D, base: onp.ToFloat | None = None, *, axis: int, keepdims: Literal[True]
) -> onp.Array2D[np.float64]: ...
@overload  # 2d, axis=<default>
@deprecated("The default value for `axis` is changing to -1 in v2.2. Pass `axis` explicitly to silence this warning.")
def jensenshannon(
    p: onp.ToFloatStrict2D,
    q: onp.ToFloatStrict2D,
    base: onp.ToFloat | None = None,
    *,
    axis: op.JustObject = ...,
    keepdims: bool = False,
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # nd, keepdims=False
def jensenshannon(
    p: onp.ToFloatND, q: onp.ToFloatND, base: onp.ToFloat | None = None, *, axis: int = 0, keepdims: Literal[False] = False
) -> onp.ArrayND[np.float64] | Any: ...
@overload  # nd, keepdims=True
def jensenshannon(
    p: onp.ToFloatND, q: onp.ToFloatND, base: onp.ToFloat | None = None, *, axis: int = 0, keepdims: Literal[True]
) -> onp.ArrayND[np.float64]: ...

#
@overload  # array API
def braycurtis[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def braycurtis(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def braycurtis(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def braycurtis(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def braycurtis(u: onp.ToComplexND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def canberra[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def canberra(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def canberra(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def canberra(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def canberra(u: onp.ToComplexND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def chebyshev[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def chebyshev(u: _ToComplexStrictND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def chebyshev(u: onp.ToComplexND, v: _ToComplexStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64 | ~c128, 1d  (workaround)
def chebyshev(
    u: onp.ToJustFloat64Strict1D | onp.ToJustComplex128Strict1D, v: onp.ToComplexStrict1D, w: onp.ToFloatStrict1D | None = None
) -> np.float64: ...
@overload  # 1d ~f32 | ~c64, 1d ~f32 | ~c64
def chebyshev(
    u: onp.ToJustFloat32Strict1D | onp.ToJustComplex64Strict1D,
    v: onp.ToJustFloat32Strict1D | onp.ToJustComplex64Strict1D,
    w: onp.ToJustFloat32Strict1D | None = None,
) -> np.float32: ...
@overload  # 1d, 1d
def chebyshev(u: onp.ToComplexStrict1D, v: onp.ToComplexStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def chebyshev(u: onp.ToComplexND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def cityblock[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def cityblock(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def cityblock(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def cityblock(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def cityblock(u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: None = None) -> np.float32: ...
@overload  # 1d, 1d
def cityblock(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def cityblock(u: onp.ToComplexND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def dice[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def dice(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def dice(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def dice(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def dice(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def dice(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def dice(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload
def directed_hausdorff(u: onp.ToFloat2D, v: onp.ToFloat2D, rng: onp.random.ToRNG | None = 0) -> tuple[float, int, int]: ...
@overload  # seed=<given>
@deprecated("The `seed` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def directed_hausdorff(u: onp.ToFloat2D, v: onp.ToFloat2D, *, seed: onp.random.ToRNG | None) -> tuple[float, int, int]: ...

#
@overload  # array API
def hamming[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def hamming(u: _ToAnyStrictND, v: _ToAnyND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def hamming(u: _ToAnyND, v: _ToAnyStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def hamming(u: _ToAnyStrict1D, v: _ToAnyStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def hamming(u: _ToAnyND, v: _ToAnyND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def jaccard[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def jaccard(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def jaccard(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def jaccard(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def jaccard(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def jaccard(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def jaccard(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def rogerstanimoto[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def rogerstanimoto(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def rogerstanimoto(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def rogerstanimoto(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def rogerstanimoto(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def rogerstanimoto(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def rogerstanimoto(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def russellrao[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def russellrao(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def russellrao(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def russellrao(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def russellrao(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def russellrao(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def russellrao(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def seuclidean[ArrayT: XPArray](u: ArrayT, v: XPArray, V: XPArray) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def seuclidean(u: _ToComplexStrictND, v: onp.ToComplexND, V: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def seuclidean(u: onp.ToComplexND, v: _ToComplexStrictND, V: onp.ToFloatND) -> np.float64 | Any: ...
@overload  # 1d, 1d
def seuclidean(u: onp.ToComplexStrict1D, v: onp.ToComplexStrict1D, V: onp.ToFloatStrict1D) -> np.float64: ...
@overload  # fallback
def seuclidean(u: onp.ToComplexND, v: onp.ToComplexND, V: onp.ToFloatND) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def yule[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def yule(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def yule(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d ~f64, 1d  (workaround)
def yule(u: onp.ToJustFloat64Strict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d ~f32, 1d ~f32
def yule(
    u: onp.ToJustFloat32Strict1D, v: onp.ToJustFloat32Strict1D, w: onp.ToJustFloat32Strict1D | None = None
) -> np.float32: ...
@overload  # 1d, 1d
def yule(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # fallback
def yule(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

type _ToComplexMax2D = onp.ToComplexStrict2D | onp.ToComplexStrict1D
type _ToComplexMax3D = onp.ToComplexStrict3D | _ToComplexMax2D

#
@overload  # array API
def minkowski[ArrayT: XPArray](u: ArrayT, v: XPArray, p: onp.ToFloat = 2, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def minkowski(
    u: _ToComplexStrictND, v: onp.ToComplexND, p: onp.ToFloat = 2, w: onp.ToFloatND | None = None
) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def minkowski(
    u: onp.ToComplexND, v: _ToComplexStrictND, p: onp.ToFloat = 2, w: onp.ToFloatND | None = None
) -> np.float64 | Any: ...
@overload  # 1d, 1d
def minkowski(
    u: onp.ToComplexStrict1D, v: onp.ToComplexStrict1D, p: onp.ToFloat = 2, w: onp.ToFloatStrict1D | None = None
) -> np.float64: ...
@overload  # 1d, 2d
def minkowski(
    u: onp.ToComplexStrict1D, v: onp.ToComplexStrict2D, p: onp.ToFloat = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # 2d, {1,2}d
def minkowski(
    u: onp.ToComplexStrict2D, v: _ToComplexMax2D, p: onp.ToFloat = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # {1,2}d, 3d
def minkowski(
    u: _ToComplexMax2D, v: onp.ToComplexStrict3D, p: onp.ToFloat = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array2D[np.float64]: ...
@overload  # 3d, {1,2,3}d
def minkowski(
    u: onp.ToComplexStrict3D, v: _ToComplexMax3D, p: onp.ToFloat = 2, w: onp.ToFloatStrict1D | None = None
) -> onp.Array2D[np.float64]: ...
@overload  # fallback
def minkowski(
    u: onp.ToComplexND, v: onp.ToComplexND, p: onp.ToFloat = 2, w: onp.ToFloatND | None = None
) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def euclidean[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def euclidean(u: _ToComplexStrictND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def euclidean(u: onp.ToComplexND, v: _ToComplexStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d, 1d
def euclidean(u: onp.ToComplexStrict1D, v: onp.ToComplexStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d, 2d
def euclidean(
    u: onp.ToComplexStrict1D, v: onp.ToComplexStrict2D, w: onp.ToFloatStrict1D | None = None
) -> onp.Array1D[np.float64]: ...
@overload  # 2d, {1,2}d
def euclidean(u: onp.ToComplexStrict2D, v: _ToComplexMax2D, w: onp.ToFloatStrict1D | None = None) -> onp.Array1D[np.float64]: ...
@overload  # {1,2}d, 3d
def euclidean(u: _ToComplexMax2D, v: onp.ToComplexStrict3D, w: onp.ToFloatStrict1D | None = None) -> onp.Array2D[np.float64]: ...
@overload  # 3d, {1,2,3}d
def euclidean(u: onp.ToComplexStrict3D, v: _ToComplexMax3D, w: onp.ToFloatStrict1D | None = None) -> onp.Array2D[np.float64]: ...
@overload  # fallback
def euclidean(u: onp.ToComplexND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # array API
def sqeuclidean[ArrayT: XPArray](u: ArrayT, v: XPArray, w: XPArray | None = None) -> ArrayT: ...
@overload  # ?d, nd  (workaround)
def sqeuclidean(u: _ToFloatStrictND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # nd, ?d  (workaround)
def sqeuclidean(u: onp.ToFloatND, v: _ToFloatStrictND, w: onp.ToFloatND | None = None) -> np.float64 | Any: ...
@overload  # 1d T@(~f16|~f32|~f80), 1d T
def sqeuclidean[T: np.float16 | np.float32 | npc.floating80](u: onp.Array1D[T], v: onp.Array1D[T], w: None = None) -> T: ...
@overload  # 1d float, 1d float
def sqeuclidean(u: onp.ToFloatStrict1D, v: onp.ToFloatStrict1D, w: onp.ToFloatStrict1D | None = None) -> np.float64: ...
@overload  # 1d complex, 1d complex
def sqeuclidean(
    u: onp.ToComplexStrict1D, v: onp.ToComplexStrict1D, w: onp.ToFloatStrict1D | None = None
) -> np.complex128 | Any: ...
@overload  # fallback, float
def sqeuclidean(u: onp.ToFloatND, v: onp.ToFloatND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.float64] | Any: ...
@overload  # fallback, complex
def sqeuclidean(u: onp.ToComplexND, v: onp.ToComplexND, w: onp.ToFloatND | None = None) -> onp.ArrayND[np.complex128] | Any: ...

#
def num_obs_dm(d: onp.ToArray2D | XPArray) -> int: ...
def num_obs_y(Y: onp.ToArray1D | XPArray) -> int: ...
def is_valid_dm(
    D: onp.ToArray2D | XPArray, tol: onp.ToFloat = 0.0, throw: bool = False, name: str | None = "D", warning: bool = False
) -> bool: ...
def is_valid_y(y: onp.ToArray1D | XPArray, warning: bool = False, throw: bool = False, name: str | None = None) -> bool: ...
