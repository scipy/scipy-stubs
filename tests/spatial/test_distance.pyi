# type-tests for `spatial/distance.pyi`

from _typeshed import Unused
from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.spatial.distance import (
    braycurtis,
    canberra,
    cdist,
    chebyshev,
    cityblock,
    correlation,
    cosine,
    dice,
    directed_hausdorff,
    euclidean,
    hamming,
    is_valid_dm,
    is_valid_y,
    jaccard,
    jensenshannon,
    mahalanobis,
    minkowski,
    num_obs_dm,
    num_obs_y,
    pdist,
    rogerstanimoto,
    russellrao,
    seuclidean,
    sokalsneath,
    sqeuclidean,
    squareform,
    yule,
)

###

_i64: np.int64
_f32: np.float32

_any_1d: onp.Array1D[Any]
_bool_1d: onp.Array1D[np.bool]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f80_1d: onp.Array1D[np.float128]
_c128_1d: onp.Array1D[np.complex128]

_any_2d: onp.Array2D[Any]
_bool_2d: onp.Array2D[np.bool]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_c128_2d: onp.Array2D[np.complex128]

_f64_3d: onp.Array3D[np.float64]

_f64_nd: onp.ArrayND[np.float64]

_obj_2d: onp.Array2D[np.object_]

_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]
_py_s_1d: list[str]

_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]
_py_s_2d: list[list[str]]

###

def _f(u: Unused, v: Unused) -> float: ...
def _f_0d(u: Unused, v: Unused) -> onp.Array0D[np.float64]: ...
def _f_f32(u: onp.Array1D[np.float32], v: onp.Array1D[np.float32], gamma: float) -> float: ...

# cdist
assert_type(cdist(_f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "euclidean"), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "euclidean", w=_f64_1d), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "cosine"), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "matching"), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "correlation", w=_f64_1d, centered=False), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "minkowski", p=3, w=_f64_1d), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "minkowski", p=_i64), onp.Array2D[np.float64])
assert_type(cdist(_py_f_2d, _py_f_2d, "seuclidean", V=_py_f_1d), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "mahalanobis", VI=_f64_2d), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "jensenshannon"), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, metric=_f), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, lambda u, v: abs(u - v).max()), onp.Array2D[np.float64])
assert_type(cdist(_f32_2d, _f32_2d, _f_f32, gamma=0.5), onp.Array2D[np.float64])
assert_type(cdist(_obj_2d, _obj_2d, _f), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, _f_0d), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "seuclidean", w=None), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "mahalanobis", w=None), onp.Array2D[np.float64])
assert_type(cdist(_f64_2d, _f64_2d, "jensenshannon", w=None), onp.Array2D[np.float64])
# pyrefly: ignore [no-matching-overload]
cdist(_f64_2d, _f64_2d, "euclidean", p=3)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
cdist(_f64_2d, _f64_2d, "correlation", centered=False)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]
# pyrefly: ignore [no-matching-overload]
cdist(_f64_2d, _f64_2d, "seuclidean", w=_f64_1d)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
cdist(_f64_2d, _f64_2d, "jensenshannon", w=_f64_1d)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]

# pdist
assert_type(pdist(_f64_2d), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "euclidean"), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "euclidean", w=_f64_1d), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "cosine"), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "matching"), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "correlation", w=_f64_1d, centered=False), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "minkowski", p=3, w=_f64_1d), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "minkowski", p=_i64), onp.Array1D[np.float64])
assert_type(pdist(_py_f_2d, "seuclidean", V=_py_f_1d), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "mahalanobis", VI=_f64_2d), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "jensenshannon"), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, metric=_f), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, lambda u, v: abs(u - v).max()), onp.Array1D[np.float64])
assert_type(pdist(_f32_2d, _f_f32, gamma=0.5), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, _f_0d), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "seuclidean", w=None), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "mahalanobis", w=None), onp.Array1D[np.float64])
assert_type(pdist(_f64_2d, "jensenshannon", w=None), onp.Array1D[np.float64])
assert_type(pdist(_c128_2d, _f), onp.Array1D[np.float64])
# pyrefly: ignore [no-matching-overload]
pdist(_f64_2d, "euclidean", p=3)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
pdist(_f64_2d, "correlation", centered=False)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
pdist(_f64_2d, "seuclidean", w=_f64_1d)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
pdist(_f64_2d, "jensenshannon", w=_f64_1d)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(pdist(xp.ones((3, 2))), Array)

# squareform
assert_type(squareform(_py_i_1d), onp.Array2D[np.intp])
assert_type(squareform(_py_f_1d), onp.Array2D[np.float64])
assert_type(squareform(_py_c_1d), onp.Array2D[np.complex128])
assert_type(squareform(_bool_1d), onp.Array2D[np.bool])
assert_type(squareform(_f32_1d), onp.Array2D[np.float32])
assert_type(squareform(_py_i_2d), onp.Array1D[np.intp])
assert_type(squareform(_py_f_2d), onp.Array1D[np.float64])
assert_type(squareform(_py_c_2d), onp.Array1D[np.complex128])
assert_type(squareform(_bool_2d), onp.Array1D[np.bool])
assert_type(squareform(_f32_2d), onp.Array1D[np.float32])
assert_type(squareform(xp.ones(3)), Array)

# correlation
assert_type(correlation(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(correlation(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(correlation(_f32_1d, _f32_1d), np.float32)
assert_type(correlation(_f64_1d, _f64_1d), np.float64)
assert_type(correlation(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(correlation(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](correlation(_any_1d, _any_1d))

# cosine
assert_type(cosine(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(cosine(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(cosine(_f32_1d, _f32_1d), np.float32)
assert_type(cosine(_f64_1d, _f64_1d), np.float64)
assert_type(cosine(_f32_1d, _f64_1d), np.float64)
assert_type(cosine(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(cosine(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](cosine(_any_1d, _any_1d))

# hamming
assert_type(hamming(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(hamming(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(hamming(_f64_1d, _f64_1d), np.float64)
assert_type(hamming(_py_s_1d, _py_s_1d), np.float64)
assert_type(hamming(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(hamming(_py_s_2d, _py_s_1d), onp.ArrayND[np.float64] | Any)
assert_type(hamming(xp.ones(3), xp.ones(3)), Array)

# jaccard
assert_type(jaccard(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(jaccard(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(jaccard(_f32_1d, _f32_1d), np.float32)
assert_type(jaccard(_f64_1d, _f64_1d), np.float64)
assert_type(jaccard(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(jaccard(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](jaccard(_any_1d, _any_1d))

# braycurtis
assert_type(braycurtis(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(braycurtis(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(braycurtis(_f64_1d, _f64_1d), np.float64)
assert_type(braycurtis(_c128_1d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(braycurtis(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(braycurtis(xp.ones(3), xp.ones(3)), Array)

# canberra
assert_type(canberra(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(canberra(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(canberra(_f64_1d, _f64_1d), np.float64)
assert_type(canberra(_c128_1d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(canberra(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(canberra(xp.ones(3), xp.ones(3)), Array)

# chebyshev
assert_type(chebyshev(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(chebyshev(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(chebyshev(_f32_1d, _f32_1d), np.float32)
assert_type(chebyshev(_f64_1d, _f64_1d), np.float64)
assert_type(chebyshev(_c128_1d, _f64_1d), np.float64)
assert_type(chebyshev(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(chebyshev(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](chebyshev(_any_1d, _any_1d))

# cityblock
assert_type(cityblock(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(cityblock(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(cityblock(_f32_1d, _f32_1d), np.float32)
assert_type(cityblock(_f64_1d, _f64_1d), np.float64)
assert_type(cityblock(_c128_1d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(cityblock(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(cityblock(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](cityblock(_any_1d, _any_1d))

# dice
assert_type(dice(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(dice(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(dice(_f32_1d, _f32_1d), np.float32)
assert_type(dice(_f64_1d, _f64_1d), np.float64)
assert_type(dice(_f32_1d, _f64_1d), np.float64)
assert_type(dice(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(dice(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](dice(_any_1d, _any_1d))

# rogerstanimoto
assert_type(rogerstanimoto(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(rogerstanimoto(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(rogerstanimoto(_f32_1d, _f32_1d), np.float32)
assert_type(rogerstanimoto(_f64_1d, _f64_1d), np.float64)
assert_type(rogerstanimoto(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(rogerstanimoto(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](rogerstanimoto(_any_1d, _any_1d))

# russellrao
assert_type(russellrao(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(russellrao(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(russellrao(_f32_1d, _f32_1d), np.float32)
assert_type(russellrao(_f64_1d, _f64_1d), np.float64)
assert_type(russellrao(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(russellrao(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](russellrao(_any_1d, _any_1d))

# seuclidean
assert_type(seuclidean(_f64_nd, _f64_1d, V=_f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(seuclidean(_f64_1d, _f64_nd, V=_f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(seuclidean(_f64_1d, _f64_1d, V=_f64_1d), np.float64)
assert_type(seuclidean(_c128_1d, _f64_1d, V=_f64_1d), np.float64)
assert_type(seuclidean(_f64_2d, _f64_1d, V=_f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(seuclidean(xp.ones(3), xp.ones(3), xp.ones(3)), Array)

# yule
assert_type(yule(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(yule(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(yule(_f32_1d, _f32_1d), np.float32)
assert_type(yule(_f64_1d, _f64_1d), np.float64)
assert_type(yule(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(yule(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](yule(_any_1d, _any_1d))

# directed_hausdorff
assert_type(directed_hausdorff(_f64_2d, _f64_2d), tuple[float, int, int])
assert_type(directed_hausdorff(_f64_2d, _f64_2d, seed=0), tuple[float, int, int])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# mahalanobis
assert_type(mahalanobis(_f64_nd, _f64_1d, VI=_f64_2d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(mahalanobis(_f64_1d, _f64_nd, VI=_f64_2d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(mahalanobis(_f32_1d, _f32_1d, VI=_f32_2d), np.float32)
assert_type(mahalanobis(_f64_1d, _f64_1d, VI=_f64_2d), np.float64)
assert_type(mahalanobis(_f64_2d, _f64_1d, VI=_f64_2d), onp.ArrayND[np.float64] | Any)
assert_type(mahalanobis(xp.ones(3), xp.ones(3), xp.eye(3)), Array)
assert_subtype[np.float64](mahalanobis(_any_1d, _any_1d, VI=_any_2d))

# sokalsneath
assert_type(sokalsneath(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(sokalsneath(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(sokalsneath(_f32_1d, _f32_1d), np.float32)
assert_type(sokalsneath(_f64_1d, _f64_1d), np.float64)
assert_type(sokalsneath(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(sokalsneath(xp.ones(3), xp.ones(3)), Array)
assert_subtype[np.float64](sokalsneath(_any_1d, _any_1d))

# jensenshannon
assert_type(jensenshannon(_py_f_1d, _py_f_1d), np.float64)
assert_type(jensenshannon(_py_f_2d, _py_f_2d, axis=0), onp.Array1D[np.float64])
assert_type(jensenshannon(_f64_1d, _f64_1d), np.float64)
assert_type(jensenshannon(_f64_2d, _f64_2d, axis=0), onp.Array1D[np.float64])
assert_type(jensenshannon(_f64_2d, _f64_2d), onp.ArrayND[np.float64] | Any)  # pyright:ignore[reportDeprecated]  # pyrefly:ignore[deprecated]
assert_type(jensenshannon(_f64_nd, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(jensenshannon(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(jensenshannon(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(jensenshannon(_f64_1d, _f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(jensenshannon(_f64_2d, _f64_2d, axis=0, keepdims=True), onp.Array2D[np.float64])
assert_type(jensenshannon(_f64_nd, _f64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(jensenshannon(_f32_1d, _f32_1d), np.float32)
assert_type(jensenshannon(_f32_2d, _f32_2d, axis=0), onp.Array1D[np.float32])
assert_type(jensenshannon(_f32_2d, _f32_2d, axis=0, keepdims=True), onp.Array2D[np.float32])
assert_type(jensenshannon(_f64_1d, _f64_1d, _f32), np.float64)
assert_type(jensenshannon(_f64_1d, _f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(jensenshannon(_f64_2d, _f64_2d, axis=0, keepdims=True), onp.Array2D[np.float64])
assert_type(jensenshannon(_f64_3d, _f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(jensenshannon(xp.ones((3, 2)), xp.ones((3, 2)), axis=0), Array)
assert_subtype[np.float64](jensenshannon(_any_1d, _any_1d))

# num_obs_dm
assert_type(num_obs_dm(_f64_2d), int)
assert_type(num_obs_dm(xp.zeros((3, 3))), int)

# num_obs_y
assert_type(num_obs_y(_f64_1d), int)
assert_type(num_obs_y(xp.ones(3)), int)

# is_valid_dm
assert_type(is_valid_dm(_f64_2d), bool)
assert_type(is_valid_dm(_f64_2d, tol=_f32), bool)
assert_type(is_valid_dm(_f64_2d, name=None), bool)
assert_type(is_valid_dm(xp.zeros((3, 3))), bool)

# is_valid_y
assert_type(is_valid_y(_f64_1d), bool)
assert_type(is_valid_y(xp.ones(3)), bool)

# minkowski
assert_type(minkowski(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(minkowski(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(minkowski(_f64_1d, _f64_1d), np.float64)
assert_type(minkowski(_c128_1d, _f64_1d), np.float64)
assert_type(minkowski(_f64_1d, _f64_2d), onp.Array1D[np.float64])
assert_type(minkowski(_f64_1d, _f64_3d), onp.Array2D[np.float64])
assert_type(minkowski(_f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(minkowski(_f64_2d, _f64_2d), onp.Array1D[np.float64])
assert_type(minkowski(_f64_2d, _f64_3d), onp.Array2D[np.float64])
assert_type(minkowski(_f64_3d, _f64_1d), onp.Array2D[np.float64])
assert_type(minkowski(_f64_3d, _f64_2d), onp.Array2D[np.float64])
assert_type(minkowski(_f64_3d, _f64_3d), onp.Array2D[np.float64])
assert_type(minkowski(_f64_1d, _f64_1d, w=_f64_2d), onp.ArrayND[np.float64] | Any)
assert_type(minkowski(_f64_1d, _f64_1d, _i64), np.float64)
assert_type(minkowski(xp.ones(3), xp.ones(3)), Array)

# euclidean
assert_type(euclidean(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(euclidean(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(euclidean(_f64_1d, _f64_1d), np.float64)
assert_type(euclidean(_c128_1d, _f64_1d), np.float64)
assert_type(euclidean(_f64_1d, _f64_2d), onp.Array1D[np.float64])
assert_type(euclidean(_f64_1d, _f64_3d), onp.Array2D[np.float64])
assert_type(euclidean(_f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(euclidean(_f64_2d, _f64_2d), onp.Array1D[np.float64])
assert_type(euclidean(_f64_2d, _f64_3d), onp.Array2D[np.float64])
assert_type(euclidean(_f64_3d, _f64_1d), onp.Array2D[np.float64])
assert_type(euclidean(_f64_3d, _f64_2d), onp.Array2D[np.float64])
assert_type(euclidean(_f64_3d, _f64_3d), onp.Array2D[np.float64])
assert_type(euclidean(_f64_1d, _f64_1d, w=_f64_2d), onp.ArrayND[np.float64] | Any)
assert_type(euclidean(xp.ones(3), xp.ones(3)), Array)

# sqeuclidean
assert_type(sqeuclidean(_f64_nd, _f64_1d), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(sqeuclidean(_f64_1d, _f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(sqeuclidean(_f16_1d, _f16_1d), np.float16)
assert_type(sqeuclidean(_f32_1d, _f32_1d), np.float32)
assert_type(sqeuclidean(_f80_1d, _f80_1d), np.float128)
assert_type(sqeuclidean(_f64_1d, _f64_1d), np.float64)
assert_type(sqeuclidean(_c128_1d, _f64_1d), np.complex128 | Any)
assert_type(sqeuclidean(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(sqeuclidean(_c128_2d, _f64_1d), onp.ArrayND[np.complex128] | Any)
assert_type(sqeuclidean(xp.ones(3), xp.ones(3)), Array)
