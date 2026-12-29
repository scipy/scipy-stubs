# type-tests for `spatial/_kdtree.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.sparse import coo_array, coo_matrix, dok_array, dok_matrix
from scipy.spatial import KDTree, Rectangle, cKDTree, distance_matrix, minkowski_distance, minkowski_distance_p  # pyrefly:ignore[deprecated]

###

_i64: np.int64
_f32: np.float32

_any_1d: onp.Array1D[Any]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]

class _CKDTreeSub(cKDTree): ...
class _KDTreeSub(KDTree): ...

###
# cKDTree

_ctree: cKDTree[None, None]

assert_type(cKDTree(_f64_2d), cKDTree[None, None])
assert_type(cKDTree(_f64_2d, leafsize=_i64), cKDTree[None, None])
assert_type(cKDTree(_f64_2d, boxsize=_f64_1d), cKDTree[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(cKDTree(_f64_2d, 16, True, False, True, 1.0), cKDTree[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(_CKDTreeSub(_f64_2d), _CKDTreeSub)

assert_type(_ctree.data, onp.Array2D[np.float64])
assert_type(_ctree.leafsize, int)
assert_type(_ctree.m, int)
assert_type(_ctree.n, int)
assert_type(_ctree.size, int)
assert_type(_ctree.boxsize, None)

# cKDTree.query

assert_type(_ctree.query(_f64_1d), tuple[float, int])
assert_type(_ctree.query(_f64_2d), tuple[onp.Array1D[np.float64], onp.Array1D[np.intp]])
assert_type(_ctree.query(_f64_1d, k=3), tuple[onp.Array1D[np.float64] | Any, onp.Array1D[np.intp] | Any])
assert_type(_ctree.query(_f64_2d, k=3), tuple[onp.Array2D[np.float64] | Any, onp.Array2D[np.intp] | Any])
assert_type(_ctree.query(_f64_3d), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any])
assert_type(_ctree.query(_f64_nd), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any])  # pyrefly:ignore[assert-type]
assert_type(_ctree.query(_f64_1d, distance_upper_bound=_f32), tuple[float, int])

# cKDTree.query_ball_point

assert_type(_ctree.query_ball_point(_f64_1d, 1.0), list[int])
assert_type(_ctree.query_ball_point(_f64_1d, 1.0, return_length=True), np.intp)
assert_type(_ctree.query_ball_point(_f64_2d, _f64_1d), onp.ArrayND[np.object_])
assert_type(next(iter(_ctree.query_ball_point(_f64_2d, _f64_1d))), Any)
assert_type(_ctree.query_ball_point(_f64_2d, _f64_1d, return_length=True), onp.Array1D[np.intp])
assert_type(_ctree.query_ball_point(_f64_2d, 1.0), onp.ArrayND[np.object_])
assert_type(_ctree.query_ball_point(_f64_2d, 1.0, return_length=True), onp.Array1D[np.intp])
assert_type(_ctree.query_ball_point(_f64_nd, 1.0), onp.ArrayND[np.object_] | Any)  # pyrefly:ignore[assert-type]
assert_type(_ctree.query_ball_point(_f64_nd, 1.0, return_length=True), onp.ArrayND[np.intp] | Any)  # pyrefly:ignore[assert-type]

# cKDTree.query_pairs

assert_type(_ctree.query_pairs(1.0), set[tuple[int, int]])
assert_type(_ctree.query_pairs(1.0, 2.0, 0.0, "ndarray"), onp.Array2D[np.intp])
assert_type(_ctree.query_pairs(1.0, output_type="ndarray"), onp.Array2D[np.intp])

# cKDTree.count_neighbors

assert_type(_ctree.count_neighbors(_ctree, 1.0), int)
assert_type(_ctree.count_neighbors(_ctree, 1.0, 2.0, (_f64_1d, _f64_1d)), np.float64)
assert_type(_ctree.count_neighbors(_ctree, 1.0, weights=(_f64_1d, None)), np.float64)
assert_type(_ctree.count_neighbors(_ctree, _f64_1d), onp.Array1D[np.intp] | Any)
assert_type(_ctree.count_neighbors(_ctree, _f64_1d, 2.0, (_f64_1d, _f64_1d)), onp.Array1D[np.float64] | Any)
assert_type(_ctree.count_neighbors(_ctree, _f64_1d, weights=(None, _f64_1d)), onp.Array1D[np.float64] | Any)

# cKDTree.sparse_distance_matrix

assert_type(_ctree.sparse_distance_matrix(_ctree, 1.0), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated]  # pyrefly:ignore[deprecated]
assert_type(_ctree.sparse_distance_matrix(_ctree, 1.0, output_type="dok_matrix"), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated]  # pyrefly:ignore[deprecated]
assert_type(_ctree.sparse_distance_matrix(_ctree, 1.0, output_type="dok_array"), dok_array[np.float64])
assert_type(_ctree.sparse_distance_matrix(_ctree, 1.0, output_type="coo_matrix"), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated]  # pyrefly:ignore[deprecated]
assert_type(_ctree.sparse_distance_matrix(_ctree, 1.0, output_type="coo_array"), coo_array[np.float64, tuple[int, int]])
assert_type(_ctree.sparse_distance_matrix(_ctree, 1.0, output_type="dict"), dict[tuple[int, int], float])
assert_type(_ctree.sparse_distance_matrix(_ctree, 1.0, output_type="ndarray"), onp.Array1D[np.void])

###
# Rectangle

_rect = Rectangle(maxes=[1.0, 2.0, 3.0], mins=[0.0, 0.0, 0.0])

assert_type(_rect.maxes, onp.Array1D[np.float64])
assert_type(_rect.mins, onp.Array1D[np.float64])
assert_type(_rect.volume(), np.float64)
assert_type(_rect.split(0, 0.5), tuple[Rectangle[np.float64], Rectangle[np.float64]])
assert_type(_rect.min_distance_point(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(_rect.max_distance_point(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(_rect.min_distance_point(_f64_1d), np.float64)
assert_type(_rect.max_distance_point(_f64_1d), np.float64)
assert_type(_rect.min_distance_point(_f64_2d), onp.ArrayND[np.float64] | Any)
assert_type(_rect.max_distance_point(_f64_2d), onp.ArrayND[np.float64] | Any)
assert_type(_rect.min_distance_point(0.5), np.float64)
assert_type(_rect.min_distance_rectangle(_rect), np.float64)
assert_type(_rect.max_distance_rectangle(_rect), np.float64)

_rect_f32 = Rectangle(_f32_1d, _f32_1d)

assert_type(_rect_f32, Rectangle[np.float32])
assert_type(_rect_f32.maxes, onp.Array1D[np.float32])
assert_type(_rect_f32.mins, onp.Array1D[np.float32])
assert_type(_rect_f32.volume(), np.float32)

assert_subtype[Rectangle[np.float64]](Rectangle(_any_1d, _any_1d))
assert_type(_rect.min_distance_rectangle(_rect_f32), np.float64)

###
# KDTree

_tree: KDTree[None, None]

assert_type(_tree.data, onp.Array2D[np.float64])
assert_type(_tree.leafsize, int)
assert_type(_tree.m, int)
assert_type(_tree.n, int)
assert_type(_tree.maxes, onp.Array1D[np.float64])
assert_type(_tree.mins, onp.Array1D[np.float64])
assert_type(_tree.size, int)
assert_type(_tree.indices, onp.Array1D[np.intp])
assert_type(_tree.boxsize, None)
assert_type(_tree.tree, KDTree.innernode | KDTree.leafnode)

_tree_box: KDTree[onp.Array1D[np.float64], onp.Array1D[np.float64]]

assert_type(KDTree(_f64_2d, boxsize=1.0), KDTree[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(KDTree(_f64_2d, 10, True, False, True, _f64_1d), KDTree[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(_KDTreeSub(_f64_2d), _KDTreeSub)
assert_type(_tree_box.boxsize, onp.Array1D[np.float64])

# KDTree.query

assert_type(_tree.query(_f64_1d), tuple[float, np.intp])
assert_type(_tree.query(_f64_1d, k=3), tuple[onp.Array1D[np.float64] | Any, onp.Array1D[np.intp] | Any])
assert_type(_tree.query(_f64_2d), tuple[onp.Array1D[np.float64], onp.Array1D[np.intp]])
assert_type(_tree.query(_f64_2d, k=3), tuple[onp.Array2D[np.float64] | Any, onp.Array2D[np.intp] | Any])
assert_type(_tree.query(_f64_3d), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any])
assert_type(_tree.query(_f64_nd), tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any])  # pyrefly:ignore[assert-type]
assert_type(_tree.query(_f64_1d, distance_upper_bound=_f32), tuple[float, np.intp])

# KDTree.query_ball_point

assert_type(_tree.query_ball_point(_f64_1d, r=1.0), list[int])
assert_type(_tree.query_ball_point(_f64_1d, r=1.0, return_length=True), np.intp)
assert_type(_tree.query_ball_point(_f64_2d, r=_f64_1d), onp.ArrayND[np.object_])
assert_type(_tree.query_ball_point(_f64_2d, r=_f64_1d, return_length=True), onp.Array1D[np.intp])
assert_type(_ctree.query_ball_point(_f64_3d, 1.0), onp.ArrayND[np.object_] | Any)
assert_type(_ctree.query_ball_point(_f64_3d, 1.0, return_length=True), onp.ArrayND[np.intp] | Any)

# KDTree.query_ball_tree

assert_type(_tree.query_ball_tree(_tree, r=1.0), list[list[int]])

# KDTree.query_pairs

assert_type(_tree.query_pairs(1.0), set[tuple[int, int]])
assert_type(_tree.query_pairs(1.0, output_type="set"), set[tuple[int, int]])
assert_type(_tree.query_pairs(1.0, output_type="ndarray"), onp.Array2D[np.intp])

# KDTree.count_neighbors

assert_type(_tree.count_neighbors(_tree, r=1.0), int)
assert_type(_tree.count_neighbors(_tree, r=1.0, weights=(_f64_1d, _f64_1d)), np.float64)

# KDTree.sparse_distance_matrix

assert_type(_tree.sparse_distance_matrix(_tree, max_distance=1.0), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated]  # pyrefly:ignore[deprecated]
assert_type(_tree.sparse_distance_matrix(_tree, max_distance=1.0, output_type="dok_matrix"), dok_matrix[np.float64])  # pyright:ignore[reportDeprecated]  # pyrefly:ignore[deprecated]
assert_type(_tree.sparse_distance_matrix(_tree, max_distance=1.0, output_type="coo_matrix"), coo_matrix[np.float64])  # pyright:ignore[reportDeprecated]  # pyrefly:ignore[deprecated]
assert_type(_tree.sparse_distance_matrix(_tree, max_distance=1.0, output_type="dict"), dict[tuple[int, int], float])
assert_type(_tree.sparse_distance_matrix(_tree, max_distance=1.0, output_type="ndarray"), onp.Array1D[np.void])

###
# minkowski_distance_p

assert_type(minkowski_distance_p(_f64_1d, _f64_1d), np.float64)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance_p(_c128_1d, _c128_1d), np.float64)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance_p(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance_p(_f64_nd, _f64_1d), Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance_p(_f64_1d, _f64_nd), Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# minkowski_distance

assert_type(minkowski_distance(_f64_1d, _f64_1d), np.float64)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance(_c128_1d, _c128_1d), np.float64)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance(_f64_2d, _f64_1d), onp.ArrayND[np.float64] | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance(_f64_nd, _f64_1d), Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(minkowski_distance(_f64_1d, _f64_nd), Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# distance_matrix

assert_type(distance_matrix(_f64_2d, _f64_2d), onp.Array2D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(distance_matrix(_c128_2d, _c128_2d), onp.Array2D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
