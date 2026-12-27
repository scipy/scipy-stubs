from collections.abc import Iterator
from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.cluster.hierarchy import (
    ClusterNode,
    DisjointSet,
    average,
    centroid,
    complete,
    cophenet,
    correspond,
    cut_tree,
    dendrogram,
    fcluster,
    fclusterdata,
    from_mlab_linkage,
    inconsistent,
    is_isomorphic,
    is_monotonic,
    is_valid_im,
    is_valid_linkage,
    leaders,
    leaves_list,
    linkage,
    maxRstat,
    maxdists,
    maxinconsts,
    median,
    num_obs_linkage,
    optimal_leaf_ordering,
    set_link_color_palette,
    single,
    to_mlab_linkage,
    to_tree,
    ward,
    weighted,
)

###

_py_s_1d: list[str]
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]
_py_f_2d: list[list[float]]

_i32_1d: onp.Array1D[np.int32]
_i64_1d: onp.Array1D[np.int64]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f80_1d: onp.Array1D[npc.floating80]
_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_c160_1d: onp.Array1D[npc.complexfloating160]

def _metric_0d(u: onp.Array1D[np.float64], v: onp.Array1D[np.float64]) -> onp.Array0D[np.float64]: ...

###

# fcluster
assert_type(fcluster(_f64_2d, 1.5), onp.Array1D[np.int32])
assert_type(fcluster(_f64_2d, t=1.5), onp.Array1D[np.int32])
assert_type(fcluster(_f64_2d, 1.5, "inconsistent", R=_f64_2d), onp.Array1D[np.int32])
assert_type(fcluster(linkage(xp.ones(3)), 1.5), Array)
# fclusterdata
assert_type(fclusterdata(_f64_2d, 1.5), onp.Array1D[np.int32])
assert_type(fclusterdata(_f64_2d, t=1.5), onp.Array1D[np.int32])
assert_type(fclusterdata(_f64_2d, 1.5, "inconsistent", R=_py_f_2d), onp.Array1D[np.int32])
assert_type(fclusterdata(xp.ones((3, 2)), 1.5), Array)
assert_type(fclusterdata(_f64_2d, 1.5, metric=_metric_0d), onp.Array1D[np.int32])
# leaders
assert_type(leaders(_f64_2d, _i32_1d), tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]])
assert_type(leaders(linkage(xp.ones(3)), fcluster(linkage(xp.ones(3)), 1.5)), tuple[Array, Array])

###

# linkage
assert_type(linkage(_f64_1d), onp.Array2D[np.float64])
assert_type(linkage(_f64_2d), onp.Array2D[np.float64])
assert_type(linkage(xp.ones(3)), Array)
assert_type(linkage(_f64_2d, metric=_metric_0d), onp.Array2D[np.float64])
# linkage aliases
assert_type(single(_f64_2d), onp.Array2D[np.float64])
assert_type(complete(_f64_2d), onp.Array2D[np.float64])
assert_type(average(_f64_2d), onp.Array2D[np.float64])
assert_type(weighted(_f64_2d), onp.Array2D[np.float64])
assert_type(centroid(_f64_2d), onp.Array2D[np.float64])
assert_type(median(_f64_2d), onp.Array2D[np.float64])
assert_type(ward(_f64_2d), onp.Array2D[np.float64])
assert_type(single(xp.ones(3)), Array)
assert_type(complete(xp.ones(3)), Array)
assert_type(average(xp.ones(3)), Array)
assert_type(weighted(xp.ones(3)), Array)
assert_type(centroid(xp.ones(3)), Array)
assert_type(median(xp.ones(3)), Array)
assert_type(ward(xp.ones(3)), Array)

###

# cophenet
assert_type(cophenet(_f64_2d), onp.Array1D[np.float64])
assert_type(cophenet(_f64_2d, _i64_1d), tuple[np.float64, onp.Array1D[np.float64]])
assert_type(cophenet(_f64_2d, _f32_1d), tuple[np.float64, onp.Array1D[np.float64]])
assert_type(cophenet(_f64_2d, _f64_1d), tuple[np.float64, onp.Array1D[np.float64]])
assert_type(cophenet(_f64_2d, _f80_1d), tuple[np.longdouble, onp.Array1D[np.float64]])
assert_type(cophenet(_f64_2d, _c128_1d), tuple[np.complex128, onp.Array1D[np.float64]])
assert_type(cophenet(_f64_2d, _c160_1d), tuple[np.clongdouble, onp.Array1D[np.float64]])
assert_type(cophenet(_f64_2d, _py_f_1d), tuple[np.float64, onp.Array1D[np.float64]])
assert_type(cophenet(_f64_2d, _py_c_1d), tuple[np.complex128, onp.Array1D[np.float64]])
assert_type(cophenet(linkage(xp.ones(3))), Array)
assert_type(cophenet(linkage(xp.ones(3)), xp.ones(3)), tuple[Array, Array])
# {from,to}_mlab_linkage
assert_type(from_mlab_linkage(_f64_2d), onp.Array2D[np.float64])
assert_type(to_mlab_linkage(_f64_2d), onp.Array2D[np.float64])
assert_type(from_mlab_linkage(to_mlab_linkage(linkage(xp.ones(3)))), Array)
assert_type(to_mlab_linkage(linkage(xp.ones(3))), Array)
# inconsistent
assert_type(inconsistent(_f64_2d), onp.Array2D[np.float64])
assert_type(inconsistent(linkage(xp.ones(3))), Array)
# maxinconsts
assert_type(maxinconsts(_f64_2d, _f64_2d), onp.Array1D[np.float64])
assert_type(maxinconsts(linkage(xp.ones(3)), inconsistent(linkage(xp.ones(3)))), Array)
# maxdists
assert_type(maxdists(_f64_2d), onp.Array1D[np.float64])
assert_type(maxdists(linkage(xp.ones(3))), Array)
# maxRstat
assert_type(maxRstat(_f64_2d, _f64_2d, 0), onp.Array1D[np.float64])
assert_type(maxRstat(linkage(xp.ones(3)), inconsistent(linkage(xp.ones(3))), 0), Array)

###

# dendrogram
assert_type(dendrogram(_f64_2d)["color_list"], list[str])
assert_type(dendrogram(_f64_2d, color_threshold="default")["color_list"], list[str])
assert_type(dendrogram(_f64_2d)["icoord"], list[list[float]])
assert_type(dendrogram(_f64_2d)["dcoord"], list[list[float]])
assert_type(dendrogram(_f64_2d)["ivl"], list[str | Any])
assert_type(dendrogram(_f64_2d)["leaves"], list[int])
assert_type(dendrogram(_f64_2d)["leaves_color_list"], list[str])
assert_type(dendrogram(_f64_2d, labels=_py_i_1d)["leaves"], list[int])
assert_type(dendrogram(_f64_2d, truncate_mode="mtica")["leaves"], list[int])
assert_type(dendrogram(_f64_2d, truncate_mode="none")["leaves"], list[int])
assert_type(dendrogram(linkage(xp.ones(3)))["leaves"], list[int])
# set_link_color_palette
assert_type(set_link_color_palette(["red", "green", "blue"]), None)

###

# leaves_list
assert_type(leaves_list(_f64_2d), onp.Array1D[np.int32])
assert_type(leaves_list(linkage(xp.ones(3))), Array)
# to_tree
assert_type(to_tree(_f64_2d), ClusterNode)
assert_type(to_tree(_f64_2d, False), ClusterNode)
assert_type(to_tree(_f64_2d, True), tuple[ClusterNode, list[ClusterNode]])
assert_type(to_tree(linkage(xp.ones(3))), ClusterNode)
# cut_tree
assert_type(cut_tree(_f64_2d), onp.Array2D[np.int64])
assert_type(cut_tree(_f64_2d, n_clusters=_i32_1d), onp.Array2D[np.int64])
assert_type(cut_tree(_f64_2d, height=_f64_1d), onp.Array2D[np.int64])
assert_type(cut_tree(_f64_2d, n_clusters=3), onp.Array2D[np.int64])
assert_type(cut_tree(_f64_2d, height=0.5), onp.Array2D[np.int64])
assert_type(cut_tree(linkage(xp.ones(3))), Array)
# optimal_leaf_order
assert_type(optimal_leaf_ordering(_f64_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(optimal_leaf_ordering(linkage(xp.ones(3)), xp.ones(3)), Array)
assert_type(optimal_leaf_ordering(_f64_2d, _py_f_2d, _metric_0d), onp.Array2D[np.float64])

###

# is_valid_im
assert_type(is_valid_im(_f64_2d), bool)
assert_type(is_valid_im(_c128_2d), bool)
assert_type(is_valid_im(_f64_2d, throw=True), bool)
assert_type(is_valid_im(linkage(xp.ones(3))), bool)
# pyrefly: ignore [no-matching-overload]
is_valid_im(_c128_2d, throw=True)  # type:ignore[call-overload]  # pyright:ignore[reportArgumentType, reportCallIssue]
# is_valid_linkage
assert_type(is_valid_linkage(_f64_2d), bool)
assert_type(is_valid_linkage(_c128_2d), bool)
assert_type(is_valid_linkage(_f64_2d, throw=True), bool)
assert_type(is_valid_linkage(linkage(xp.ones(3))), bool)
# pyrefly: ignore [no-matching-overload]
is_valid_linkage(_c128_2d, throw=True)  # type:ignore[call-overload]  # pyright:ignore[reportArgumentType, reportCallIssue]
# is_isomorphic
assert_type(is_isomorphic(_f64_1d, _f64_1d), np.bool)
assert_type(is_isomorphic(_c128_1d, _c128_1d), np.bool)
assert_type(is_isomorphic(_c160_1d, _c160_1d), np.bool)
assert_type(is_isomorphic(xp.ones(3), xp.ones(3)), Array)
# is_monotonic
assert_type(is_monotonic(_f64_2d), np.bool)
assert_type(is_monotonic(linkage(xp.ones(3))), Array)
# corresponds
assert_type(correspond(_f64_2d, _f64_1d), bool)
assert_type(correspond(linkage(xp.ones(3)), xp.ones(3)), bool)
# num_obs_linkage
assert_type(num_obs_linkage(_f64_2d), int)
assert_type(num_obs_linkage(linkage(xp.ones(3))), int)

###

# DisjointSet

# DisjointSet(Iterable[T]) produces a DisjointSet[T] with universal set of type T.
assert_type(DisjointSet(_py_s_1d), DisjointSet[str])
assert_type(DisjointSet(_py_i_1d), DisjointSet[int])
# NOTE: `assert_type` fails with numpy arrays for numpy<2.2
assert_subtype[DisjointSet[np.int32]](DisjointSet(_i32_1d))
assert_subtype[DisjointSet[np.int64]](DisjointSet(_i64_1d))
# DisjointSet() produces a DisjointSet[Any] because T is unbound.
assert_type(DisjointSet(), DisjointSet[Any])

_disjoint_set_str: DisjointSet[str]
_disjoint_set_i64: DisjointSet[np.int64]

# __iter__ produces an iterator over the universal set.
assert_type(iter(_disjoint_set_str), Iterator[str])
assert_type(iter(_disjoint_set_i64), Iterator[np.int64])

# __len__ returns the length of the universal set
assert_type(len(_disjoint_set_str), int)

# __contains__ accepts an element of the universal set and returns a boolean
assert_type("a" in _disjoint_set_str, bool)
assert_type(np.int64(2) in _disjoint_set_i64, bool)

# __getitem__ returns an element of the universal set
assert_type(_disjoint_set_str["a"], str)
# pyrefly: ignore [bad-index]
_disjoint_set_str[1]  # type: ignore[index]  # pyright: ignore[reportArgumentType]
assert_type(_disjoint_set_i64[np.int64(1)], np.int64)

# add accepts an element of type T and adds it to the data structure (i.e. returns None)
assert_type(_disjoint_set_str.add("a"), None)
# pyrefly: ignore [bad-argument-type]
_disjoint_set_str.add(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(_disjoint_set_i64.add(np.int64(1)), None)

# merge accepts two elements of type T and returns a boolean indicating if they belonged to the same subset
assert_type(_disjoint_set_str.merge("a", "b"), bool)
# pyrefly: ignore [bad-argument-type]
_disjoint_set_str.merge(1, 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(_disjoint_set_i64.merge(np.int64(1), np.int64(2)), bool)

# connected accepts two elements of type T and returns a boolean indicating if they belonged to the same subset
assert_type(_disjoint_set_str.connected("a", "b"), bool)
# pyrefly: ignore [bad-argument-type]
_disjoint_set_str.connected(1, 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(_disjoint_set_i64.connected(np.int64(1), np.int64(2)), bool)

# subset accepts one element of type T and returns its containing subset.
assert_type(_disjoint_set_str.subset("a"), set[str])
# pyrefly: ignore [bad-argument-type]
_disjoint_set_str.subset(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(_disjoint_set_i64.subset(np.int64(1)), set[np.int64])

# subset_size accepts one element of type T and returns the *size* of its subset.
assert_type(_disjoint_set_str.subset_size("a"), int)
# pyrefly: ignore [bad-argument-type]
_disjoint_set_str.subset_size(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(_disjoint_set_i64.subset_size(np.int64(1)), int)

# subsets returns a list of all subsets of type T
assert_type(_disjoint_set_str.subsets(), list[set[str]])
assert_type(_disjoint_set_i64.subsets(), list[set[np.int64]])
