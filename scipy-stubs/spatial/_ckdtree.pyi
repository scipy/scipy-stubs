from typing import Any, Generic, Literal as L, Never, Protocol, overload, override, type_check_only
from typing_extensions import TypeVar, deprecated, disjoint_base

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse import coo_array, coo_matrix, dok_array, dok_matrix

__all__ = ["cKDTree"]

###

type _Weights = onp.ToFloatND | tuple[onp.ToFloatND, onp.ToFloatND | None] | tuple[onp.ToFloatND | None, onp.ToFloatND]
type _Indices = onp.Array1D[np.intp]
type _Float1D = onp.Array1D[np.float64]
type _Float2D = onp.Array2D[np.float64]

type _JustAnyShape = tuple[Never, Never, Never, Never]  # workaround for https://github.com/microsoft/pyright/issues/10232

_NodeT_co = TypeVar("_NodeT_co", bound=_KDTreeNode | None, default=_KDTreeNode | None, covariant=True)
_BoxSizeT_co = TypeVar("_BoxSizeT_co", bound=_Float1D | None, default=_Float1D | None, covariant=True)
_BoxSizeDataT_co = TypeVar("_BoxSizeDataT_co", bound=_Float1D | None, default=_Float1D | None, covariant=True)

@type_check_only
class _CythonMixin:
    def __setstate_cython__(self, pyx_state: object, /) -> None: ...
    def __reduce_cython__(self, /) -> None: ...

# workaround for mypy's lack of cyclical TypeVar support
@type_check_only
class _KDTreeNode(Protocol):
    @property
    def level(self, /) -> int: ...
    @property
    def split_dim(self, /) -> int: ...
    @property
    def split(self, /) -> float: ...
    @property
    def children(self, /) -> int: ...
    @property
    def data_points(self, /) -> _Float2D: ...
    @property
    def indices(self, /) -> _Indices: ...
    @property
    def start_idx(self, /) -> int: ...
    @property
    def end_idx(self, /) -> int: ...
    @property
    def lesser(self, /) -> _KDTreeNode | None: ...
    @property
    def greater(self, /) -> _KDTreeNode | None: ...

###

@disjoint_base
class cKDTreeNode(_CythonMixin, _KDTreeNode, Generic[_NodeT_co]):
    @property
    @override
    def lesser(self, /) -> _NodeT_co: ...
    @property
    @override
    def greater(self, /) -> _NodeT_co: ...

@disjoint_base
class cKDTree(_CythonMixin, Generic[_BoxSizeT_co, _BoxSizeDataT_co]):
    @property
    def data(self, /) -> _Float2D: ...
    @property
    def leafsize(self, /) -> int: ...
    @property
    def m(self, /) -> int: ...
    @property
    def n(self, /) -> int: ...
    @property
    def maxes(self, /) -> _Float1D: ...
    @property
    def mins(self, /) -> _Float1D: ...
    @property
    def tree(self, /) -> cKDTreeNode: ...
    @property
    def size(self, /) -> int: ...
    @property
    def indices(self, /) -> _Indices: ...
    @property
    def boxsize(self, /) -> _BoxSizeT_co: ...
    boxsize_data: _BoxSizeDataT_co

    #
    @overload
    def __init__(
        self: cKDTree[None, None],
        /,
        data: onp.ToFloat2D,
        leafsize: int = 16,
        compact_nodes: bool = True,
        copy_data: bool = False,
        balanced_tree: bool = True,
        boxsize: None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: cKDTree[_Float1D, _Float1D],
        /,
        data: onp.ToFloat2D,
        leafsize: int = 16,
        compact_nodes: bool = True,
        copy_data: bool = False,
        balanced_tree: bool = True,
        boxsize: onp.ToFloat | onp.ToFloat1D = ...,
    ) -> None: ...
    @overload
    def __init__(
        self,
        /,
        data: onp.ToFloat2D,
        leafsize: int = 16,
        compact_nodes: bool = True,
        copy_data: bool = False,
        balanced_tree: bool = True,
        boxsize: onp.ToFloat | onp.ToFloat1D | None = None,
    ) -> None: ...

    #
    @overload  # ?d  (workaround)
    def query(
        self,
        /,
        x: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
        k: onp.ToInt | onp.ToInt1D = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: float = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = None,
    ) -> tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any]: ...
    @overload  # 1d, k=1
    def query(
        self,
        /,
        x: onp.ToFloatStrict1D,
        k: L[1] = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: float = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = None,
    ) -> tuple[float, int]: ...
    @overload  # 1d
    def query(
        self,
        /,
        x: onp.ToFloatStrict1D,
        k: onp.ToInt | onp.ToInt1D,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: float = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = None,
    ) -> tuple[onp.Array1D[np.float64] | Any, onp.Array1D[np.intp] | Any]: ...
    @overload  # 2d, k=1
    def query(
        self,
        /,
        x: onp.ToFloatStrict2D,
        k: L[1] = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: float = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.intp]]: ...
    @overload  # 2d
    def query(
        self,
        /,
        x: onp.ToFloatStrict2D,
        k: onp.ToInt | onp.ToInt1D,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: float = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = None,
    ) -> tuple[onp.Array2D[np.float64] | Any, onp.Array2D[np.intp] | Any]: ...
    @overload  # fallback
    def query(
        self,
        /,
        x: onp.ToFloatND,
        k: onp.ToInt | onp.ToInt1D = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: float = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = None,
    ) -> tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any]: ...

    #
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
        r: onp.ToFloat | onp.ToFloatND,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        return_length: L[False] = False,
    ) -> onp.ArrayND[np.object_] | Any: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
        r: onp.ToFloat | onp.ToFloatND,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        *,
        return_length: L[True],
    ) -> onp.ArrayND[np.intp] | Any: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatStrict1D,
        r: onp.ToFloat,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        return_length: L[False] = False,
    ) -> list[int]: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatStrict1D,
        r: onp.ToFloat,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        *,
        return_length: L[True],
    ) -> np.intp: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatStrict2D,
        r: onp.ToFloat,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        return_length: L[False] = False,
    ) -> onp.Array1D[np.object_]: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatStrict2D,
        r: onp.ToFloat,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        *,
        return_length: L[True],
    ) -> onp.Array1D[np.intp]: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatND,
        r: onp.ToFloatND,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        return_length: L[False] = False,
    ) -> onp.ArrayND[np.object_]: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatND,
        r: onp.ToFloatND,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        *,
        return_length: L[True],
    ) -> onp.ArrayND[np.intp]: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatND,
        r: onp.ToFloat | onp.ToFloatND,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = 0.0,
        workers: int | None = None,
        return_sorted: bool | None = None,
        return_length: L[False] = False,
    ) -> list[int] | onp.ArrayND[np.object_]: ...
    @overload
    def query_ball_point(
        self,
        /,
        x: onp.ToFloatND,
        r: onp.ToFloat | onp.ToFloatND,
        p: onp.ToFloat = 2.0,
        eps: onp.ToFloat = ...,  # # stubdefaulter: ignore[missing-default]
        workers: int | None = None,
        return_sorted: bool | None = None,
        *,
        return_length: L[True],
    ) -> np.intp | onp.ArrayND[np.intp]: ...

    #
    def query_ball_tree(
        self, /, other: cKDTree, r: onp.ToFloat, p: onp.ToFloat = 2.0, eps: onp.ToFloat = 0.0
    ) -> list[list[int]]: ...

    #
    @overload
    def query_pairs(
        self, /, r: onp.ToFloat, p: onp.ToFloat = 2.0, eps: onp.ToFloat = 0.0, output_type: L["set"] = "set"
    ) -> set[tuple[int, int]]: ...
    @overload
    def query_pairs(
        self, /, r: onp.ToFloat, p: onp.ToFloat, eps: onp.ToFloat, output_type: L["ndarray"]
    ) -> onp.Array2D[np.intp]: ...
    @overload
    def query_pairs(
        self, /, r: onp.ToFloat, p: onp.ToFloat = 2.0, eps: onp.ToFloat = 0.0, *, output_type: L["ndarray"]
    ) -> onp.Array2D[np.intp]: ...

    #
    @overload
    def count_neighbors(
        self,
        /,
        other: cKDTree,
        r: onp.ToFloat,
        p: onp.ToFloat = 2.0,
        weights: tuple[None, None] | None = None,
        cumulative: bool = True,
    ) -> int: ...
    @overload
    def count_neighbors(
        self, /, other: cKDTree, r: onp.ToFloat, p: onp.ToFloat, weights: _Weights, cumulative: bool = True
    ) -> np.float64: ...
    @overload
    def count_neighbors(
        self, /, other: cKDTree, r: onp.ToFloat, p: onp.ToFloat = 2.0, *, weights: _Weights, cumulative: bool = True
    ) -> np.float64: ...
    @overload
    def count_neighbors(
        self,
        /,
        other: cKDTree,
        r: onp.ToFloat | onp.ToFloat1D,
        p: onp.ToFloat = 2.0,
        weights: tuple[None, None] | None = None,
        cumulative: bool = True,
    ) -> onp.Array1D[np.intp] | Any: ...
    @overload
    def count_neighbors(
        self, /, other: cKDTree, r: onp.ToFloat | onp.ToFloat1D, p: onp.ToFloat, weights: _Weights, cumulative: bool = True
    ) -> onp.Array1D[np.float64] | Any: ...
    @overload
    def count_neighbors(
        self,
        /,
        other: cKDTree,
        r: onp.ToFloat | onp.ToFloat1D,
        p: onp.ToFloat = 2.0,
        *,
        weights: _Weights,
        cumulative: bool = True,
    ) -> onp.Array1D[np.float64] | Any: ...

    #
    @overload
    @deprecated(
        'The default value for `output_type` is changing to "dok_array" in v2.2; "dok_matrix" will no longer be supported.'
    )
    def sparse_distance_matrix(
        self,
        /,
        other: cKDTree,
        max_distance: onp.ToFloat,
        p: onp.ToFloat = 2.0,
        output_type: L["dok_matrix"] | op.JustObject = ...,
    ) -> dok_matrix[np.float64]: ...
    @overload
    def sparse_distance_matrix(
        self, /, other: cKDTree, max_distance: onp.ToFloat, p: onp.ToFloat = 2.0, *, output_type: L["dok_array"]
    ) -> dok_array[np.float64]: ...
    @overload
    @deprecated('`output_type="coo_matrix"` will no longer be supported in v2.2. Use "coo_array" instead.')
    def sparse_distance_matrix(
        self, /, other: cKDTree, max_distance: onp.ToFloat, p: onp.ToFloat = 2.0, *, output_type: L["coo_matrix"]
    ) -> coo_matrix[np.float64]: ...
    @overload
    def sparse_distance_matrix(
        self, /, other: cKDTree, max_distance: onp.ToFloat, p: onp.ToFloat = 2.0, *, output_type: L["coo_array"]
    ) -> coo_array[np.float64, tuple[int, int]]: ...
    @overload
    def sparse_distance_matrix(
        self, /, other: cKDTree, max_distance: onp.ToFloat, p: onp.ToFloat = 2.0, *, output_type: L["dict"]
    ) -> dict[tuple[int, int], float]: ...
    @overload
    def sparse_distance_matrix(
        self, /, other: cKDTree, max_distance: onp.ToFloat, p: onp.ToFloat = 2.0, *, output_type: L["ndarray"]
    ) -> onp.Array1D[np.void]: ...
