from typing import Any, Final, Generic, Literal, Never, Self, SupportsIndex, overload, override
from typing_extensions import TypeVar, deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._ckdtree import cKDTree, cKDTreeNode

__all__ = ["KDTree", "Rectangle", "distance_matrix", "minkowski_distance", "minkowski_distance_p"]

###

type _Float1D = onp.Array1D[np.float64]
type _JustAnyShape = tuple[Never, Never, Never, Never]

_FloatT_co = TypeVar("_FloatT_co", bound=npc.floating, default=np.float64 | Any, covariant=True)
_BoxSizeT_co = TypeVar("_BoxSizeT_co", bound=_Float1D | None, default=_Float1D | None, covariant=True)
_BoxSizeDataT_co = TypeVar("_BoxSizeDataT_co", bound=_Float1D | None, default=_Float1D | None, covariant=True)

###

class Rectangle(Generic[_FloatT_co]):
    maxes: onp.Array1D[_FloatT_co]
    mins: onp.Array1D[_FloatT_co]
    m: Final[int]

    @overload  # ~f64, _  (workaround)
    def __init__(self: Rectangle[np.float64], /, maxes: onp.ToJustFloat64_1D, mins: onp.ToFloat1D) -> None: ...
    @overload  # ~f32, ~f32
    def __init__(self: Rectangle[np.float32], /, maxes: onp.ToJustFloat32_1D, mins: onp.ToJustFloat32_1D) -> None: ...
    @overload  # fallback
    def __init__(self: Rectangle[np.float64], /, maxes: onp.ToFloat1D, mins: onp.ToFloat1D) -> None: ...
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...
    def volume(self, /) -> _FloatT_co: ...
    def split(self, /, d: SupportsIndex, split: onp.ToFloat) -> tuple[Self, Self]: ...

    #
    @overload  # ?d  (workaround)
    def min_distance_point(
        self, /, x: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape], p: onp.ToFloat = 2.0
    ) -> np.float64 | Any: ...
    @overload  # 0d | 1d
    def min_distance_point(self, /, x: onp.ToFloat | onp.ToFloatStrict1D, p: onp.ToFloat = 2.0) -> np.float64: ...
    @overload  # fallback
    def min_distance_point(self, /, x: onp.ToFloatND, p: onp.ToFloat = 2.0) -> onp.ArrayND[np.float64] | Any: ...

    #
    @overload  # ?d  (workaround)
    def max_distance_point(
        self, /, x: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape], p: onp.ToFloat = 2.0
    ) -> np.float64 | Any: ...
    @overload  # 0d | 1d
    def max_distance_point(self, /, x: onp.ToFloat | onp.ToFloatStrict1D, p: onp.ToFloat = 2.0) -> np.float64: ...
    @overload  # fallback
    def max_distance_point(self, /, x: onp.ToFloatND, p: onp.ToFloat = 2.0) -> onp.ArrayND[np.float64] | Any: ...

    #
    def min_distance_rectangle(self, /, other: Rectangle[npc.floating], p: onp.ToFloat = 2.0) -> np.float64: ...
    def max_distance_rectangle(self, /, other: Rectangle[npc.floating], p: onp.ToFloat = 2.0) -> np.float64: ...

class KDTree(cKDTree[_BoxSizeT_co, _BoxSizeDataT_co], Generic[_BoxSizeT_co, _BoxSizeDataT_co]):
    class node:
        @staticmethod
        def _create(ckdtree_node: cKDTreeNode | None = None) -> KDTree.leafnode | KDTree.innernode: ...
        def __init__(self, /, ckdtree_node: cKDTreeNode | None = None) -> None: ...
        def __lt__(self, other: object, /) -> bool: ...
        def __gt__(self, other: object, /) -> bool: ...
        def __le__(self, other: object, /) -> bool: ...
        def __ge__(self, other: object, /) -> bool: ...
        @override
        def __eq__(self, other: object, /) -> bool: ...

    class leafnode(node):
        @property
        def idx(self, /) -> onp.ArrayND[np.intp]: ...
        @property
        def children(self, /) -> int: ...

    class innernode(node):
        less: Final[KDTree.innernode | KDTree.leafnode]
        greater: Final[KDTree.innernode | KDTree.leafnode]

        def __init__(self, /, ckdtreenode: cKDTreeNode) -> None: ...
        @property
        def split_dim(self, /) -> int: ...
        @property
        def split(self, /) -> float: ...
        @property
        def children(self, /) -> int: ...

    @property
    @override
    def tree(self, /) -> KDTree.innernode | KDTree.leafnode: ...  # type:ignore[override] # pyright:ignore[reportIncompatibleMethodOverride] # pyrefly:ignore[bad-override] # ty:ignore[incompatible-property-override]

    #
    @overload
    def __init__(
        self: KDTree[None, None],
        /,
        data: onp.ToFloat2D,
        leafsize: onp.ToInt = 10,
        compact_nodes: bool = True,
        copy_data: bool = False,
        balanced_tree: bool = True,
        boxsize: None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: KDTree[_Float1D, _Float1D],
        /,
        data: onp.ToFloat2D,
        leafsize: onp.ToInt = 10,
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
        leafsize: onp.ToInt = 10,
        compact_nodes: bool = True,
        copy_data: bool = False,
        balanced_tree: bool = True,
        boxsize: onp.ToFloat | onp.ToFloat1D | None = None,
    ) -> None: ...

    #
    @override  # type:ignore[override]
    @overload  # ?d  (workaround)
    def query(  # pyrefly:ignore[bad-override]
        self,
        /,
        x: onp.ArrayND[npc.floating | npc.integer | np.bool, tuple[Never, Never, Never, Never]],
        k: onp.ToInt | onp.ToInt1D = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: onp.ToFloat = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = 1,
    ) -> tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any]: ...
    @overload  # 1d, k=1
    def query(
        self,
        /,
        x: onp.ToFloatStrict1D,
        k: Literal[1] = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: onp.ToFloat = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = 1,
    ) -> tuple[float, np.intp]: ...
    @overload  # 1d
    def query(
        self,
        /,
        x: onp.ToFloatStrict1D,
        k: onp.ToInt | onp.ToInt1D,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: onp.ToFloat = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = 1,
    ) -> tuple[onp.Array1D[np.float64] | Any, onp.Array1D[np.intp] | Any]: ...
    @overload  # 2d, k=1
    def query(
        self,
        /,
        x: onp.ToFloatStrict2D,
        k: Literal[1] = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: onp.ToFloat = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = 1,
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.intp]]: ...
    @overload  # 2d
    def query(
        self,
        /,
        x: onp.ToFloatStrict2D,
        k: onp.ToInt | onp.ToInt1D,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: onp.ToFloat = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = 1,
    ) -> tuple[onp.Array2D[np.float64] | Any, onp.Array2D[np.intp] | Any]: ...
    @overload  # fallback
    def query(  # pyright:ignore[reportIncompatibleMethodOverride]  # ty:ignore[incompatible-method-override]
        self,
        /,
        x: onp.ToFloatND,
        k: onp.ToInt | onp.ToInt1D = 1,
        eps: onp.ToFloat = 0.0,
        p: onp.ToFloat = 2.0,
        distance_upper_bound: onp.ToFloat = float("inf"),  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
        workers: int | None = 1,
    ) -> tuple[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.intp] | Any]: ...

@overload  # ?d, nd  (workaround)
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance_p(x: onp.ArrayND[npc.number | np.bool, _JustAnyShape], y: onp.ToComplexND, p: float = 2.0) -> Any: ...
@overload  # nd, ?d  (workaround)
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance_p(x: onp.ToComplexND, y: onp.ArrayND[npc.number | np.bool, _JustAnyShape], p: float = 2.0) -> Any: ...
@overload  # 1d, 1d
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance_p(x: onp.ToComplexStrict1D, y: onp.ToComplexStrict1D, p: float = 2.0) -> np.float64: ...
@overload  # fallback
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance_p(x: onp.ToComplexND, y: onp.ToComplexND, p: float = 2.0) -> onp.ArrayND[np.float64] | Any: ...

#
@overload  # ?d, nd  (workaround)
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance(x: onp.ArrayND[npc.number | np.bool, _JustAnyShape], y: onp.ToComplexND, p: float = 2.0) -> Any: ...
@overload  # nd, ?d  (workaround)
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance(x: onp.ToComplexND, y: onp.ArrayND[npc.number | np.bool, _JustAnyShape], p: float = 2.0) -> Any: ...
@overload  # 1d, 1d
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance(x: onp.ToComplexStrict1D, y: onp.ToComplexStrict1D, p: float = 2.0) -> np.float64: ...
@overload  # fallback
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.minkowski` and will be removed in SciPy 2.1.0.")
def minkowski_distance(x: onp.ToComplexND, y: onp.ToComplexND, p: float = 2.0) -> onp.ArrayND[np.float64] | Any: ...

#
@deprecated("This function is deprecated in favor of `scipy.spatial.distance.cdist` and will be removed in SciPy 2.1.0.")
def distance_matrix(
    x: onp.ToComplexND, y: onp.ToComplexND, p: float = 2.0, threshold: int = 1_000_000
) -> onp.Array2D[np.float64]: ...
