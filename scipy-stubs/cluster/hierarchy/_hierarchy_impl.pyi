# NOTE: mypy incorrectly sees disjoint dtypes as overlapping on numpy>=2.6
# mypy: disable-error-code=overload-overlap
from collections.abc import Callable
from typing import Any, Final, Literal, overload, override, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp
from matplotlib.axes import Axes as _Axes

from scipy._lib._disjoint_set import DisjointSet
from scipy._typing import XPArray
from scipy.spatial.distance._distance import _Metric

__all__ = [
    "ClusterNode",
    "ClusterWarning",
    "DisjointSet",
    "average",
    "centroid",
    "complete",
    "cophenet",
    "correspond",
    "cut_tree",
    "dendrogram",
    "fcluster",
    "fclusterdata",
    "from_mlab_linkage",
    "inconsistent",
    "is_isomorphic",
    "is_monotonic",
    "is_valid_im",
    "is_valid_linkage",
    "leaders",
    "leaves_list",
    "linkage",
    "maxRstat",
    "maxdists",
    "maxinconsts",
    "median",
    "num_obs_linkage",
    "optimal_leaf_ordering",
    "set_link_color_palette",
    "single",
    "to_mlab_linkage",
    "to_tree",
    "ward",
    "weighted",
]

type _LinkageMethod = Literal["single", "complete", "average", "weighted", "centroid", "median", "ward"]
type _ClusterCriterion = Literal["inconsistent", "distance", "maxclust", "monocrit", "maxclust_monocrit"]
type _SortOrder = Literal["ascending", "descending"]
type _TruncateMode = Literal["lastp", "level", "mtica", "none"]
type _Orientation = Literal["top", "bottom", "left", "right"]

@type_check_only
class _DendrogramResult(TypedDict, closed=True):
    icoord: list[list[float]]
    dcoord: list[list[float]]
    ivl: list[str | Any]
    leaves: list[int]
    color_list: list[str]
    leaves_color_list: list[str]

###

class ClusterWarning(UserWarning): ...

# NOTE: this can't be made generic, because mypy doesn't support cyclical generic types (classic mypy...)
class ClusterNode:
    id: Final[int]
    left: Final[ClusterNode | None]
    right: Final[ClusterNode | None]
    dist: Final[float]
    count: Final[int]

    # NOTE: either both `left` and `right` are None, or both are `ClusterNode`
    @overload
    def __init__(
        self: ClusterNode, /, id: int, left: None = None, right: None = None, dist: float = 0.0, count: int = 1
    ) -> None: ...
    @overload
    def __init__(self, /, id: int, left: ClusterNode, right: ClusterNode, dist: float = 0.0, count: int = 1) -> None: ...

    # NOTE: These raise a `ValueError` if passed anything other than `ClusterNode`
    @override
    # pyrefly: ignore [bad-override]
    def __eq__(self, node: ClusterNode, /) -> bool: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
    def __lt__(self, node: ClusterNode, /) -> bool: ...
    def __gt__(self, node: ClusterNode, /) -> bool: ...

    # NOTE: These getters are basically redundant, as the attributes they (directly) return are public anyway
    def get_id(self, /) -> int: ...
    def get_count(self, /) -> int: ...
    def get_left(self, /) -> ClusterNode | None: ...
    def get_right(self, /) -> ClusterNode | None: ...

    # NOTE: True iff `left` (and therefore `right`) is `None`
    def is_leaf(self, /) -> bool: ...

    # NOTE: `func` defaults to `(x) -> x.id`
    @overload
    def pre_order(self, /, func: Callable[[ClusterNode], int] = ...) -> list[int]: ...
    @overload
    def pre_order[T](self, /, func: Callable[[ClusterNode], T]) -> list[T]: ...

#
@overload  # array API
def linkage[ArrayT: XPArray](
    y: ArrayT, method: _LinkageMethod = "single", metric: _Metric = "euclidean", optimal_ordering: bool = False
) -> ArrayT: ...
@overload
def linkage(
    y: onp.ToFloat1D | onp.ToFloat2D,
    method: _LinkageMethod = "single",
    metric: _Metric = "euclidean",
    optimal_ordering: bool = False,
) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def single[ArrayT: XPArray](y: ArrayT) -> ArrayT: ...
@overload
def single(y: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def complete[ArrayT: XPArray](y: ArrayT) -> ArrayT: ...
@overload
def complete(y: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def average[ArrayT: XPArray](y: ArrayT) -> ArrayT: ...
@overload
def average(y: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def weighted[ArrayT: XPArray](y: ArrayT) -> ArrayT: ...
@overload
def weighted(y: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def centroid[ArrayT: XPArray](y: ArrayT) -> ArrayT: ...
@overload
def centroid(y: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def median[ArrayT: XPArray](y: ArrayT) -> ArrayT: ...
@overload
def median(y: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def ward[ArrayT: XPArray](y: ArrayT) -> ArrayT: ...
@overload
def ward(y: onp.ToFloat1D | onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def cophenet[ArrayT: XPArray](Z: ArrayT, Y: None = None) -> ArrayT: ...
@overload  # array API, Y: <given>
def cophenet[ArrayT: XPArray](Z: ArrayT, Y: XPArray) -> tuple[ArrayT, ArrayT]: ...
@overload  # Y: None  (default)
def cophenet(Z: onp.ToFloat2D, Y: None = None) -> onp.Array1D[np.float64]: ...
@overload  # Y: 1d +f64
def cophenet(Z: onp.ToFloat2D, Y: onp.ToFloat64_1D) -> tuple[np.float64, onp.Array1D[np.float64]]: ...
@overload  # Y: 1d ~f80
def cophenet(Z: onp.ToFloat2D, Y: onp.ToJustLongDouble1D) -> tuple[np.longdouble, onp.Array1D[np.float64]]: ...
@overload  # Y: 1d ~c128
def cophenet(Z: onp.ToFloat2D, Y: onp.ToJustComplex128_1D) -> tuple[np.complex128, onp.Array1D[np.float64]]: ...
@overload  # Y: 1d ~c160
def cophenet(Z: onp.ToFloat2D, Y: onp.ToJustCLongDouble1D) -> tuple[np.clongdouble, onp.Array1D[np.float64]]: ...

#
@overload  # array API
def from_mlab_linkage[ArrayT: XPArray](Z: ArrayT) -> ArrayT: ...
@overload
def from_mlab_linkage(Z: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def to_mlab_linkage[ArrayT: XPArray](Z: ArrayT) -> ArrayT: ...
@overload
def to_mlab_linkage(Z: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def inconsistent[ArrayT: XPArray](Z: ArrayT, d: int = 2) -> ArrayT: ...
@overload
def inconsistent(Z: onp.ToFloat2D, d: int = 2) -> onp.Array2D[np.float64]: ...

#
@overload  # array API
def maxinconsts[ArrayT: XPArray](Z: ArrayT, R: XPArray) -> ArrayT: ...
@overload
def maxinconsts(Z: onp.ToFloat2D, R: onp.ToFloat2D) -> onp.Array1D[np.float64]: ...

#
@overload  # array API
def maxdists[ArrayT: XPArray](Z: ArrayT) -> ArrayT: ...
@overload
def maxdists(Z: onp.ToFloat2D) -> onp.Array1D[np.float64]: ...

#
@overload  # array API
def maxRstat[ArrayT: XPArray](Z: ArrayT, R: XPArray, i: int) -> ArrayT: ...
@overload
def maxRstat(Z: onp.ToFloat2D, R: onp.ToFloat2D, i: int) -> onp.Array1D[np.float64]: ...

#
def dendrogram(
    Z: onp.ToFloat2D | XPArray,
    p: int = 30,
    truncate_mode: _TruncateMode | None = None,
    color_threshold: float | Literal["default"] | None = None,
    get_leaves: bool = True,
    orientation: _Orientation = "top",
    labels: onp.ToArray1D | None = None,
    count_sort: _SortOrder | bool = False,
    distance_sort: _SortOrder | bool = False,
    show_leaf_counts: bool = True,
    no_plot: bool = False,
    no_labels: bool = False,
    leaf_font_size: float | None = None,
    leaf_rotation: float | None = None,
    leaf_label_func: Callable[[int], str] | None = None,
    show_contracted: bool = False,
    link_color_func: Callable[[int], str] | None = None,
    ax: _Axes | None = None,
    above_threshold_color: str = "C0",
) -> _DendrogramResult: ...

#
def set_link_color_palette(palette: list[str] | tuple[str, ...] | None) -> None: ...

#
@overload  # array API
def leaves_list[ArrayT: XPArray](Z: ArrayT) -> ArrayT: ...
@overload
def leaves_list(Z: onp.ToFloat2D) -> onp.Array1D[np.int32]: ...

#
@overload
def to_tree(Z: onp.ToFloat2D | XPArray, rd: onp.ToFalse = False) -> ClusterNode: ...
@overload
def to_tree(Z: onp.ToFloat2D | XPArray, rd: onp.ToTrue) -> tuple[ClusterNode, list[ClusterNode]]: ...

#
@overload  # array API
def cut_tree[ArrayT: XPArray](
    Z: ArrayT, n_clusters: onp.ToInt | onp.ToInt1D | None = None, height: onp.ToFloat | onp.ToFloat1D | None = None
) -> ArrayT: ...
@overload
def cut_tree(
    Z: onp.ToFloat2D, n_clusters: onp.ToInt | onp.ToInt1D | None = None, height: onp.ToFloat | onp.ToFloat1D | None = None
) -> onp.Array2D[np.int64]: ...

#
@overload  # array API
def optimal_leaf_ordering[ArrayT: XPArray](Z: ArrayT, y: XPArray, metric: _Metric = "euclidean") -> ArrayT: ...
@overload
def optimal_leaf_ordering(
    Z: onp.ToFloat2D, y: onp.ToFloat1D | onp.ToFloat2D, metric: _Metric = "euclidean"
) -> onp.Array2D[np.float64]: ...

# keep in sync with `is_valid_linkage`
@overload
def is_valid_im(
    R: onp.ToArrayND | XPArray, warning: bool = False, throw: Literal[False] = False, name: str | None = None
) -> bool: ...
@overload
def is_valid_im(
    R: onp.ToJustFloat64_2D | XPArray, warning: bool = False, *, throw: Literal[True], name: str | None = None
) -> bool: ...

# keep in sync with `is_valid_im`
@overload
def is_valid_linkage(
    Z: onp.ToArrayND | XPArray, warning: bool = False, throw: Literal[False] = False, name: str | None = None
) -> bool: ...
@overload
def is_valid_linkage(
    Z: onp.ToJustFloat64_2D | XPArray, warning: bool = False, *, throw: Literal[True], name: str | None = None
) -> bool: ...

#
@overload  # array API
def is_isomorphic[ArrayT: XPArray](T1: ArrayT, T2: XPArray) -> ArrayT: ...
@overload
def is_isomorphic(T1: onp.ToArray1D, T2: onp.ToArray1D) -> np.bool: ...

#
@overload  # array API
def is_monotonic[ArrayT: XPArray](Z: ArrayT) -> ArrayT: ...
@overload
def is_monotonic(Z: onp.ToJustFloat64_2D) -> np.bool: ...

#
def correspond(Z: onp.ToJustFloat64_2D | XPArray, Y: onp.ToFloat1D | XPArray) -> bool: ...
def num_obs_linkage(Z: onp.ToJustFloat64_2D | XPArray) -> int: ...

#
@overload  # array API
def fcluster[ArrayT: XPArray](
    Z: ArrayT,
    t: onp.ToFloat,
    criterion: _ClusterCriterion = "inconsistent",
    depth: int = 2,
    R: XPArray | None = None,
    monocrit: XPArray | None = None,
) -> ArrayT: ...
@overload
def fcluster(
    Z: onp.ToFloat2D,
    t: onp.ToFloat,
    criterion: _ClusterCriterion = "inconsistent",
    depth: int = 2,
    R: None = None,
    monocrit: onp.ToFloat1D | None = None,
) -> onp.Array1D[np.int32]: ...
@overload  # criterion="inconsistent"  (default)
def fcluster(
    Z: onp.ToFloat2D,
    t: onp.ToFloat,
    criterion: Literal["inconsistent"] = "inconsistent",
    depth: int = 2,
    R: onp.ToFloat2D | None = None,
    monocrit: onp.ToFloat1D | None = None,
) -> onp.Array1D[np.int32]: ...

# keep in sync with `fcluster`
@overload  # array API
def fclusterdata[ArrayT: XPArray](
    X: ArrayT,
    t: onp.ToFloat,
    criterion: _ClusterCriterion = "inconsistent",
    metric: _Metric = "euclidean",
    depth: int = 2,
    method: _LinkageMethod = "single",
    R: XPArray | None = None,
) -> ArrayT: ...
@overload
def fclusterdata(
    X: onp.ToFloat2D,
    t: onp.ToFloat,
    criterion: _ClusterCriterion = "inconsistent",
    metric: _Metric = "euclidean",
    depth: int = 2,
    method: _LinkageMethod = "single",
    R: None = None,
) -> onp.Array1D[np.int32]: ...
@overload
def fclusterdata(
    X: onp.ToFloat2D,
    t: onp.ToFloat,
    criterion: Literal["inconsistent"] = "inconsistent",
    metric: _Metric = "euclidean",
    depth: int = 2,
    method: _LinkageMethod = "single",
    R: onp.ToFloat2D | None = None,
) -> onp.Array1D[np.int32]: ...

#
@overload  # array API
def leaders[ArrayT: XPArray](Z: ArrayT, T: XPArray) -> tuple[ArrayT, ArrayT]: ...
@overload
def leaders(Z: onp.ToFloat2D, T: onp.Array1D[np.int32]) -> tuple[onp.Array1D[np.int32], onp.Array1D[np.int32]]: ...
