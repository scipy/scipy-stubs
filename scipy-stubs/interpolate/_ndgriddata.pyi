import types
from _typeshed import Incomplete
from typing import Any, Generic, Literal, TypedDict, Unpack, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray
from scipy.spatial import Delaunay, KDTree

__all__ = ["CloughTocher2DInterpolator", "LinearNDInterpolator", "NearestNDInterpolator", "griddata"]

###

_CT_co = TypeVar("_CT_co", bound=npc.inexact64, default=np.float64, covariant=True)

type _Method = Literal["nearest", "linear", "cubic"]
type _ToXi = onp.ToFloat1D | onp.ToFloat2D | tuple[onp.ToFloat | onp.ToFloatND, ...]

@type_check_only
class _TreeOptions(TypedDict, total=False):
    leafsize: onp.ToJustInt
    compact_nodes: bool
    copy_data: bool
    balanced_tree: bool
    boxsize: onp.ToFloat | onp.ToFloatND | None

@type_check_only
class _QueryOptions(TypedDict, total=False):
    eps: onp.ToFloat
    p: onp.ToFloat
    distance_upper_bound: onp.ToFloat
    workers: int
    simplex_tolerance: float

###

class _NDInterpolatorWrapper(Generic[_CT_co]):
    @classmethod
    def __class_getitem__(cls, arg: type | object, /) -> types.GenericAlias: ...

    #
    @property
    def points(self, /) -> onp.Array2D[np.float64]: ...
    @property
    def values(self, /) -> onp.ArrayND[_CT_co]: ...
    @property
    def scale(self, /) -> onp.Array1D[np.float64] | None: ...
    @property
    def offset(self, /) -> onp.Array1D[np.float64]: ...  # only if rescale=True
    @property
    def tri(self, /) -> Delaunay | None: ...
    @property
    def fill_value(self, /) -> float | Any: ...
    @property
    def is_complex(self, /) -> bool: ...
    @property
    def values_shape(self, /) -> tuple[Any, ...]: ...

    #
    def __call__(self, /, *args: onp.ToFloat | onp.ToFloatND, simplex_tolerance: float = 1.0) -> onp.ArrayND[_CT_co]: ...

class NearestNDInterpolator(_NDInterpolatorWrapper[_CT_co], Generic[_CT_co]):
    @property
    def tree(self, /) -> KDTree: ...

    #
    @overload
    def __init__(
        self: NearestNDInterpolator[np.float64],
        /,
        x: onp.ToFloat2D | Delaunay,
        y: onp.ToFloatND,
        rescale: bool = False,
        tree_options: _TreeOptions | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: NearestNDInterpolator[np.complex128],
        /,
        x: onp.ToFloat2D | Delaunay,
        y: onp.ToJustComplex128_ND,
        rescale: bool = False,
        tree_options: _TreeOptions | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: NearestNDInterpolator[Any],
        /,
        x: onp.ToFloat2D | Delaunay,
        y: onp.ToComplexND,
        rescale: bool = False,
        tree_options: _TreeOptions | None = None,
    ) -> None: ...

    #
    @override
    def __call__(self, /, *args: onp.ToFloat | onp.ToFloatND, **query_options: Unpack[_QueryOptions]) -> onp.ArrayND[_CT_co]: ...

class LinearNDInterpolator(_NDInterpolatorWrapper[_CT_co], Generic[_CT_co]):
    @property
    @override
    def tri(self, /) -> Delaunay: ...

    #
    @overload
    def __init__(
        self: LinearNDInterpolator[np.float64],
        /,
        points: onp.ToFloat2D | Delaunay,
        values: onp.ToFloatND,
        fill_value: onp.ToFloat = ...,  # np.nan
        rescale: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: LinearNDInterpolator[np.complex128],
        /,
        points: onp.ToFloat2D | Delaunay,
        values: onp.ToJustComplexND,
        fill_value: onp.ToComplex = ...,  # np.nan
        rescale: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: LinearNDInterpolator[Any],
        /,
        points: onp.ToFloat2D | Delaunay,
        values: onp.ToComplexND,
        fill_value: onp.ToComplex = ...,  # np.nan
        rescale: bool = False,
    ) -> None: ...

class CloughTocher2DInterpolator(_NDInterpolatorWrapper[_CT_co], Generic[_CT_co]):
    @property
    @override
    def tri(self, /) -> Delaunay: ...
    @property
    def grad(self, /) -> onp.Array3D[_CT_co]: ...

    #
    @overload
    def __init__(
        self: CloughTocher2DInterpolator[np.float64],
        /,
        points: onp.ToFloat2D | Delaunay,
        values: onp.ToFloatND,
        fill_value: onp.ToFloat = ...,  # np.nan
        tol: onp.ToFloat = 1e-06,
        maxiter: int = 400,
        rescale: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: CloughTocher2DInterpolator[np.complex128],
        /,
        points: onp.ToFloat2D | Delaunay,
        values: onp.ToJustComplexND,
        fill_value: onp.ToComplex = ...,  # np.nan
        tol: onp.ToFloat = 1e-06,
        maxiter: int = 400,
        rescale: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: CloughTocher2DInterpolator[Any],
        /,
        points: onp.ToFloat2D | Delaunay,
        values: onp.ToComplexND,
        fill_value: onp.ToComplex = ...,  # np.nan
        tol: onp.ToFloat = 1e-06,
        maxiter: int = 400,
        rescale: bool = False,
    ) -> None: ...

#
@overload  # array API
def griddata[ArrayT: XPArray](
    points: ArrayT,
    values: XPArray,
    xi: _ToXi | XPArray | tuple[onp.ToFloat | XPArray, ...],
    method: _Method = "linear",
    fill_value: onp.ToComplex = ...,  # np.nan
    rescale: bool = False,
    simplex_tolerance: float = 1.0,
) -> ArrayT: ...
@overload  # ~f64 | +integer
def griddata(
    points: onp.ToFloat1D | onp.ToFloat2D,
    values: onp.ToArray1D[float, np.float64 | npc.integer | np.bool],
    xi: _ToXi,
    method: _Method = "linear",
    fill_value: onp.ToFloat = ...,  # np.nan
    rescale: bool = False,
    simplex_tolerance: float = 1.0,
) -> onp.ArrayND[np.float64]: ...
@overload  # +floating, method="linear" or method="cubic"
def griddata(
    points: onp.ToFloat1D | onp.ToFloat2D,
    values: onp.ToFloat1D,
    xi: _ToXi,
    method: Literal["linear", "cubic"] = "linear",
    fill_value: onp.ToFloat = ...,  # np.nan
    rescale: bool = False,
    simplex_tolerance: float = 1.0,
) -> onp.ArrayND[np.float64]: ...
@overload  # +floating, method="nearest"
def griddata(
    points: onp.ToFloat1D | onp.ToFloat2D,
    values: onp.ToFloat1D,
    xi: _ToXi,
    method: Literal["nearest"],
    fill_value: onp.ToFloat = ...,  # np.nan
    rescale: bool = False,
    simplex_tolerance: float = 1.0,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # ~complex
def griddata(
    points: onp.ToFloat1D | onp.ToFloat2D,
    values: onp.ToJustComplex1D,
    xi: _ToXi,
    method: _Method = "linear",
    fill_value: onp.ToComplex = ...,  # np.nan
    rescale: bool = False,
    simplex_tolerance: float = 1.0,
) -> onp.ArrayND[np.complex128]: ...
@overload  # +complex
def griddata(
    points: onp.ToFloat1D | onp.ToFloat2D,
    values: onp.ToComplex1D,
    xi: _ToXi,
    method: _Method = "linear",
    fill_value: onp.ToComplex = ...,  # np.nan
    rescale: bool = False,
    simplex_tolerance: float = 1.0,
) -> onp.ArrayND[Incomplete]: ...
