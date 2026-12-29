import types
from collections.abc import Sequence
from typing import Any, Final, Generic, Literal, Never, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeVar, deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._bsplines import BSpline, _HasSplineArrays
from ._polyint import _Interpolator1D
from scipy._typing import ShapeND, XPArray

__all__ = ["BPoly", "NdPPoly", "PPoly", "interp1d", "lagrange"]

###

_CT_co = TypeVar("_CT_co", bound=npc.inexact, default=np.float64, covariant=True)
_YT_co = TypeVar("_YT_co", bound=npc.inexact, default=Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=ShapeND, covariant=True)
# `None` means NumPy; the bound is `Any` for the same reason as in `scipy.spatial.transform._rotation`
_ArrayT_co = TypeVar("_ArrayT_co", bound=Any, default=None, covariant=True)

type _ToAxis = int | npc.integer
type _Extrapolate = Literal["periodic"] | bool

type _Interp1dKind = Literal["linear", "nearest", "nearest-up", "zero", "slinear", "quadratic", "cubic", "previous", "next"]
type _Interp1dKindPoly = Literal["linear", "zero", "slinear", "quadratic", "cubic"]
type _Interp1dFillValue = (
    onp.ToComplex | onp.ToComplexND | tuple[onp.ToComplex | onp.ToComplexND, onp.ToComplex | onp.ToComplexND]
)

type _Array2ND[NumberT: npc.number] = onp.Array[tuple[int, int, *tuple[Any, ...]], NumberT]

# workaround for https://github.com/microsoft/pyright/issues/10232
type _JustAnyShape = tuple[Never, Never, Never]

###

class interp1d(_Interpolator1D[Any], Generic[_YT_co]):  # legacy
    copy: bool
    bounds_error: bool
    axis: int
    x: onp.Array1D[Any]  # floating | integer | bool
    y: onp.ArrayND[Any]  # inexact
    x_bds: onp.Array1D[npc.floating]  # only set if `kind in {"nearest", "nearest-up"}`

    @property
    def fill_value(self, /) -> _Interp1dFillValue | Literal["extrapolate"]: ...
    @fill_value.setter
    def fill_value(self, fill_value: _Interp1dFillValue | Literal["extrapolate"], /) -> None: ...

    #
    @overload  # +f64
    def __init__(
        self: interp1d[np.float64],
        /,
        x: onp.ToFloat1D,
        y: onp.ToArrayND[float, npc.integer | np.bool],
        kind: _Interp1dKind | int = "linear",
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...
    @overload  # T:inexact, kind: nearest|nearest-up|previous|next
    def __init__[InexactT: npc.inexact](
        self: interp1d[InexactT],
        /,
        x: onp.ToFloat1D,
        y: onp.ToArrayND[InexactT, InexactT],
        kind: Literal["nearest", "nearest-up", "previous", "next"],
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...
    @overload  # T:f64|c128
    def __init__[InexactT: npc.inexact64](
        self: interp1d[InexactT],
        /,
        x: onp.ToFloat1D,
        y: onp.ToArrayND[InexactT, InexactT],
        kind: _Interp1dKind | int = "linear",
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...
    @overload  # T:f80|c160, kind: linear
    def __init__[InexactT: npc.inexact80](
        self: interp1d[InexactT],
        /,
        x: onp.ToFloat1D,
        y: onp.ToArrayND[InexactT, InexactT],
        kind: Literal["linear"] = "linear",
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...
    @overload  # x: ~f16|f32, y: ~f16|f32|c64, kind: linear
    def __init__(
        self: interp1d[Any],
        /,
        x: onp.ToJustFloat32_1D | onp.ToJustFloat16_1D,
        y: onp.ToJustComplex64_ND | onp.ToJustFloat32_ND | onp.ToJustFloat16_ND,
        kind: Literal["linear"] = "linear",
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...
    @overload  # ~f16|f32, kind: linear|slinear|quadratic|cubic|zero
    def __init__(
        self: interp1d[np.float64],
        /,
        x: onp.ToFloat1D,
        y: onp.ToJustFloat32_ND | onp.ToJustFloat16_ND,
        kind: _Interp1dKindPoly | int = "linear",
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...
    @overload  # ~c64|c128
    def __init__(
        self: interp1d[np.complex128],
        /,
        x: onp.ToFloat1D,
        y: onp.ToJustComplexND,
        kind: _Interp1dKind | int = "linear",
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...
    @overload  # fallback
    def __init__(
        self: interp1d[Any],
        /,
        x: onp.ToFloat1D,
        y: onp.ToComplexND,
        kind: _Interp1dKind | int = "linear",
        axis: _ToAxis = -1,
        copy: bool = True,
        bounds_error: bool | None = None,
        fill_value: _Interp1dFillValue | Literal["extrapolate"] = ...,  # np.nan
        assume_sorted: bool = False,
    ) -> None: ...

    #
    @override
    def __call__(self, /, x: onp.ToFloat | onp.ToFloatND) -> onp.ArrayND[_YT_co]: ...

class _PPolyBase(Generic[_CT_co, _ShapeT_co, _ArrayT_co]):
    __slots__ = "_c", "_x", "axis", "extrapolate"

    _c: _Array2ND[_CT_co]
    _x: onp.Array1D[np.float64]
    extrapolate: Final[_Extrapolate]
    axis: Final[int]

    # NOTE: This method does not exist at runtime.
    @type_check_only
    @overload
    def __assoc_spline_arrays__(self: _PPolyBase[Any, Any, None], /) -> tuple[onp.Array1D[np.float64], _Array2ND[_CT_co]]: ...
    @overload  # array API
    def __assoc_spline_arrays__(self: _PPolyBase[Any, Any, XPArray], /) -> tuple[_ArrayT_co, _ArrayT_co]: ...

    #
    @property
    def c[CT](self: _HasSplineArrays[Any, CT], /) -> CT: ...
    @c.setter
    def c(self, c: onp.ToComplexND | XPArray, /) -> None: ...

    #
    @property
    def x[XT](self: _HasSplineArrays[XT, Any], /) -> XT: ...
    @x.setter
    def x(self, x: onp.ToFloat1D | XPArray, /) -> None: ...

    #
    @classmethod
    def __class_getitem__(cls, arg: type | object, /) -> types.GenericAlias: ...

    #
    @classmethod
    def construct_fast(
        cls,
        c: onp.ToComplexND,  # at least 2d
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> Self: ...

    #
    @overload
    def __init__(
        self: _PPolyBase[np.float64],
        /,
        c: onp.ToFloatND,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: _PPolyBase[np.complex128],
        /,
        c: onp.ToJustComplexND,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: _PPolyBase[Any], /, c: onp.ToComplexND, x: onp.ToFloat1D, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> None: ...

    #
    @overload
    def __call__(
        self: _PPolyBase[Any, Any, None], /, x: onp.ToFloat, nu: _ToAxis = 0, extrapolate: _Extrapolate | None = None
    ) -> onp.Array[_ShapeT_co, _CT_co]: ...
    @overload
    def __call__(
        self: _PPolyBase[Any, Any, None], /, x: onp.ToFloatND, nu: _ToAxis = 0, extrapolate: _Extrapolate | None = None
    ) -> onp.ArrayND[_CT_co]: ...
    @overload  # array API
    def __call__(
        self: _PPolyBase[Any, Any, XPArray],
        /,
        x: onp.ToFloat | onp.ToFloatND | XPArray,
        nu: _ToAxis = 0,
        extrapolate: _Extrapolate | None = None,
    ) -> _ArrayT_co: ...

    #
    @overload
    def extend(self: _PPolyBase[np.float64, Any, Any], /, c: onp.ToFloatND | XPArray, x: onp.ToFloat1D | XPArray) -> None: ...
    @overload
    def extend(
        self: _PPolyBase[np.complex128, Any, Any], /, c: onp.ToComplexND | XPArray, x: onp.ToFloat1D | XPArray
    ) -> None: ...

class PPoly(_PPolyBase[_CT_co, _ShapeT_co, _ArrayT_co], Generic[_CT_co, _ShapeT_co, _ArrayT_co]):
    @overload  # array API
    def __init__[ArrayT: XPArray](
        self: PPoly[Any, ShapeND, ArrayT], /, c: ArrayT, x: XPArray, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> None: ...
    @overload  # ?d real
    def __init__(
        self: PPoly[np.float64],
        /,
        c: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # ?d complex
    def __init__(
        self: PPoly[np.complex128],
        /,
        c: onp.ArrayND[npc.complexfloating, _JustAnyShape],
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 0d real
    def __init__(
        self: PPoly[np.float64, tuple[()]],
        /,
        c: onp.ToFloatStrict2D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 0d complex
    def __init__(
        self: PPoly[np.complex128, tuple[()]],
        /,
        c: onp.ToJustComplexStrict2D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 1d real
    def __init__(
        self: PPoly[np.float64, tuple[int]],
        /,
        c: onp.ToFloatStrict3D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 1d complex
    def __init__(
        self: PPoly[np.complex128, tuple[int]],
        /,
        c: onp.ToJustComplexStrict3D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # Nd real
    def __init__(
        self: PPoly[np.float64], /, c: onp.ToFloatND, x: onp.ToFloat1D, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> None: ...
    @overload  # Nd complex
    def __init__(
        self: PPoly[np.complex128],
        /,
        c: onp.ToJustComplexND,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # fallback
    def __init__(
        self: PPoly[Any], /, c: onp.ToComplexND, x: onp.ToFloat1D, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> None: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    @overload  # array API
    @classmethod
    @override
    def construct_fast[ArrayT: XPArray](
        cls, c: ArrayT, x: XPArray, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> PPoly[Any, ShapeND, ArrayT]: ...
    @overload
    @classmethod
    def construct_fast(
        cls, c: onp.ToComplexND, x: onp.ToFloat1D, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> Self: ...

    #
    @overload  # array API
    @classmethod
    def from_spline[ArrayT: XPArray](
        cls, tck: BSpline[np.float64, ArrayT] | tuple[ArrayT, XPArray, int], extrapolate: _Extrapolate | None = None
    ) -> PPoly[np.float64, ShapeND, ArrayT]: ...
    @overload
    @classmethod
    def from_spline(
        cls, tck: BSpline[np.float64] | tuple[onp.ToFloat1D, onp.ToFloat1D, int], extrapolate: _Extrapolate | None = None
    ) -> Self: ...
    @overload
    @classmethod
    def from_bernstein_basis(cls, bp: BPoly[_CT_co, _ShapeT_co], extrapolate: _Extrapolate | None = None) -> Self: ...
    @overload
    @classmethod
    def from_bernstein_basis[CT: npc.inexact64, ShapeT: tuple[int, ...], ArrayT](
        cls, bp: BPoly[CT, ShapeT, ArrayT], extrapolate: _Extrapolate | None = None
    ) -> PPoly[CT, ShapeT, ArrayT]: ...

    #
    def derivative(self, /, nu: _ToAxis = 1) -> Self: ...
    def antiderivative(self, /, nu: _ToAxis = 1) -> Self: ...

    #
    @overload
    def integrate[CT: npc.inexact64, ShapeT: tuple[int, ...]](
        self: PPoly[CT, ShapeT, None], /, a: onp.ToFloat, b: onp.ToFloat, extrapolate: _Extrapolate | None = None
    ) -> onp.ArrayND[CT, ShapeT]: ...
    @overload  # array API
    def integrate(
        self: PPoly[Any, Any, XPArray],
        /,
        a: onp.ToFloat | XPArray,
        b: onp.ToFloat | XPArray,
        extrapolate: _Extrapolate | None = None,
    ) -> _ArrayT_co: ...

    # NOTE: `solve` and `roots` raise a `ValueError` for complex-valued coefficients
    @overload
    def solve(
        self: PPoly[np.float64, tuple[()], None],
        /,
        y: onp.ToFloat = 0,
        discontinuity: bool = True,
        extrapolate: _Extrapolate | None = None,
    ) -> onp.Array1D[np.float64]: ...
    @overload
    def solve[ShapeT: onp.AtLeast1D](
        self: PPoly[np.float64, ShapeT, None],
        /,
        y: onp.ToFloat = 0,
        discontinuity: bool = True,
        extrapolate: _Extrapolate | None = None,
    ) -> onp.ArrayND[np.object_, ShapeT]: ...
    @overload  # array API  (raises if not 0d)
    def solve(
        self: PPoly[np.float64, tuple[()], XPArray],
        /,
        y: onp.ToFloat | XPArray = 0,
        discontinuity: bool = True,
        extrapolate: _Extrapolate | None = None,
    ) -> _ArrayT_co: ...
    #
    @overload
    def roots(
        self: PPoly[np.float64, tuple[()], None], /, discontinuity: bool = True, extrapolate: _Extrapolate | None = None
    ) -> onp.Array1D[np.float64]: ...
    @overload
    def roots[ShapeT: onp.AtLeast1D](
        self: PPoly[np.float64, ShapeT, None], /, discontinuity: bool = True, extrapolate: _Extrapolate | None = None
    ) -> onp.ArrayND[np.object_, ShapeT]: ...
    @overload  # array API  (raises if not 0d)
    def roots(
        self: PPoly[np.float64, tuple[()], XPArray], /, discontinuity: bool = True, extrapolate: _Extrapolate | None = None
    ) -> _ArrayT_co: ...

class BPoly(_PPolyBase[_CT_co, _ShapeT_co, _ArrayT_co], Generic[_CT_co, _ShapeT_co, _ArrayT_co]):
    @overload  # array API
    def __init__[ArrayT: XPArray](
        self: BPoly[Any, ShapeND, ArrayT], /, c: ArrayT, x: XPArray, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> None: ...
    @overload  # ?d real
    def __init__(
        self: BPoly[np.float64],
        /,
        c: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # ?d complex
    def __init__(
        self: BPoly[np.complex128],
        /,
        c: onp.ArrayND[npc.complexfloating, _JustAnyShape],
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 0d real
    def __init__(
        self: BPoly[np.float64, tuple[()]],
        /,
        c: onp.ToFloatStrict2D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 0d complex
    def __init__(
        self: BPoly[np.complex128, tuple[()]],
        /,
        c: onp.ToJustComplexStrict2D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 1d real
    def __init__(
        self: BPoly[np.float64, tuple[int]],
        /,
        c: onp.ToFloatStrict3D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # 1d complex
    def __init__(
        self: BPoly[np.complex128, tuple[int]],
        /,
        c: onp.ToJustComplexStrict3D,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # Nd real
    def __init__(
        self: BPoly[np.float64], /, c: onp.ToFloatND, x: onp.ToFloat1D, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> None: ...
    @overload  # Nd complex
    def __init__(
        self: BPoly[np.complex128],
        /,
        c: onp.ToJustComplexND,
        x: onp.ToFloat1D,
        extrapolate: _Extrapolate | None = None,
        axis: _ToAxis = 0,
    ) -> None: ...
    @overload  # fallback
    def __init__(
        self: BPoly[Any], /, c: onp.ToComplexND, x: onp.ToFloat1D, extrapolate: _Extrapolate | None = None, axis: _ToAxis = 0
    ) -> None: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    @overload
    @classmethod
    def from_power_basis(cls, pp: PPoly[_CT_co, _ShapeT_co], extrapolate: _Extrapolate | None = None) -> Self: ...
    @overload
    @classmethod
    def from_power_basis[CT: npc.inexact64, ShapeT: tuple[int, ...], ArrayT](
        cls, pp: PPoly[CT, ShapeT, ArrayT], extrapolate: _Extrapolate | None = None
    ) -> BPoly[CT, ShapeT, ArrayT]: ...

    #
    @overload  # array API
    @classmethod
    def from_derivatives[ArrayT: XPArray](
        cls,
        xi: ArrayT,
        yi: XPArray | list[ArrayT] | tuple[ArrayT, ...],
        orders: onp.ToInt | onp.ToInt1D | XPArray | None = None,
        extrapolate: _Extrapolate | None = None,
    ) -> BPoly[Any, ShapeND, ArrayT]: ...
    @overload
    @classmethod
    def from_derivatives(
        cls,
        xi: onp.ToFloat1D,
        yi: onp.ToFloatND,
        orders: onp.ToInt | onp.ToInt1D | None = None,
        extrapolate: _Extrapolate | None = None,
    ) -> Self: ...
    @overload
    @classmethod
    def from_derivatives(
        cls,
        xi: onp.ToFloat1D,
        yi: onp.ToJustComplexND,
        orders: onp.ToInt | onp.ToInt1D | None = None,
        extrapolate: _Extrapolate | None = None,
    ) -> BPoly[np.complex128]: ...
    @overload
    @classmethod
    def from_derivatives(
        cls,
        xi: onp.ToFloat1D,
        yi: onp.ToComplexND,
        orders: onp.ToInt | onp.ToInt1D | None = None,
        extrapolate: _Extrapolate | None = None,
    ) -> BPoly[Any]: ...

    #
    def derivative(self, /, nu: _ToAxis = 1) -> Self: ...
    def antiderivative(self, /, nu: _ToAxis = 1) -> Self: ...

    #
    @overload
    def integrate[CT: npc.inexact64, ShapeT: tuple[int, ...]](
        self: BPoly[CT, ShapeT, None], /, a: onp.ToFloat, b: onp.ToFloat, extrapolate: _Extrapolate | None = None
    ) -> onp.ArrayND[CT, ShapeT]: ...
    @overload  # array API
    def integrate(
        self: BPoly[Any, Any, XPArray],
        /,
        a: onp.ToFloat | XPArray,
        b: onp.ToFloat | XPArray,
        extrapolate: _Extrapolate | None = None,
    ) -> _ArrayT_co: ...

class NdPPoly(Generic[_CT_co]):
    c: _Array2ND[_CT_co]
    x: tuple[onp.Array1D[np.float64], ...]
    extrapolate: bool

    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...

    #
    @overload
    @classmethod
    def construct_fast(
        cls,
        c: onp.ArrayND[_CT_co],  # at least 2d
        x: tuple[onp.ArrayND[np.float64], ...],
        extrapolate: _Extrapolate | None = None,
    ) -> Self: ...
    @overload
    @classmethod
    def construct_fast[CT: npc.inexact64](
        cls,
        c: onp.ArrayND[CT],  # at least 2d
        x: tuple[onp.ArrayND[np.float64], ...],
        extrapolate: _Extrapolate | None = None,
    ) -> NdPPoly[CT]: ...

    #
    @overload
    def __init__(
        self: NdPPoly[np.float64], /, c: onp.ToFloatND, x: tuple[onp.ToFloat1D, ...], extrapolate: bool | None = None
    ) -> None: ...
    @overload
    def __init__(
        self: NdPPoly[np.complex128], /, c: onp.ToJustComplexND, x: tuple[onp.ToFloat1D, ...], extrapolate: bool | None = None
    ) -> None: ...
    @overload
    def __init__(
        self: NdPPoly[Any], /, c: onp.ToComplexND, x: tuple[onp.ToFloat1D, ...], extrapolate: bool | None = None
    ) -> None: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    def __call__(
        self, /, x: onp.ToFloat | onp.ToFloatND, nu: onp.ToInt1D | None = None, extrapolate: bool | None = None
    ) -> onp.ArrayND[_CT_co]: ...

    #
    def derivative(self, /, nu: onp.ToInt1D) -> Self: ...
    def antiderivative(self, /, nu: onp.ToInt1D) -> Self: ...

    #
    def integrate_1d(
        self, /, a: onp.ToFloat, b: onp.ToFloat, axis: SupportsIndex, extrapolate: bool | None = None
    ) -> Self | Any: ...

    #
    def integrate(
        self, /, ranges: Sequence[tuple[onp.ToFloat, onp.ToFloat]], extrapolate: bool | None = None
    ) -> onp.ArrayND[_CT_co]: ...

#
@deprecated(
    "This function is deprecated and will be removed in SciPy 2.1.0. Use `scipy.interpolate.BarycentricInterpolator` instead."
)
def lagrange(x: onp.ToComplex1D, w: onp.ToComplex1D) -> np.poly1d: ...
