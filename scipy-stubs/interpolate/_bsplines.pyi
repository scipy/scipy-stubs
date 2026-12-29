import types
from collections.abc import Callable, Iterable
from typing import Any, Generic, Literal, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._interpolate import _PPolyBase
from scipy._typing import XPArray
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_array

__all__ = ["BSpline", "make_interp_spline", "make_lsq_spline", "make_smoothing_spline"]

###

_CT_co = TypeVar("_CT_co", bound=npc.inexact64, default=np.float64, covariant=True)
# `None` means NumPy; the bound is `Any` for the same reason as in `scipy.spatial.transform._rotation`
_ArrayT_co = TypeVar("_ArrayT_co", bound=Any, default=None, covariant=True)

type _Extrapolate = Literal["periodic"] | bool
type _BCType = Literal["not-a-knot", "natural", "clamped", "periodic"]
type _ToBCSide = Literal["clamped", "natural"] | Iterable[tuple[SupportsIndex, onp.ToComplex | onp.ToComplexND | XPArray]] | None
type _ToBCType = tuple[_ToBCSide, _ToBCSide] | _BCType
type _LSQMethod = Literal["qr", "norm-eq"]
type _ToClampValue[ToArrayT] = onp.ToFloat | ToArrayT | None
type _ToClampValues[ToArrayT] = tuple[_ToClampValue[ToArrayT], _ToClampValue[ToArrayT]] | list[_ToClampValue[ToArrayT]]

###

# emulates an overloaded attribute; also used in `._interpolate`
@type_check_only
class _SplineArray[NumPyT, ToNumPyT]:
    @overload
    def __get__(self, obj: BSpline[Any] | _PPolyBase[Any, Any], tp: type | None = None, /) -> NumPyT: ...
    @overload  # array API
    def __get__[ArrayT: XPArray](
        self, obj: BSpline[Any, ArrayT] | _PPolyBase[Any, Any, ArrayT], tp: type | None = None, /
    ) -> ArrayT: ...
    def __set__(self, obj: object, value: ToNumPyT | XPArray, /) -> None: ...

# emulates an overloaded `@property`
@type_check_only
class _TCKProperty:
    def __init__(self, fget: Callable[[BSpline[Any, Any]], object], /) -> None: ...
    @overload
    def __get__[CT: npc.inexact64](
        self, obj: BSpline[CT], tp: type | None = None, /
    ) -> tuple[onp.Array1D[np.float64], onp.Array[onp.AtLeast1D[Any], CT], int]: ...
    @overload  # array API
    def __get__[ArrayT: XPArray](self, obj: BSpline[Any, ArrayT], tp: type | None = None, /) -> tuple[ArrayT, ArrayT, int]: ...

class BSpline(Generic[_CT_co, _ArrayT_co]):
    t: _SplineArray[onp.Array1D[np.float64], onp.ToArray1D[float, npc.floating64]]
    c: _SplineArray[onp.Array[onp.AtLeast1D[Any], _CT_co], onp.ToArrayND[complex, npc.inexact64]]
    k: int
    axis: int
    extrapolate: _Extrapolate

    @_TCKProperty
    def tck(self, /) -> object: ...

    #
    @classmethod
    def __class_getitem__(cls, arg: type | object, /) -> types.GenericAlias: ...

    #
    @overload  # array API
    def __init__[ArrayT: XPArray](
        self: BSpline[Any, ArrayT],
        /,
        t: ArrayT,
        c: XPArray,
        k: SupportsIndex,
        extrapolate: _Extrapolate = True,
        axis: SupportsIndex = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: BSpline[np.float64],
        /,
        t: onp.ToFloat1D,
        c: onp.ToFloatND,
        k: SupportsIndex,
        extrapolate: _Extrapolate = True,
        axis: SupportsIndex = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: BSpline[np.complex128],
        /,
        t: onp.ToFloat1D,
        c: onp.ToJustComplexND,
        k: SupportsIndex,
        extrapolate: _Extrapolate = True,
        axis: SupportsIndex = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: BSpline[Any],
        /,
        t: onp.ToFloat1D,
        c: onp.ToComplex1D,
        k: SupportsIndex,
        extrapolate: _Extrapolate = True,
        axis: SupportsIndex = 0,
    ) -> None: ...

    # NOTE: Complex `x` will unsafely be cast to `float64`, even if the coefficients are complex
    @overload
    def __call__(
        self: BSpline[Any], /, x: onp.ToComplex | onp.ToComplexND, nu: SupportsIndex = 0, extrapolate: _Extrapolate | None = None
    ) -> onp.ArrayND[_CT_co]: ...
    @overload  # array API
    def __call__(
        self: BSpline[Any, XPArray],
        /,
        x: onp.ToComplex | onp.ToComplexND | XPArray,
        nu: SupportsIndex = 0,
        extrapolate: _Extrapolate | None = None,
    ) -> _ArrayT_co: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    def derivative(self, /, nu: SupportsIndex = 1) -> Self: ...
    def antiderivative(self, /, nu: SupportsIndex = 1) -> Self: ...

    #
    def insert_knot(self, /, x: onp.ToFloat | XPArray, m: SupportsIndex = 1) -> Self: ...

    # NOTE: `integrate` will raise a (cryptic) `ValueError` for complex coefficients
    @overload
    def integrate(
        self: BSpline[np.float64], /, a: onp.ToFloat, b: onp.ToFloat, extrapolate: _Extrapolate | None = None
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def integrate(
        self: BSpline[np.float64, XPArray],
        /,
        a: onp.ToFloat | XPArray,
        b: onp.ToFloat | XPArray,
        extrapolate: _Extrapolate | None = None,
    ) -> _ArrayT_co: ...

    #
    @overload  # array API
    @classmethod
    def basis_element[ArrayT: XPArray](cls, t: ArrayT, extrapolate: _Extrapolate = True) -> BSpline[np.float64, ArrayT]: ...
    @overload
    @classmethod
    def basis_element(cls, t: onp.ToFloat1D, extrapolate: _Extrapolate = True) -> BSpline[np.float64]: ...

    #
    @overload
    @classmethod
    def from_power_basis(cls, pp: CubicSpline[_CT_co], bc_type: _BCType = "not-a-knot") -> Self: ...
    @overload
    @classmethod
    def from_power_basis[CT: npc.inexact64](cls, pp: CubicSpline[CT], bc_type: _BCType = "not-a-knot") -> BSpline[CT]: ...

    #
    @overload  # array API
    @classmethod
    def construct_fast[ArrayT: XPArray](
        cls, t: ArrayT, c: XPArray, k: int, extrapolate: _Extrapolate = True, axis: int = 0
    ) -> BSpline[Any, ArrayT]: ...
    @overload
    @classmethod
    def construct_fast(
        cls, t: onp.ArrayND[np.float64], c: onp.ArrayND[_CT_co], k: int, extrapolate: _Extrapolate = True, axis: int = 0
    ) -> Self: ...
    @overload
    @classmethod
    def construct_fast[CT: npc.inexact64](
        cls, t: onp.ArrayND[np.float64], c: onp.ArrayND[CT], k: int, extrapolate: _Extrapolate = True, axis: int = 0
    ) -> BSpline[CT]: ...

    #
    @classmethod
    def design_matrix(
        cls,
        x: onp.ToFloat | onp.ToFloat1D | XPArray,
        t: onp.ToFloat1D | XPArray,
        k: SupportsIndex,
        extrapolate: _Extrapolate = False,
    ) -> csr_array[np.float64, tuple[int, int]]: ...

#
@overload  # array API
def make_interp_spline[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    k: SupportsIndex = 3,
    t: XPArray | None = None,
    bc_type: _ToBCType | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
) -> BSpline[Any, ArrayT]: ...
@overload
def make_interp_spline(
    x: onp.ToFloat1D,
    y: onp.ToFloatND,
    k: SupportsIndex = 3,
    t: onp.ToFloat1D | None = None,
    bc_type: _ToBCType | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
) -> BSpline[np.float64]: ...
@overload
def make_interp_spline(
    x: onp.ToFloat1D,
    y: onp.ToJustComplexND,
    k: SupportsIndex = 3,
    t: onp.ToFloat1D | None = None,
    bc_type: _ToBCType | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
) -> BSpline[np.complex128]: ...
@overload
def make_interp_spline(
    x: onp.ToFloat1D,
    y: onp.ToComplexND,
    k: SupportsIndex = 3,
    t: onp.ToFloat1D | None = None,
    bc_type: _ToBCType | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
) -> BSpline[Any]: ...

#
@overload  # array API
def make_lsq_spline[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    t: XPArray,
    k: SupportsIndex = 3,
    w: XPArray | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
    *,
    method: _LSQMethod = "qr",
    clamp_values: _ToClampValues[XPArray] | None = None,
    bc_type: Literal["periodic"] | None = None,
) -> BSpline[Any, ArrayT]: ...
@overload
def make_lsq_spline(
    x: onp.ToFloat1D,
    y: onp.ToFloatND,
    t: onp.ToFloat1D,
    k: SupportsIndex = 3,
    w: onp.ToFloat1D | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
    *,
    method: _LSQMethod = "qr",
    clamp_values: _ToClampValues[onp.ToFloatND] | None = None,
    bc_type: Literal["periodic"] | None = None,
) -> BSpline[np.float64]: ...
@overload
def make_lsq_spline(
    x: onp.ToFloat1D,
    y: onp.ToJustComplexND,
    t: onp.ToFloat1D,
    k: SupportsIndex = 3,
    w: onp.ToFloat1D | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
    *,
    method: _LSQMethod = "qr",
    clamp_values: _ToClampValues[onp.ToFloatND] | None = None,
    bc_type: Literal["periodic"] | None = None,
) -> BSpline[np.complex128]: ...
@overload
def make_lsq_spline(
    x: onp.ToFloat1D,
    y: onp.ToComplexND,
    t: onp.ToFloat1D,
    k: SupportsIndex = 3,
    w: onp.ToFloat1D | None = None,
    axis: SupportsIndex = 0,
    check_finite: bool = True,
    *,
    method: _LSQMethod = "qr",
    clamp_values: _ToClampValues[onp.ToFloatND] | None = None,
    bc_type: Literal["periodic"] | None = None,
) -> BSpline[Any]: ...

# NOTE: will unsafely cast complex input to float64
@overload  # array API
def make_smoothing_spline[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    w: XPArray | None = None,
    lam: onp.ToFloat | None = None,
    *,
    t: XPArray | None = None,
    axis: SupportsIndex = 0,
) -> BSpline[np.float64, ArrayT]: ...
@overload
def make_smoothing_spline(
    x: onp.ToComplex1D,
    y: onp.ToComplexND,
    w: onp.ToFloat1D | None = None,
    lam: onp.ToFloat | None = None,
    *,
    t: onp.ToFloat1D | None = None,
    axis: SupportsIndex = 0,
) -> BSpline[np.float64]: ...

#
def fpcheck(x: onp.ToFloat1D, t: onp.ToFloat1D, k: int, periodic: bool = False) -> None: ...  # undocumented
