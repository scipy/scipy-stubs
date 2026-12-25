# mypy: disable-error-code="explicit-override"

from collections.abc import Sequence
from typing import Any, ClassVar, Generic, Literal, Never, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeIs, TypeVar, deprecated

import numpy as np
import numpy.typing as npt
import numpy_typing_compat as nptc
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _CanPromote, _Complex128Min, _Float64Min, _ToComplex128, _ToFloat64, _ToInt64, _spbase, sparray
from ._csr import csr_array, csr_matrix
from ._data import _data_matrix, _minmax_mixin
from ._index import _ToSlice
from ._matrix import spmatrix
from ._typing import _ToShape1D, _ToShape2D, _ToShapeND
from scipy._typing import ShapeND

__all__ = ["coo_array", "coo_matrix", "isspmatrix_coo"]

###

type _Scalar = npc.number | np.bool
type _AsInt = int | npc.integer
type _AtLeast3D = tuple[int, int, int, *tuple[int, ...]]
type _JustAnyShape = tuple[Never, Never, Never]

type _ToData1D[ST: _Scalar] = tuple[onp.ArrayND[ST], tuple[onp.ToJustInt1D]]
type _ToData2D[ST: _Scalar, IndexT] = tuple[onp.ArrayND[ST], tuple[onp.ToJustInt1D, onp.ToJustInt1D] | list[IndexT]]
type _ToData[ST: _Scalar, IndexT] = _ToData2D[ST, IndexT] | _ToData1D[ST] | tuple[onp.ArrayND[ST], onp.ArrayND[npc.integer]]
type _ToPyData[T] = Sequence[Sequence[T]] | tuple[list[T], tuple[onp.ToJustInt1D, onp.ToJustInt1D]]

# excludes `np.dtype[np.bool]`, so that `np.dtype[Any]` is not seen as bool-like
type _ToBoolDType = type[bool | np.bool] | Literal["bool", "bool_", "b1", "|b1", "?"]
# NOTE: mypy doesn't check the items of list literals for the recursive `onp.To*ND` aliases
type _ToDense[T, ST: _Scalar] = onp.ToArray1D[T, ST] | onp.ToArray2D[T, ST] | onp.ToArray3D[T, ST]

type _Axes = int | Sequence[Sequence[int]]
type _ToShapeMin3D = tuple[SupportsIndex, SupportsIndex, SupportsIndex, *tuple[SupportsIndex, ...]]  # ndim > 2

type _IndexMask = _spbase[np.bool] | onp.ArrayND[np.bool]
type _IndexSlice = _ToSlice | onp.ToJustInt1D | onp.ToJustBool1D | onp.ArrayND[npc.integer] | _IndexMask
type _IndexAny = _AsInt | _IndexSlice | None
type _IndexSlice1D = _ToSlice | onp.ToJustIntStrict1D | onp.ToJustBoolStrict1D | _spbase[np.bool, tuple[int]]

_ScalarT_co = TypeVar("_ScalarT_co", bound=_Scalar, default=Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, *tuple[int, ...]], default=ShapeND, covariant=True)

###

class _coo_base(_data_matrix[_ScalarT_co, _ShapeT_co], _minmax_mixin[_ScalarT_co, _ShapeT_co], Generic[_ScalarT_co, _ShapeT_co]):
    _format: ClassVar = "coo"
    _allow_nd: ClassVar[Sequence[int]] = ...  # range(1, 65)

    data: onp.Array1D[_ScalarT_co]
    coords: tuple[onp.Array1D[np.int32], ...]  # len(coords) == ndim
    has_canonical_format: bool

    @property
    @override
    def format(self, /) -> Literal["coo"]: ...
    #
    @property
    @override
    def shape(self, /) -> _ShapeT_co: ...
    #
    @property
    def row(self, /) -> onp.Array1D[np.int32]: ...
    @row.setter
    def row(self, row: onp.ToInt1D, /) -> None: ...
    #
    @property
    def col(self, /) -> onp.Array1D[np.int32]: ...
    @col.setter
    def col(self, col: onp.ToInt1D, /) -> None: ...

    #
    def __init__(
        self,
        /,
        arg1: onp.ToComplex1D | onp.ToComplex2D,
        shape: tuple[SupportsIndex, *tuple[SupportsIndex, ...]] | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    def sum_duplicates(self, /) -> None: ...
    def eliminate_zeros(self, /) -> None: ...

    #
    @override
    @overload
    def count_nonzero(self, /, axis: None = None) -> np.intp: ...
    @overload
    def count_nonzero(self: _coo_base[Any, tuple[int, int]], /, axis: SupportsIndex) -> onp.Array1D[np.intp]: ...

    # NOTE: all combinations (self dtype, other dtype, self shape, other shape, self: array|matrix, other dense|sparse, axes)
    #   would  result in more overloads than that mypy has bugs (i.e. >1_200).
    @overload  # sparse, sparse
    def tensordot[ST: _Scalar](self, /, other: _CanPromote[_ScalarT_co, ST, Any], axes: _Axes = 2) -> coo_array[ST] | Any: ...
    @overload  # sparse T, sparse T | bool
    def tensordot(self, /, other: _spbase[_ScalarT_co | np.bool], axes: _Axes = 2) -> coo_array[_ScalarT_co] | Any: ...
    @overload  # sparse, sparse  (fallback)
    def tensordot(self, /, other: _spbase, axes: _Axes = 2) -> coo_array[Any] | Any: ...
    @overload  # sparse T@(f64 | f80), dense +f64
    def tensordot(
        self: _spbase[_Float64Min], /, other: _ToDense[float, _ToFloat64], axes: _Axes = 2
    ) -> onp.ArrayND[_ScalarT_co] | Any: ...
    @overload  # sparse T@(c128 | c160), dense +c128
    def tensordot(
        self: _spbase[_Complex128Min], /, other: _ToDense[complex, _ToComplex128], axes: _Axes = 2
    ) -> onp.ArrayND[_ScalarT_co] | Any: ...
    @overload  # sparse +f64, dense ~f64
    def tensordot(
        self: _spbase[_ToFloat64], /, other: _ToDense[op.JustFloat, npc.floating64], axes: _Axes = 2
    ) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # sparse +c128, dense ~c128
    def tensordot(
        self: _spbase[_ToComplex128], /, other: _ToDense[op.JustComplex, npc.complexfloating128], axes: _Axes = 2
    ) -> onp.ArrayND[np.complex128] | Any: ...
    @overload  # sparse +i64, dense ~i64
    def tensordot(
        self: _spbase[_ToInt64], /, other: _ToDense[op.JustInt, np.int64], axes: _Axes = 2
    ) -> onp.ArrayND[np.int64] | Any: ...
    @overload  # sparse T, dense T | bool
    def tensordot(self, /, other: _ToDense[bool, _ScalarT_co | np.bool], axes: _Axes = 2) -> onp.ArrayND[_ScalarT_co] | Any: ...
    @overload  # sparse, dense  (fallback)
    def tensordot(self, /, other: onp.ToComplexND, axes: _Axes = 2) -> onp.ArrayND[Any] | Any: ...

    #
    @overload  # ?d  (workaround)
    def __getitem__[ST: _Scalar](self: _coo_base[ST, _JustAnyShape], key: _AsInt, /) -> coo_array[ST] | Any: ...
    @overload
    def __getitem__[IndexT: int | npc.integer | np.bool](
        self, key: _ToSlice | range | list[IndexT] | onp.ArrayND[npc.integer] | tuple[()], /
    ) -> Self: ...
    @overload
    def __getitem__[ST: _Scalar](self: _coo_base[ST, tuple[int]], key: _AsInt, /) -> ST: ...
    @overload
    def __getitem__[ST: _Scalar](self: _coo_base[ST, tuple[int]], key: None, /) -> coo_array[ST, tuple[int, int]]: ...
    @overload
    def __getitem__[ST: _Scalar](self: _coo_base[ST], key: _IndexMask | None, /) -> coo_array[ST]: ...
    @overload
    def __getitem__[ST: _Scalar](
        self: _coo_base[ST, tuple[int, int]], key: _AsInt | tuple[_AsInt, _IndexSlice] | tuple[_IndexSlice, _AsInt], /
    ) -> coo_array[ST, tuple[int]]: ...
    @overload
    def __getitem__[ST: _Scalar](self: _coo_base[ST, tuple[int, int]], key: tuple[_AsInt, _AsInt], /) -> ST: ...
    @overload
    def __getitem__[ST: _Scalar](self: _coo_base[ST, tuple[int, int, int]], key: tuple[_AsInt, _AsInt, _AsInt], /) -> ST: ...
    @overload
    def __getitem__[ST: _Scalar](
        self: _coo_base[ST, tuple[int, int, int, *tuple[int, ...]]],
        key: (
            _AsInt
            | tuple[_AsInt]
            | tuple[_AsInt, _AsInt]
            | tuple[_IndexSlice | None, *tuple[_IndexAny, ...]]
            | tuple[_AsInt, _IndexSlice | None, *tuple[_IndexAny, ...]]
            | tuple[_AsInt, _AsInt, _IndexSlice | None, *tuple[_IndexAny, ...]]
        ),
        /,
    ) -> coo_array[ST]: ...
    @overload
    def __getitem__[ST: _Scalar](
        self: _coo_base[ST, tuple[int, int]], key: tuple[_ToSlice, _IndexSlice1D] | tuple[_IndexSlice1D, _ToSlice], /
    ) -> coo_array[ST, tuple[int, int]]: ...
    @overload
    def __getitem__[ST: _Scalar](self: _coo_base[ST], key: tuple[_IndexAny, ...], /) -> coo_array[ST] | Any: ...

    #
    def __setitem__(self, key: tuple[_IndexAny, ...] | _IndexAny, val: onp.ToComplex | onp.ToComplexND | _spbase, /) -> None: ...

class coo_array(_coo_base[_ScalarT_co, _ShapeT_co], sparray[_ScalarT_co, _ShapeT_co], Generic[_ScalarT_co, _ShapeT_co]):
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> coo_array[_ScalarT_co, tuple[int, int]]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: _Scalar](self, sctype: ST, /) -> coo_array[ST, tuple[int, int]]: ...
    @override
    @type_check_only
    @overload  # 1d | 2d
    def __assoc_cs__(self: coo_array[_ScalarT_co, tuple[int] | tuple[int, int]], /) -> csr_array[_ScalarT_co]: ...
    @overload  # >2d
    def __assoc_cs__(self: coo_array[_ScalarT_co, _AtLeast3D], /) -> coo_array[_ScalarT_co]: ...
    @overload  # Nd
    def __assoc_cs__(self, /) -> csr_array[_ScalarT_co] | Any: ...
    @override
    @type_check_only
    @overload  # 1d | 2d
    def __assoc_cs_as_any__(self: coo_array[Any, tuple[int] | tuple[int, int]], /) -> csr_array[Any]: ...
    @overload  # >2d
    def __assoc_cs_as_any__(self: coo_array[Any, _AtLeast3D], /) -> coo_array[Any]: ...
    @overload  # Nd
    def __assoc_cs_as_any__(self, /) -> csr_array[Any] | Any: ...
    @type_check_only
    def __assoc_add_sub__[ShapeT: tuple[int] | tuple[int, int]](
        self: coo_array[_ScalarT_co, ShapeT], /
    ) -> csr_array[_ScalarT_co, ShapeT]: ...
    @type_check_only
    def __assoc_add_sub_as_any__[ShapeT: tuple[int] | tuple[int, int]](
        self: coo_array[_ScalarT_co, ShapeT], /
    ) -> csr_array[Any, ShapeT]: ...
    @override
    @type_check_only
    def __assoc_as_float32__(self, /) -> coo_array[np.float32, _ShapeT_co]: ...
    @override
    @type_check_only
    def __assoc_as_float64__(self, /) -> coo_array[np.float64, _ShapeT_co]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> coo_array[np.complex128, _ShapeT_co]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> coo_array[Any, _ShapeT_co]: ...

    # NOTE: keep in sync with `coo_array.__init__`
    @overload  # sparse or dense, dtype: <known> (keyword)
    def __init__[ST: _Scalar, ShapeT: tuple[int, *tuple[int, ...]]](
        self: coo_array[ST, ShapeT],
        /,
        arg1: _spbase[_Scalar, ShapeT] | nptc.CanArray[ShapeT, np.dtype[_Scalar]],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # sparse or dense, dtype: <known> (positional)
    def __init__[ST: _Scalar, ShapeT: tuple[int, *tuple[int, ...]]](
        self: coo_array[ST, ShapeT],
        /,
        arg1: _spbase[_Scalar, ShapeT] | nptc.CanArray[ShapeT, np.dtype[_Scalar]],
        shape: _ToShapeND | None,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like (known dtype), dtype: None
    def __init__(
        self,
        /,
        arg1: _spbase[_ScalarT_co, _ShapeT_co] | nptc.CanArray[_ShapeT_co, np.dtype[_ScalarT_co]],
        shape: _ShapeT_co | _ToShapeND | None = None,
        dtype: onp.ToDType[_ScalarT_co] | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like (known dtype), dtype: None
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: _ToData[_ScalarT_co, IndexT],
        shape: _ShapeT_co | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d data (known dtype), shape: ?d, dtype: None
    def __init__[ST: _Scalar, IndexT: onp.ToJustInt1D](
        self: coo_array[ST, tuple[int, int]],
        /,
        arg1: _ToData2D[ST, IndexT],
        shape: _ToShapeND,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # >2-d shape-like, dtype: float64-like | None
    def __init__(
        self: coo_array[np.float64, onp.AtLeast3D],
        /,
        arg1: _ToShapeMin3D,
        shape: _ToShapeMin3D | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like, dtype: bool-like
    def __init__(
        self: coo_array[np.bool, tuple[int]],
        /,
        arg1: _ToShape1D | _ToData1D[_Scalar],
        shape: _ToShape1D | None = None,
        *,
        dtype: _ToBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: bool-like
    def __init__[IndexT: onp.ToJustInt1D](
        self: coo_array[np.bool, tuple[int, int]],
        /,
        arg1: _ToShape2D | _ToData2D[_Scalar, IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: _ToBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # >2-d shape-like, dtype: bool-like
    def __init__(
        self: coo_array[np.bool, onp.AtLeast3D],
        /,
        arg1: _ToShapeMin3D,
        shape: _ToShapeMin3D | None = None,
        *,
        dtype: _ToBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-D, dtype: <known>
    def __init__[ST: _Scalar, IndexT: onp.ToJustInt1D](
        self: coo_array[ST, tuple[int, int]],
        /,
        arg1: _ToShape2D | onp.ToComplexStrict2D | _ToData2D[_Scalar, IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # >2-d shape-like, dtype: <known>
    def __init__[ST: _Scalar](
        self: coo_array[ST, onp.AtLeast3D],
        /,
        arg1: _ToShapeMin3D,
        shape: _ToShapeMin3D | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-D, dtype: <known> (keyword)
    def __init__[ST: _Scalar](
        self: coo_array[ST, tuple[int]],
        /,
        arg1: _ToShape1D | _ToData1D[_Scalar] | onp.ToComplexStrict1D,
        shape: _ToShape1D | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like, dtype: int-like
    def __init__(
        self: coo_array[np.int64, tuple[int]],
        /,
        arg1: _ToShape1D | _ToData1D[_Scalar],
        shape: _ToShape1D | None = None,
        *,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: int-like
    def __init__[IndexT: onp.ToJustInt1D](
        self: coo_array[np.int64, tuple[int, int]],
        /,
        arg1: _ToShape2D | _ToData2D[_Scalar, IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # >2-d shape-like, dtype: int-like
    def __init__(
        self: coo_array[np.int64, onp.AtLeast3D],
        /,
        arg1: _ToShapeMin3D,
        shape: _ToShapeMin3D | None = None,
        *,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # >2-d shape-like, dtype: complex128-like
    def __init__(
        self: coo_array[np.complex128, onp.AtLeast3D],
        /,
        arg1: _ToShapeMin3D,
        shape: _ToShapeMin3D | None = None,
        *,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # vector-like builtins.bool, dtype: bool-like | None
    def __init__(
        self: coo_array[np.bool, tuple[int]],
        /,
        arg1: Sequence[bool],
        shape: _ToShape1D | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.bool, dtype: bool-like | None
    def __init__(
        self: coo_array[np.bool, tuple[int, int]],
        /,
        arg1: _ToPyData[bool],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # vector-like builtins.int, dtype: int-like | None
    def __init__(
        self: coo_array[np.int_, tuple[int]],
        /,
        arg1: list[int],
        shape: _ToShape1D | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.int, dtype: int-like | None
    def __init__(
        self: coo_array[np.int_, tuple[int, int]],
        /,
        arg1: _ToPyData[int],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | vector-like builtins.float, dtype: float64-like | None
    def __init__(
        self: coo_array[np.float64, tuple[int]],
        /,
        arg1: _ToShape1D | _ToData1D[_Scalar] | list[float],
        shape: _ToShape1D | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | matrix-like builtins.float, dtype: float64-like | None
    def __init__[IndexT: onp.ToJustInt1D](
        self: coo_array[np.float64, tuple[int, int]],
        /,
        arg1: _ToShape2D | _ToData2D[_Scalar, IndexT] | _ToPyData[float],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | matrix-like builtins.complex, dtype: complex128-like | None
    def __init__[IndexT: onp.ToJustInt1D](
        self: coo_array[np.complex128, tuple[int, int]],
        /,
        arg1: _ToShape2D | _ToData2D[_Scalar, IndexT] | _ToPyData[complex],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | vector-like builtins.complex, dtype: complex128-like | None
    def __init__(
        self: coo_array[np.complex128, tuple[int]],
        /,
        arg1: _ToShape1D | _ToData1D[_Scalar] | list[complex],
        shape: _ToShape1D | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-D, dtype: <known> (positional)
    def __init__[ST: _Scalar, IndexT: onp.ToJustInt1D](
        self: coo_array[ST, tuple[int, int]],
        /,
        arg1: _ToShape2D | onp.ToComplexStrict2D | _ToData2D[_Scalar, IndexT],
        shape: _ToShape2D | None,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # >2-d shape-like | >2-D, dtype: <known> (positional)
    def __init__[ST: _Scalar](
        self: coo_array[ST, onp.AtLeast3D],
        /,
        arg1: _ToShapeMin3D | onp.ToComplexStrict2D,
        shape: _ToShapeMin3D | None,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-D, dtype: <known> (positional)
    def __init__[ST: _Scalar](
        self: coo_array[ST, tuple[int]],
        /,
        arg1: onp.ToComplexStrict1D | _ToData1D[_Scalar],
        shape: _ToShape1D | None,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        /,
        arg1: onp.ToComplexND | _spbase[Any, _ShapeT_co],
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def transpose(self, /, axes: Sequence[SupportsIndex] | None = None, copy: bool = False) -> Self: ...

class coo_matrix(_coo_base[_ScalarT_co, tuple[int, int]], spmatrix[_ScalarT_co], Generic[_ScalarT_co]):
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> coo_matrix[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: _Scalar](self, sctype: ST, /) -> coo_matrix[ST]: ...
    @override
    @type_check_only
    def __assoc_cs__(self, /) -> csr_matrix[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> csr_matrix[Any]: ...
    @type_check_only
    def __assoc_add_sub__(self, /) -> csr_matrix[_ScalarT_co]: ...
    @type_check_only
    def __assoc_add_sub_as_any__(self, /) -> csr_matrix[Any]: ...
    @override
    @type_check_only
    def __assoc_as_float32__(self, /) -> coo_matrix[np.float32]: ...
    @override
    @type_check_only
    def __assoc_as_float64__(self, /) -> coo_matrix[np.float64]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> coo_matrix[np.complex128]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> coo_matrix[Any]: ...

    #
    @property
    @override
    def ndim(self, /) -> Literal[2]: ...

    # NOTE: keep in sync with `coo_array.__init__` (minus the 1d overloads)
    @overload  # matrix-like (known dtype), dtype: None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__(
        self: coo_matrix,
        /,
        arg1: _spbase[_ScalarT_co, _ShapeT_co] | onp.CanArrayND[_ScalarT_co],
        shape: _ShapeT_co | _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like (known dtype), dtype: None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: _ToData[_ScalarT_co, IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: coo_matrix[np.float64],
        /,
        arg1: _ToShape2D | _ToData2D[_Scalar, IndexT],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | matrix-like builtins.bool, dtype: bool-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: coo_matrix[np.bool],
        /,
        arg1: _ToShape2D | _ToData2D[_Scalar, IndexT] | list[bool],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.bool, dtype: bool-like | None  (separate for pyright)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__(
        self: coo_matrix[np.bool],
        /,
        arg1: _ToPyData[bool],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-D, dtype: <known> (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: _ToShape2D | onp.ToComplex2D | _spbase | _ToData[_Scalar, IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.int, dtype: int-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__(
        self: coo_matrix[np.int_],
        /,
        arg1: list[int],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.int, dtype: int-like | None  (separate for pyright)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__(
        self: coo_matrix[np.int_],
        /,
        arg1: _ToPyData[int],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.float, dtype: float64-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__(
        self: coo_matrix[np.float64],
        /,
        arg1: list[float] | _ToPyData[float],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.complex, dtype: complex128-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__(
        self: coo_matrix[np.complex128],
        /,
        arg1: list[complex] | _ToPyData[complex],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-D, dtype: <known> (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__[ST: _Scalar, IndexT: onp.ToJustInt1D](
        self: coo_matrix[ST],
        /,
        arg1: onp.ToComplex2D | _spbase | _ToData[_Scalar, IndexT],
        shape: _ToShapeND | None,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `coo_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: (
            onp.CanArrayND[_Scalar]
            | Sequence[onp.ToComplex | onp.ToComplex1D]
            | tuple[SupportsIndex, ...]
            | _spbase
            | _ToData[_Scalar, IndexT]
            | tuple[onp.ToComplex1D, onp.ToJustInt2D]
        ),
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    @overload
    def getnnz(self, /, axis: None = None) -> int: ...
    @overload
    def getnnz(self, /, axis: SupportsIndex) -> onp.Array1D[np.intp]: ...

    #
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    @override
    # pyrefly: ignore [bad-override]
    def __getitem__(self, key: Never, /) -> Never: ...  # type:ignore[override] # pyright:ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
    @override
    # pyrefly: ignore [bad-override]
    def __setitem__(self, key: Never, x: Never, /) -> None: ...  # type:ignore[override] # pyright:ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]

@deprecated("Will be removed in SciPy 2.2.0 or later. Use `issparse(x) and x.format == 'coo'` instead.")
def isspmatrix_coo(x: object) -> TypeIs[coo_matrix]: ...
