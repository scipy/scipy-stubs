from collections.abc import Sequence
from typing import Any, ClassVar, Generic, Literal, Never, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeIs, TypeVar, deprecated

import numpy as np
import numpy.typing as npt
import numpy_typing_compat as nptc
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _spbase, sparray
from ._compressed import _cs_matrix
from ._csc import csc_array, csc_matrix
from ._matrix import spmatrix
from ._typing import _ToShape1D, _ToShape2D, _ToShapeND

__all__ = ["csr_array", "csr_matrix", "isspmatrix_csr"]

###

# workaround for the typing-spec non-conformance regarding overload behavior of mypy and pyright
type _NeitherD = tuple[Never] | tuple[Never, Never]

type _Scalar = npc.number | np.bool

type _ToMatrixPy[T] = list[T] | list[list[T]]
type _ToMatrix[ST: _Scalar] = _spbase[ST] | onp.CanArrayND[ST] | list[onp.ArrayND[ST]] | _ToMatrixPy[ST]

type _ToData[T, IndexT] = (
    tuple[T, tuple[onp.ToJustInt1D, onp.ToJustInt1D] | list[IndexT] | onp.ArrayND[npc.integer]]  # (data, (row_ind, col_ind))
    | tuple[T, onp.ToJustInt1D, onp.ToJustInt1D]  # (data, indices, indptr)
)

_ScalarT_co = TypeVar("_ScalarT_co", bound=_Scalar, default=Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int] | tuple[int, int], default=tuple[int, int], covariant=True)

###

class _csr_base(_cs_matrix[_ScalarT_co, _ShapeT_co], Generic[_ScalarT_co, _ShapeT_co]):
    _format: ClassVar = "csr"
    _allow_nd: ClassVar = 1, 2

    @property
    @override
    def ndim(self, /) -> Literal[1, 2]: ...
    @property
    @override
    def format(self, /) -> Literal["csr"]: ...

    #
    @override
    @overload
    def count_nonzero(self, /, axis: None = None) -> np.intp: ...
    @overload
    def count_nonzero(self: _csr_base[Any, _NeitherD], /, axis: SupportsIndex) -> onp.Array1D[np.intp] | Any: ...
    @overload
    def count_nonzero(self: csr_array[Any, tuple[int]], /, axis: SupportsIndex) -> np.intp: ...  # type: ignore[misc]
    @overload
    def count_nonzero(self: _csr_base[Any, tuple[int, int]], /, axis: SupportsIndex) -> onp.Array1D[np.intp]: ...
    @overload
    def count_nonzero(self: csr_array[Any, Any], /, axis: SupportsIndex) -> onp.Array1D[np.intp] | Any: ...  # type: ignore[misc]

class csr_array(_csr_base[_ScalarT_co, _ShapeT_co], sparray[_ScalarT_co, _ShapeT_co], Generic[_ScalarT_co, _ShapeT_co]):
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> csr_array[_ScalarT_co, tuple[int, int]]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: _Scalar](self, sctype: ST, /) -> csr_array[ST, tuple[int, int]]: ...
    @override
    @type_check_only
    def __assoc_cs__(self, /) -> csr_array[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> csr_array[Any]: ...
    @type_check_only
    def __assoc_add_sub__(self, /) -> Self: ...
    @type_check_only
    def __assoc_add_sub_as_any__(self, /) -> csr_array[Any, _ShapeT_co]: ...
    @override
    @type_check_only
    def __assoc_as_float32__(self, /) -> csr_array[np.float32, _ShapeT_co]: ...
    @override
    @type_check_only
    def __assoc_as_float64__(self, /) -> csr_array[np.float64, _ShapeT_co]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> csr_array[np.complex128, _ShapeT_co]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> csr_array[Any, _ShapeT_co]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> onp.Array1D[_ScalarT_co]: ...

    #
    @overload  # sparse or dense (know dtype & shape)
    def __init__(
        self,
        /,
        arg1: _spbase[_ScalarT_co, _ShapeT_co] | nptc.CanArray[_ShapeT_co, np.dtype[_ScalarT_co]],
        shape: None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # sparse or dense (known shape), dtype: <known>
    def __init__[ST: _Scalar, ShapeT: tuple[int] | tuple[int, int]](
        self: csr_array[ST, ShapeT],
        /,
        arg1: _spbase[_Scalar, ShapeT] | nptc.CanArray[ShapeT, np.dtype[_Scalar]],
        shape: None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # sparse or dense (known shape), dtype: float64-like
    def __init__[ShapeT: tuple[int] | tuple[int, int]](
        self: csr_array[np.float64, ShapeT],
        /,
        arg1: _spbase[_Scalar, ShapeT] | nptc.CanArray[ShapeT, np.dtype[_Scalar]],
        shape: None = None,
        *,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d array-like (know dtype)
    def __init__[ST: _Scalar](
        self: csr_array[ST, tuple[int]],
        /,
        arg1: list[ST],
        shape: _ToShape1D | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # (data, ij) | (data, indices, indptr) (know dtype)
    def __init__[ST: _Scalar, IndexT: onp.ToJustInt1D](
        self: csr_array[ST, tuple[int, int]],
        /,
        arg1: _ToData[onp.ToArray1D[ST, ST], IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like (know dtype)
    def __init__[ST: _Scalar](
        self: csr_array[ST, tuple[int, int]],
        /,
        arg1: onp.ToArray2D[ST, ST],
        shape: _ToShape2D | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like (known dtype)
    def __init__[ST: _Scalar](
        self: csr_array[ST, tuple[Any, ...]],
        /,
        arg1: _ToMatrix[ST],
        shape: _ToShape1D | _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like ~float, dtype: float64-like | None
    def __init__(
        self: csr_array[np.float64, tuple[int]],
        /,
        arg1: _ToShape1D | onp.ToJustFloat64Strict1D,
        shape: _ToShape1D | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-d ~float64, dtype: float64-like | None
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_array[np.float64, tuple[int, int]],
        /,
        arg1: (
            _ToShape2D
            | nptc.CanArray[tuple[int, int], np.dtype[npc.floating64]]
            | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT]
        ),
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: bool-like
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_array[np.bool, tuple[int, int]],
        /,
        arg1: _ToShape2D | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like bool, dtype: bool-like | None
    def __init__(
        self: csr_array[np.bool, tuple[int]],
        /,
        arg1: _ToShape1D | onp.ToJustBoolStrict1D,
        shape: _ToShape1D | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: complex128-like
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_array[np.complex128, tuple[int, int]],
        /,
        arg1: _ToShape2D | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: <known>
    def __init__[ST: _Scalar, IndexT: onp.ToJustInt1D](
        self: csr_array[ST, tuple[int, int]],
        /,
        arg1: _ToShape2D | _spbase[_Scalar, tuple[int, int]] | _ToData[onp.ToComplex1D, IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like bool, dtype: bool-like | None
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_array[np.bool, tuple[int, int]],
        /,
        arg1: onp.ToJustBoolStrict2D | _ToData[list[bool], IndexT],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-d ~int, dtype: int-like | None
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_array[np.int64, tuple[int, int]],
        /,
        arg1: (
            _ToShape2D
            | nptc.CanArray[tuple[int, int], np.dtype[np.int64]]
            | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT]
            | _ToData[list[int], IndexT]
        ),
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence ~int, dtype: int-like | None  (separate for pyright)
    def __init__(
        self: csr_array[np.int64, tuple[int, int]],
        /,
        arg1: Sequence[Sequence[int | np.int64] | onp.CanArrayND[np.int64]],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like ~int, dtype: int-like | None
    def __init__(
        self: csr_array[np.int64, tuple[int]],
        /,
        arg1: _ToShape1D | onp.ToJustInt64Strict1D,
        shape: _ToShape1D | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # (data, ij) | (data, indices, indptr) ~float, dtype: float64-like | None
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_array[np.float64, tuple[int, int]],
        /,
        arg1: _ToData[list[float], IndexT],
        shape: _ToShape1D | _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence +float, dtype: float64-like | None  (separate for pyright)
    def __init__(
        self: csr_array[np.float64, tuple[int, int]],
        /,
        arg1: Sequence[Sequence[float] | onp.CanArrayND[npc.floating64]],
        shape: _ToShape1D | _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like ~complex, dtype: complex128-like | None
    def __init__(
        self: csr_array[np.complex128, tuple[int]],
        /,
        arg1: _ToShape1D | onp.ToJustComplex128Strict1D,
        shape: _ToShape1D | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~complex, dtype: complex128-like | None
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_array[np.complex128, tuple[int, int]],
        /,
        arg1: onp.ToArray2D[complex, npc.complexfloating128] | _ToData[list[complex], IndexT],
        shape: _ToShape1D | _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-D, dtype: <known>
    def __init__[ST: _Scalar](
        self: csr_array[ST, tuple[int]],
        /,
        arg1: _ToShape1D | onp.ToComplexStrict1D | _spbase[_Scalar, tuple[int]],
        shape: _ToShape1D | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-D, dtype: <known>
    def __init__[ST: _Scalar](
        self: csr_array[ST, tuple[int, int]],
        /,
        arg1: onp.ToComplexStrict2D,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # shape: known
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: (
            onp.CanArrayND[_Scalar]
            | Sequence[onp.ToComplex | onp.ToComplex1D]
            | _spbase[Any, _ShapeT_co]
            | _ToData[onp.ToComplex1D, IndexT]
        ),
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override  # type: ignore[override]
    @overload
    def transpose[ST: _Scalar](  # pyrefly: ignore[bad-override]
        self: csr_array[ST, tuple[int, int]], /, axes: tuple[Literal[1, -1], Literal[0]] | None = None, copy: bool = False
    ) -> csc_array[ST]: ...
    @overload
    def transpose[ST: _Scalar](  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
        self: csr_array[ST, tuple[int]], /, axes: None = None, copy: bool = False
    ) -> csr_array[ST, tuple[int]]: ...

class csr_matrix(_csr_base[_ScalarT_co], spmatrix[_ScalarT_co], Generic[_ScalarT_co]):
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> csr_matrix[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: _Scalar](self, sctype: ST, /) -> csr_matrix[ST]: ...
    @override
    @type_check_only
    def __assoc_cs__(self, /) -> Self: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> csr_matrix[Any]: ...
    @type_check_only
    def __assoc_add_sub__(self, /) -> Self: ...
    @type_check_only
    def __assoc_add_sub_as_any__(self, /) -> csr_matrix[Any]: ...
    @override
    @type_check_only
    def __assoc_as_float32__(self, /) -> csr_matrix[np.float32]: ...
    @override
    @type_check_only
    def __assoc_as_float64__(self, /) -> csr_matrix[np.float64]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> csr_matrix[np.complex128]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> csr_matrix[Any]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> onp.Matrix[_ScalarT_co]: ...

    # NOTE: keep in sync with `csc_matrix.__init__`
    @overload  # matrix-like (known dtype)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[ST: _Scalar](
        self: csr_matrix[ST],  # this self annotation works around a mypy bug
        /,
        arg1: _ToMatrix[ST],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like (known dtype)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[ST: _Scalar, IndexT: onp.ToJustInt1D](
        self: csr_matrix[ST],  # this self annotation works around a mypy bug
        /,
        arg1: _ToData[onp.ToArray1D[ST, ST], IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_matrix[np.float64],
        /,
        arg1: _ToShape2D | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: bool-like
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_matrix[np.bool],
        /,
        arg1: _ToShape2D | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-D, dtype: <known> (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: onp.ToComplex1D | onp.ToComplex2D | _spbase | _ToShape2D | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-D, dtype: <known> (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: onp.ToComplex1D | onp.ToComplex2D | _spbase | _ToData[onp.ToArray1D[_Scalar, _Scalar], IndexT],
        shape: _ToShapeND | None,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like bool, dtype: bool-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_matrix[np.bool],
        /,
        arg1: list[bool] | onp.ToJustBoolStrict2D | _ToData[list[bool], IndexT],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~int, dtype: int-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_matrix[np.int64],
        /,
        arg1: list[int] | onp.CanArrayND[np.int64] | _ToData[list[int], IndexT],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence ~int, dtype: int-like | None  (separate for pyright)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__(
        self: csr_matrix[np.int64],
        /,
        arg1: Sequence[Sequence[int] | onp.CanArrayND[np.int64]],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~float, dtype: float64-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_matrix[np.float64],
        /,
        arg1: (
            list[float]
            | onp.CanArrayND[npc.floating64]
            | Sequence[Sequence[float] | onp.CanArrayND[npc.floating64]]
            | _ToData[list[float], IndexT]
        ),
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~complex, dtype: complex128-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self: csr_matrix[np.complex128],
        /,
        arg1: list[complex] | onp.ToArray2D[complex, npc.complexfloating128] | _ToData[list[complex], IndexT],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <unknown>
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csr_array` instead.")
    def __init__[IndexT: onp.ToJustInt1D](
        self,
        /,
        arg1: onp.ToComplex2D | tuple[SupportsIndex, ...] | _spbase | _ToData[onp.ToComplex1D, IndexT],
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @property
    @override
    def ndim(self, /) -> Literal[2]: ...

    #
    @override
    def transpose(  # type: ignore[override] # pyrefly: ignore[bad-override]
        self, /, axes: tuple[Literal[1, -1], Literal[0]] | None = None, copy: bool = False
    ) -> csc_matrix[_ScalarT_co]: ...  # ty: ignore[incompatible-method-override]

    #
    @override
    @overload
    def getnnz(self, /, axis: None = None) -> int: ...
    @overload
    def getnnz(self, /, axis: Literal[0, -2]) -> onp.Array1D[np.intp]: ...
    @overload
    def getnnz(self, /, axis: Literal[1, -1]) -> onp.Array1D[np.int32 | Any]: ...

@deprecated("Will be removed in SciPy 2.2.0 or later. Use `issparse(x) and x.format == 'csr'` instead.")
def isspmatrix_csr(x: object) -> TypeIs[csr_matrix]: ...
