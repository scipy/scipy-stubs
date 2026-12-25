from collections.abc import Sequence
from typing import Any, ClassVar, Generic, Literal, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeIs, TypeVar, deprecated

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import sparray
from ._compressed import _cs_matrix
from ._csr import _csr_base, csr_array, csr_matrix
from ._matrix import spmatrix
from ._typing import _Sparse2D, _ToShape2D, _ToShapeND

__all__ = ["csc_array", "csc_matrix", "isspmatrix_csc"]

###

type _Scalar = npc.number | np.bool

type _ToIndices = onp.CanArrayND[npc.integer] | Sequence[int]

# `(data, (row_ind, col_ind))` or `(data, indices, indptr)`
type _RawCSC[T, IndexT] = tuple[T, tuple[_ToIndices, _ToIndices] | list[IndexT]] | tuple[T, _ToIndices, _ToIndices]
type _ToCSC[ST: _Scalar, IndexT] = (
    _Sparse2D[ST]
    | onp.CanArrayND[ST]
    | _RawCSC[onp.CanArrayND[ST] | Sequence[ST], IndexT]
    | Sequence[Sequence[ST]]
    | list[onp.ArrayND[ST]]
)
type _ToAnyCSC[IndexT] = (
    tuple[SupportsIndex, ...] | _Sparse2D[_Scalar] | onp.ToArray2D[complex, _Scalar] | _RawCSC[onp.ToComplex1D, IndexT]
)
type _ToFloatCSC[IndexT] = _RawCSC[Sequence[float], IndexT] | _ToShape2D
type _ToComplexCSC[IndexT] = Sequence[Sequence[complex]] | _RawCSC[Sequence[complex], IndexT]

_ScalarT_co = TypeVar("_ScalarT_co", bound=_Scalar, default=Any, covariant=True)

###

class _csc_base(_cs_matrix[_ScalarT_co, tuple[int, int]], Generic[_ScalarT_co]):
    _format: ClassVar = "csc"

    @property
    @override
    def format(self, /) -> Literal["csc"]: ...
    @property
    @override
    def ndim(self, /) -> Literal[2]: ...

    #
    @override
    def transpose(  # type: ignore[override] # pyrefly: ignore[bad-override]
        self, /, axes: tuple[Literal[1, -1], Literal[0]] | None = None, copy: bool = False
    ) -> _csr_base[_ScalarT_co, tuple[int, int]]: ...  # ty: ignore[incompatible-method-override]

    #
    @override
    @overload
    def count_nonzero(self, /, axis: None = None) -> np.intp: ...
    @overload
    def count_nonzero(self, /, axis: SupportsIndex) -> onp.Array1D[np.intp]: ...

class csc_array(_csc_base[_ScalarT_co], sparray[_ScalarT_co, tuple[int, int]], Generic[_ScalarT_co]):
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> csc_array[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: _Scalar](self, sctype: ST, /) -> csc_array[ST]: ...
    @override
    @type_check_only
    def __assoc_cs__(self, /) -> Self: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> csc_array[Any]: ...
    @type_check_only
    def __assoc_add_sub__(self, /) -> Self: ...
    @type_check_only
    def __assoc_add_sub_as_any__(self, /) -> csc_array[Any]: ...
    @override
    @type_check_only
    def __assoc_as_float32__(self, /) -> csc_array[np.float32]: ...
    @override
    @type_check_only
    def __assoc_as_float64__(self, /) -> csc_array[np.float64]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> csc_array[np.complex128]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> csc_array[Any]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> onp.Array1D[_ScalarT_co]: ...

    # NOTE: keep in sync with `csc_matrix.__init__`
    @overload  # matrix-like (known dtype)
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToCSC[_ScalarT_co, IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like bool
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.bool],
        /,
        arg1: _RawCSC[Sequence[bool], IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence bool  (separate for pyright)
    def __init__(
        self: csc_array[np.bool],
        /,
        arg1: Sequence[Sequence[bool]],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~int
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.int_],
        /,
        arg1: _RawCSC[Sequence[int], IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence ~int  (separate for pyright)
    def __init__(
        self: csc_array[np.int_],
        /,
        arg1: Sequence[Sequence[int]],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~float
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.float64],
        /,
        arg1: _ToFloatCSC[IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence ~float  (separate for pyright)
    def __init__(
        self: csc_array[np.float64],
        /,
        arg1: Sequence[Sequence[float]],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~complex
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.complex128],
        /,
        arg1: _ToComplexCSC[IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: bool-like (positional)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.bool],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: bool-like (keyword)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.bool],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: int-like (positional)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.int_],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: int-like (keyword)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.int_],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: float-like (positional)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.float64],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: float-like (keyword)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.float64],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: complex128-like (positional)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.complex128],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: complex128-like (keyword)
    def __init__[IndexT: _ToIndices](
        self: csc_array[np.complex128],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-D, dtype: <known> (positional)
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-D, dtype: <known> (keyword)
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <unknown>
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def transpose(  # type: ignore[override]  # pyrefly: ignore[bad-override]
        self, /, axes: tuple[Literal[1, -1], Literal[0]] | None = None, copy: bool = False
    ) -> csr_array[_ScalarT_co, tuple[int, int]]: ...

class csc_matrix(_csc_base[_ScalarT_co], spmatrix[_ScalarT_co], Generic[_ScalarT_co]):
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> csc_matrix[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: _Scalar](self, sctype: ST, /) -> csc_matrix[ST]: ...
    @override
    @type_check_only
    def __assoc_cs__(self, /) -> Self: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> csc_matrix[Any]: ...
    @type_check_only
    def __assoc_add_sub__(self, /) -> Self: ...
    @type_check_only
    def __assoc_add_sub_as_any__(self, /) -> csc_matrix[Any]: ...
    @override
    @type_check_only
    def __assoc_as_float32__(self, /) -> csc_matrix[np.float32]: ...
    @override
    @type_check_only
    def __assoc_as_float64__(self, /) -> csc_matrix[np.float64]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> csc_matrix[np.complex128]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> csc_matrix[Any]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> onp.Matrix[_ScalarT_co]: ...

    # NOTE: keep in sync with `csc_array.__init__`
    @overload  # matrix-like (known dtype)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToCSC[_ScalarT_co, IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like bool
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.bool],
        /,
        arg1: list[bool] | _RawCSC[Sequence[bool], IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence bool  (separate for pyright)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__(
        self: csc_matrix[np.bool],
        /,
        arg1: Sequence[Sequence[bool]],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~int
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.int_],
        /,
        arg1: list[int] | _RawCSC[Sequence[int], IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence ~int  (separate for pyright)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__(
        self: csc_matrix[np.int_],
        /,
        arg1: Sequence[Sequence[int]],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~float
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.float64],
        /,
        arg1: list[float] | _ToFloatCSC[IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence ~float  (separate for pyright)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__(
        self: csc_matrix[np.float64],
        /,
        arg1: Sequence[Sequence[float]],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like ~complex
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.complex128],
        /,
        arg1: list[complex] | _ToComplexCSC[IndexT],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: bool-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.bool],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: bool-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.bool],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: int-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.int_],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: int-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.int_],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: float-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.float64],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: float-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.float64],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: complex128-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.complex128],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: complex128-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self: csc_matrix[np.complex128],
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-D, dtype: <known> (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-D, dtype: <known> (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <unknown>
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `csc_array` instead.")
    def __init__[IndexT: _ToIndices](
        self,
        /,
        arg1: _ToAnyCSC[IndexT],
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def transpose(  # type: ignore[override]  # pyrefly: ignore[bad-override]
        self, /, axes: tuple[Literal[1, -1], Literal[0]] | None = None, copy: bool = False
    ) -> csr_matrix[_ScalarT_co]: ...

    #
    @override
    @overload
    def getnnz(self, /, axis: None = None) -> int: ...
    @overload
    def getnnz(self, /, axis: Literal[1, -1]) -> onp.Array1D[np.intp]: ...
    @overload
    def getnnz(self, /, axis: SupportsIndex) -> onp.Array1D[np.int32 | Any]: ...

@deprecated("Will be removed in SciPy 2.2.0 or later. Use `issparse(x) and x.format == 'csc'` instead.")
def isspmatrix_csc(x: object) -> TypeIs[csc_matrix[Any]]: ...
