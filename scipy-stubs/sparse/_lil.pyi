from collections.abc import Sequence
from typing import Any, Generic, Literal, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeIs, TypeVar, deprecated

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _CanAsFloat64, _CanDTypeAsAny, _CanToCSR, _spbase, sparray
from ._coo import coo_array, coo_matrix
from ._csr import csr_array, csr_matrix
from ._index import IndexMixin
from ._matrix import spmatrix
from ._typing import _ToShape2D, _ToShapeND

__all__ = ["isspmatrix_lil", "lil_array", "lil_matrix"]

###

type _Scalar = npc.number | np.bool

type _ToMatrixPy[T] = list[T] | list[list[T]]  # intentionally invariant
type _ToMatrix[ST: _Scalar] = _spbase[ST] | onp.CanArrayND[ST] | Sequence[onp.CanArrayND[ST]] | _ToMatrixPy[ST]
type _ToAnyLIL = tuple[SupportsIndex, ...] | _ToMatrix[Any]

_ScalarT_co = TypeVar("_ScalarT_co", bound=_Scalar, default=Any, covariant=True)

###

class _lil_base(_spbase[_ScalarT_co, tuple[int, int]], IndexMixin[_ScalarT_co, tuple[int, int]], Generic[_ScalarT_co]):
    dtype: np.dtype[_ScalarT_co]
    data: onp.Array1D[np.object_]
    rows: onp.Array1D[np.object_]

    # keep in sync with `_spbase.__assoc_real__`
    @override
    @type_check_only
    @overload  # ~c64 | ~c160
    def __assoc_real__[OutT](self: _CanToCSR[_CanDTypeAsAny[npc.complexfloating160 | np.complex64, OutT]], /) -> OutT: ...
    @overload  # ~c128
    def __assoc_real__[OutT](self: _CanToCSR[_CanAsFloat64[np.complex128, OutT]], /) -> OutT: ...
    @overload  # fallback
    def __assoc_real__[OutT](self: _CanToCSR[OutT], /) -> OutT: ...  # ty: ignore[incompatible-method-override]

    #
    @property
    @override
    def format(self, /) -> Literal["lil"]: ...
    @property
    @override
    def ndim(self, /) -> Literal[2]: ...
    @property
    @override
    def shape(self, /) -> tuple[int, int]: ...

    #
    def __init__(
        self,
        /,
        arg1: onp.ToComplex2D,
        shape: _ToShape2D | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def __neg__[OutT](self: _CanToCSR[OutT], /) -> OutT: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def __round__[OutT](self: _CanToCSR[OutT], /, ndigits: int = 0) -> OutT: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]

    #
    @override
    def __iadd__(self, other: onp.ToFalse | _spbase | onp.ArrayND[npc.number | np.bool], /) -> Self: ...  # type: ignore[override]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def __isub__(self, other: onp.ToFalse | _spbase | onp.ArrayND[npc.number | np.bool], /) -> Self: ...  # type: ignore[override]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def __imul__(self, other: onp.ToComplex, /) -> Self: ...  # type: ignore[override]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def __itruediv__(self, other: onp.ToComplex, /) -> Self: ...  # type: ignore[override]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]

    #
    @override
    def tolil(self, /, copy: bool = False) -> Self: ...  # type: ignore[override]
    @override
    def resize(self, /, *shape: int | tuple[int, int]) -> None: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override] # zuban: ignore[override]

    #
    @override
    @overload
    def count_nonzero(self, /, axis: None = None) -> np.intp: ...
    @overload
    def count_nonzero(self, /, axis: SupportsIndex) -> onp.Array1D[np.intp]: ...

    #
    def getrowview(self, /, i: SupportsIndex) -> Self: ...
    def getrow(self, /, i: onp.ToJustInt) -> lil_array[_ScalarT_co] | csr_matrix[_ScalarT_co]: ...

class lil_array(_lil_base[_ScalarT_co], sparray[_ScalarT_co, tuple[int, int]], Generic[_ScalarT_co]):  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[misc]
    # NOTE: These two methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> coo_array[_ScalarT_co, tuple[int, int]]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: _Scalar](self, sctype: ST, /) -> coo_array[ST, tuple[int, int]]: ...
    @override
    @type_check_only
    def __assoc_cs__(self, /) -> csr_array[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> csr_array[Any]: ...
    @type_check_only
    def __assoc_add_sub__(self, /) -> csr_array[_ScalarT_co]: ...
    @type_check_only
    def __assoc_add_sub_as_any__(self, /) -> csr_array[Any]: ...
    @type_check_only
    def __assoc_as_float32__(self, /) -> lil_array[np.float32]: ...
    @type_check_only
    def __assoc_as_float64__(self, /) -> lil_array[np.float64]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> lil_array[np.complex128]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> lil_array[Any]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> coo_array[_ScalarT_co, tuple[int]]: ...

    # NOTE: keep the in sync with `lil_matrix.__init__`
    @overload  # matrix-like (known dtype), dtype: None
    def __init__(
        self,
        /,
        arg1: _ToMatrix[_ScalarT_co],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: float64-like | None
    def __init__(
        self: lil_array[np.float64],
        /,
        arg1: _ToShape2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: bool-like (positional)
    def __init__(
        self: lil_array[np.bool],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: bool-like (keyword)
    def __init__(
        self: lil_array[np.bool],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: int-like (positional)
    def __init__(
        self: lil_array[np.int_],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: int-like (keyword)
    def __init__(
        self: lil_array[np.int_],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: float64-like (positional)
    def __init__(
        self: lil_array[np.float64],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: float64-like (keyword)
    def __init__(
        self: lil_array[np.float64],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: complex128-like (positional)
    def __init__(
        self: lil_array[np.complex128],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: complex128-like (keyword)
    def __init__(
        self: lil_array[np.complex128],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.bool, dtype: bool-like | None
    def __init__(
        self: lil_array[np.bool],
        /,
        arg1: _ToMatrixPy[bool],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.int, dtype: int-like | None
    def __init__(
        self: lil_array[np.int_],
        /,
        arg1: _ToMatrixPy[int],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.float, dtype: float64-like | None
    def __init__(
        self: lil_array[np.float64],
        /,
        arg1: _ToMatrixPy[float],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.complex, dtype: complex128-like | None
    def __init__(
        self: lil_array[np.complex128],
        /,
        arg1: _ToMatrixPy[complex],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <known> (positional)
    def __init__(
        self,
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <known> (keyword)
    def __init__(
        self,
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <unknown>
    def __init__(
        self,
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def getrow(self, /, i: onp.ToJustInt) -> lil_array[_ScalarT_co]: ...

    #
    @override
    def reshape(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
        self, /, *shape: SupportsIndex | tuple[SupportsIndex, ...], order: Literal["C", "F"] = "C", copy: bool = False
    ) -> lil_array[_ScalarT_co]: ...

class lil_matrix(_lil_base[_ScalarT_co], spmatrix[_ScalarT_co], Generic[_ScalarT_co]):  # pyright: ignore[reportIncompatibleMethodOverride]  # zuban: ignore[misc]
    # NOTE: These two methods do not exist at runtime.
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
    @type_check_only
    def __assoc_as_float32__(self, /) -> lil_matrix[np.float32]: ...
    @type_check_only
    def __assoc_as_float64__(self, /) -> lil_matrix[np.float64]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> lil_matrix[np.complex128]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> lil_matrix[Any]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> Self: ...

    # NOTE: keep the in sync with `lil_array.__init__`
    @overload  # matrix-like (known dtype), dtype: None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self,
        /,
        arg1: _ToMatrix[_ScalarT_co],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: float64-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.float64],
        /,
        arg1: _ToShape2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: bool-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.bool],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: bool-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.bool],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyBoolDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: int-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.int_],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: int-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.int_],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyIntDType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: float64-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.float64],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: float64-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.float64],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyFloat64DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: complex128-like (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.complex128],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like, dtype: complex128-like (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.complex128],
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.AnyComplex128DType,
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.bool, dtype: bool-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.bool],
        /,
        arg1: _ToMatrixPy[bool],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.int, dtype: int-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.int_],
        /,
        arg1: _ToMatrixPy[int],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.float, dtype: float64-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.float64],
        /,
        arg1: _ToMatrixPy[float],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.complex, dtype: complex128-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self: lil_matrix[np.complex128],
        /,
        arg1: _ToMatrixPy[complex],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <known> (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self,
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <known> (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self,
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <unknown>
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `lil_array` instead.")
    def __init__(
        self,
        /,
        arg1: _ToAnyLIL,
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def getrow(self, /, i: onp.ToJustInt) -> csr_matrix[_ScalarT_co]: ...

    #
    @override
    def reshape(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
        self, /, *shape: SupportsIndex | tuple[SupportsIndex, ...], order: Literal["C", "F"] = "C", copy: bool = False
    ) -> lil_matrix[_ScalarT_co]: ...

    # NOTE: using `@override` together with `@overload` causes stubtest to crash...
    @override
    @overload
    def getnnz(self, /, axis: None = None) -> int: ...
    @overload
    def getnnz(self, /, axis: SupportsIndex) -> onp.Array1D[np.intp]: ...

#
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `issparse(x) and x.format == 'lil'` instead.")
def isspmatrix_lil(x: object) -> TypeIs[lil_matrix]: ...
