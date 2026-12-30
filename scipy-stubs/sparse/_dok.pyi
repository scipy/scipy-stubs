# NOTE: Adding `@override` to `@overload`ed methods will crash stubtest (mypy 1.13.0)
# mypy: disable-error-code="misc, override"

from collections.abc import Iterable, Iterator, Sequence
from typing import (
    Any,
    ClassVar,
    Generic,
    Literal,
    Never,
    Protocol,
    Self,
    SupportsIndex,
    final,
    overload,
    override,
    type_check_only,
)
from typing_extensions import TypeIs, TypeVar, deprecated

import numpy as np
import numpy.typing as npt
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _CanAsFloat64, _CanDTypeAsAny, _CanToCSR, _spbase, sparray
from ._coo import coo_array, coo_matrix
from ._csr import csr_array, csr_matrix
from ._index import IndexMixin
from ._matrix import spmatrix
from ._typing import _ToShape1D, _ToShape2D, _ToShapeND
from scipy._typing import ShapeND, to_number

__all__ = ["dok_array", "dok_matrix", "isspmatrix_dok"]

###

type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]

# workaround for the typing-spec non-conformance regarding overload behavior of mypy and pyright
type _NoD = tuple[Never] | tuple[Never, Never]

type _ToMatrix[ST: to_number] = _spbase[ST] | onp.CanArrayND[ST] | Sequence[onp.CanArrayND[ST]] | _ToMatrixPy[ST]
type _ToMatrixPy[T] = Sequence[T] | Sequence[Sequence[T]]

type _ToKey1D = onp.ToJustInt | tuple[onp.ToJustInt]
type _ToKey2D = tuple[onp.ToJustInt, onp.ToJustInt]

type _ToKeys1 = Iterable[_ToKey1D]
type _ToKeys2 = Iterable[_ToKey2D]

_ScalarT_co = TypeVar("_ScalarT_co", bound=to_number, default=Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=_1D | _2D, default=_2D, covariant=True)

###

@final
@type_check_only
class _CanKey[KeyT](Protocol):
    @type_check_only
    def __assoc_key__(self, key: KeyT, /) -> None: ...

class _dok_base(  # pyright: ignore[reportIncompatibleMethodOverride]  # ty:ignore[incompatible-method-override]
    _spbase[_ScalarT_co, _ShapeT_co],
    IndexMixin[_ScalarT_co, _ShapeT_co],
    dict[tuple[Any, ...], _ScalarT_co | Any],  # pyrefly:ignore[invalid-variance] # ty:ignore[invalid-generic-class]
    Generic[_ScalarT_co, _ShapeT_co],
):
    _format: ClassVar = "dok"
    _allow_nd: ClassVar = 1, 2

    dtype: np.dtype[_ScalarT_co]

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
    def format(self, /) -> Literal["dok"]: ...
    @property
    @override
    def ndim(self, /) -> Literal[1, 2]: ...
    @property
    @override
    def shape(self, /) -> _ShapeT_co: ...

    # NOTE: This method does not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @overload
    @type_check_only
    def __assoc_key__(self: _dok_base[Any, _NoD], key: Any, /) -> None: ...
    @overload
    @type_check_only
    def __assoc_key__(self: _dok_base[Any, _1D], key: _ToKey1D, /) -> None: ...
    @overload
    @type_check_only
    def __assoc_key__(self: _dok_base[Any, _2D], key: _ToKey2D, /) -> None: ...

    #
    def __init__(
        self,
        /,
        arg1: onp.ToComplexND,
        shape: _ToShape1D | _ToShape2D | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def __round__[OutT](self: _CanToCSR[OutT], /, ndigits: int = 0) -> OutT: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]

    #
    @override
    def __len__(self, /) -> int: ...
    @override
    def __delitem__[KeyT](self: _CanKey[KeyT], key: KeyT, /) -> None: ...  # ty: ignore[incompatible-method-override]

    #
    @override
    @overload
    def setdefault[KeyT, T](self: _CanKey[KeyT], key: KeyT, default: T, /) -> _ScalarT_co | T: ...
    @overload
    def setdefault[KeyT](  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self: _CanKey[KeyT], key: KeyT, default: None = None, /
    ) -> _ScalarT_co | None: ...

    #
    @override
    @overload
    def pop[KeyT](self: _CanKey[KeyT], key: KeyT, /) -> _ScalarT_co: ...
    @overload
    def pop[KeyT, T](  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self: _CanKey[KeyT], key: KeyT, default: T, /
    ) -> _ScalarT_co | T: ...

    #
    @override
    @overload
    def get[KeyT, T](self: _CanKey[KeyT], /, key: KeyT, default: T) -> _ScalarT_co | T: ...  # pyrefly: ignore[bad-override]
    @overload
    def get[KeyT](  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self: _CanKey[KeyT], /, key: KeyT, default: float = 0.0
    ) -> _ScalarT_co | float: ...

    #
    @override
    def update[KeyT](self: _CanKey[KeyT], /, val: dict[Any, Any] | Iterable[tuple[KeyT, onp.ToComplex]]) -> None: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]

    #
    @override
    @overload
    def count_nonzero(self, /, axis: None = None) -> np.intp: ...
    @overload
    def count_nonzero(self: _dok_base[Any, tuple[int, int]], /, axis: SupportsIndex) -> onp.Array1D[np.intp]: ...

    #
    @override
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: bool, /) -> _dok_base[np.bool, _2D]: ...  # pyrefly:ignore[bad-override]
    @overload
    @classmethod
    def fromkeys[ST: to_number](cls, iterable: _ToKeys2, v: ST, /) -> _dok_base[ST, _2D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.JustInt = 1, /) -> _dok_base[np.int_, _2D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.Just[float], /) -> _dok_base[np.float64, _2D]: ...
    @overload
    @classmethod
    def fromkeys(  # pyright:ignore[reportIncompatibleMethodOverride] # ty:ignore[incompatible-method-override]
        cls, iterable: _ToKeys2, v: op.JustComplex, /
    ) -> _dok_base[np.complex128, _2D]: ...

#
class dok_array(_dok_base[_ScalarT_co, _ShapeT_co], sparray[_ScalarT_co, _ShapeT_co], Generic[_ScalarT_co, _ShapeT_co]):  # ty:ignore[incompatible-method-override]
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> coo_array[_ScalarT_co, _2D]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: to_number](self, sctype: ST, /) -> coo_array[ST, _2D]: ...
    @override
    @type_check_only
    def __assoc_cs__(self, /) -> csr_array[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> csr_array[Any]: ...
    @type_check_only
    def __assoc_add_sub__(self, /) -> csr_array[_ScalarT_co, _ShapeT_co]: ...
    @type_check_only
    def __assoc_add_sub_as_any__(self, /) -> csr_array[Any, _ShapeT_co]: ...
    @type_check_only
    def __assoc_as_float32__(self, /) -> dok_array[np.float32, _ShapeT_co]: ...
    @type_check_only
    def __assoc_as_float64__(self, /) -> dok_array[np.float64, _ShapeT_co]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> dok_array[np.complex128, _ShapeT_co]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> dok_array[Any, _ShapeT_co]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> coo_array[_ScalarT_co, _1D]: ...

    # NOTE: keep the 2d overloads in sync with `dok_matrix.__init__`
    # TODO(jorenham): Overloads for specific shape types.
    @overload  # sparse or dense, dtype: <known> (keyword)
    def __init__[ST: to_number, ShapeT: _1D | _2D](
        self: dok_array[ST, ShapeT],
        /,
        arg1: _spbase[to_number, ShapeT] | onp.CanArrayND[to_number, ShapeT],
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-D, dtype: <known> (positional)
    def __init__[ST: to_number](
        self: dok_array[ST, _2D],
        /,
        arg1: _ToShape2D | onp.ToComplexStrict2D | _spbase[to_number, _2D],
        shape: _ToShapeND | None,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-D, dtype: <known> (positional)
    def __init__[ST: to_number](
        self: dok_array[ST, _1D],
        /,
        arg1: onp.ToComplexStrict1D | _spbase[to_number, _1D],
        shape: _ToShape1D | None,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # sparse or dense (know dtype & shape), dtype: None
    def __init__(
        self,
        /,
        arg1: _spbase[_ScalarT_co, _ShapeT_co] | onp.CanArrayND[_ScalarT_co, _ShapeT_co],
        shape: _ShapeT_co | _ToShapeND | None = None,
        dtype: onp.ToDType[_ScalarT_co] | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d array-like (know dtype), dtype: None
    def __init__[ST: to_number](
        self: dok_array[ST, _1D],
        /,
        arg1: list[ST],
        shape: _ToShape1D | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d array-like (know dtype), dtype: None
    def __init__[ST: to_number](
        self: dok_array[ST, _2D],
        /,
        arg1: Sequence[Sequence[ST] | onp.CanArrayND[ST]],  # assumes max. 2-d
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-d array-like ~float, dtype: float64-like | None
    def __init__(
        self: dok_array[np.float64, _2D],
        /,
        arg1: _ToShape2D | onp.ToJustFloat64Strict2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like ~float, dtype: float64-like | None
    def __init__(
        self: dok_array[np.float64, _1D],
        /,
        arg1: _ToShape1D | onp.ToJustFloat64Strict1D,
        shape: _ToShape1D | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-d array-like bool, dtype: bool-like | None
    def __init__(
        self: dok_array[np.bool, _2D],
        /,
        arg1: _ToShape2D | onp.ToJustBoolStrict2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like bool, dtype: bool-like | None
    def __init__(
        self: dok_array[np.bool, _1D],
        /,
        arg1: _ToShape1D | onp.ToJustBoolStrict1D,
        shape: _ToShape1D | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-D, dtype: <known> (keyword)
    def __init__[ST: to_number](
        self: dok_array[ST, _2D],
        /,
        arg1: _ToShape2D | onp.ToComplexStrict2D,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-D, dtype: <known> (keyword)
    def __init__[ST: to_number](
        self: dok_array[ST, _1D],
        /,
        arg1: _ToShape1D | onp.ToComplexStrict1D,
        shape: _ToShape1D | None = None,
        *,
        dtype: onp.ToDType[ST],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-d array-like ~int, dtype: int-like | None
    def __init__(
        self: dok_array[np.int64, _2D],
        /,
        arg1: _ToShape2D | onp.CanArrayND[np.int64, _2D],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d sequence ~int, dtype: int-like | None  (separate for pyright)
    def __init__(
        self: dok_array[np.int64, _2D],
        /,
        arg1: Sequence[Sequence[op.JustInt] | onp.CanArrayND[np.int64]],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like ~int, dtype: int-like | None
    def __init__(
        self: dok_array[np.int64, _1D],
        /,
        arg1: _ToShape1D | list[int] | onp.CanArray1D[np.int64],
        shape: _ToShape1D | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | 2-d array-like ~complex, dtype: complex128-like | None
    def __init__(
        self: dok_array[np.complex128, _2D],
        /,
        arg1: _ToShape2D | onp.ToJustComplex128Strict2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 1-d shape-like | 1-d array-like ~complex, dtype: complex128-like | None
    def __init__(
        self: dok_array[np.complex128, _1D],
        /,
        arg1: _ToShape1D | onp.ToJustComplex128Strict1D,
        shape: _ToShape1D | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <unknown>
    def __init__(
        self: dok_array[Any, ShapeND],
        /,
        arg1: onp.CanArrayND[to_number] | Sequence[onp.ToComplex | onp.ToComplex1D] | _spbase,
        shape: _ToShape1D | _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def __or__(self, other: Never, /) -> Never: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def __ror__(self, other: Never, /) -> Never: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def __ior__(self, other: Never, /) -> Self: ...  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]

    #
    # NOTE: This horrible code duplication is required due to the lack of higher-kinded typing (HKT) support.
    # https://github.com/python/typing/issues/548
    @override
    @overload
    @classmethod
    def fromkeys(cls, iterable: Iterable[Never], v: bool, /) -> dok_array[np.bool, ShapeND]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: bool, /) -> dok_array[np.bool, _2D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys1, v: bool, /) -> dok_array[np.bool, _1D]: ...
    @overload
    @classmethod
    def fromkeys[ST: to_number](cls, iterable: Iterable[Never], v: ST, /) -> dok_array[ST, ShapeND]: ...
    @overload
    @classmethod
    def fromkeys[ST: to_number](cls, iterable: _ToKeys2, v: ST, /) -> dok_array[ST, _2D]: ...
    @overload
    @classmethod
    def fromkeys[ST: to_number](cls, iterable: _ToKeys1, v: ST, /) -> dok_array[ST, _1D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: Iterable[Never], v: op.JustInt = 1, /) -> dok_array[np.int_, ShapeND]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.JustInt = 1, /) -> dok_array[np.int_, _2D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys1, v: op.JustInt = 1, /) -> dok_array[np.int_, _1D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: Iterable[Never], v: op.Just[float], /) -> dok_array[np.float64, ShapeND]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.Just[float], /) -> dok_array[np.float64, _2D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys1, v: op.Just[float], /) -> dok_array[np.float64, _1D]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: Iterable[Never], v: op.JustComplex, /) -> dok_array[np.complex128, ShapeND]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.JustComplex, /) -> dok_array[np.complex128, _2D]: ...
    @overload
    @classmethod
    def fromkeys(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, iterable: _ToKeys1, v: op.JustComplex, /
    ) -> dok_array[np.complex128, _1D]: ...

#
class dok_matrix(_dok_base[_ScalarT_co, tuple[int, int]], spmatrix[_ScalarT_co], Generic[_ScalarT_co]):  # ty:ignore[incompatible-method-override]
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> coo_matrix[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: to_number](self, sctype: ST, /) -> coo_matrix[ST]: ...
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
    def __assoc_as_float32__(self, /) -> dok_matrix[np.float32]: ...
    @type_check_only
    def __assoc_as_float64__(self, /) -> dok_matrix[np.float64]: ...
    @type_check_only
    def __assoc_as_complex128__(self, /) -> dok_matrix[np.complex128]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> dok_matrix[Any]: ...
    @type_check_only
    def __assoc_inner_index__(self, /) -> Self: ...

    #
    @property
    @override
    def ndim(self, /) -> Literal[2]: ...

    # NOTE: keep the in sync with `dok_array.__init__`
    @overload  # matrix-like (known dtype), dtype: None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__[ST: to_number](
        self: dok_matrix[ST],  # this self annotation works around a mypy bug
        /,
        arg1: _ToMatrix[ST],
        shape: _ToShapeND | None = None,
        dtype: None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | matrix-like, dtype: ?  (workaround)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self: dok_matrix[Any],
        /,
        arg1: onp.ToComplex2D | _spbase | _ToShape2D,
        shape: _ToShapeND | None = None,
        *,
        dtype: np.dtype[Never],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | matrix-like builtins.float, dtype: float64-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self: dok_matrix[np.float64],
        /,
        arg1: _ToShape2D | onp.ToJustFloat64Strict2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyFloat64DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | matrix-like builtins.bool, dtype: bool-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self: dok_matrix[np.bool],
        /,
        arg1: _ToShape2D | onp.ToJustBoolStrict2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyBoolDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # 2-d shape-like | matrix-like, dtype: <known> (keyword)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self,
        /,
        arg1: onp.ToComplex2D | _spbase | _ToShape2D,
        shape: _ToShapeND | None = None,
        *,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.int, dtype: int-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self: dok_matrix[np.int64],
        /,
        arg1: onp.CanArrayND[np.int64] | Sequence[Sequence[op.JustInt] | onp.CanArrayND[np.int64]],
        shape: _ToShapeND | None = None,
        dtype: onp.AnyIntDType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # matrix-like builtins.complex, dtype: complex128-like | None
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self: dok_matrix[np.complex128],
        /,
        arg1: onp.ToJustComplex128Strict2D,
        shape: _ToShapeND | None = None,
        dtype: onp.AnyComplex128DType | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <known> (positional)
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self,
        /,
        arg1: onp.ToComplex2D | _spbase,
        shape: _ToShapeND | None,
        dtype: onp.ToDType[_ScalarT_co],
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...
    @overload  # dtype: <unknown>
    @deprecated("Will be removed in SciPy 2.2.0 or later. Use `dok_array` instead.")
    def __init__(
        self,
        /,
        arg1: onp.ToComplex2D | tuple[SupportsIndex, ...] | _spbase,
        shape: _ToShapeND | None = None,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        *,
        maxprint: int | None = None,
    ) -> None: ...

    #
    @override
    def __reversed__(self, /) -> Iterator[tuple[int, int]]: ...

    #
    @override
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: bool, /) -> dok_matrix[np.bool]: ...
    @overload
    @classmethod
    def fromkeys[ST: to_number](cls, iterable: _ToKeys2, v: ST, /) -> dok_matrix[ST]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.JustInt = 1, /) -> dok_matrix[np.int_]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.Just[float], /) -> dok_matrix[np.float64]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: _ToKeys2, v: op.JustComplex, /) -> dok_matrix[np.complex128]: ...

#
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `issparse(x) and x.format == 'dok'` instead.")
def isspmatrix_dok(x: object) -> TypeIs[dok_matrix]: ...
