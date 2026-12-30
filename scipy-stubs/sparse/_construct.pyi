from collections.abc import Callable, Iterable, Sequence as Seq
from typing import Any, Literal, Never, Protocol, SupportsIndex, overload, type_check_only
from typing_extensions import deprecated

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _spbase, sparray
from ._bsr import bsr_array, bsr_matrix
from ._coo import coo_array, coo_matrix
from ._csc import csc_array, csc_matrix
from ._csr import csr_array, csr_matrix
from ._dia import dia_array, dia_matrix
from ._dok import dok_array, dok_matrix
from ._lil import lil_array, lil_matrix
from ._matrix import spmatrix
from ._typing import _CanStack, _CanStackAs, _Format, _ToShape2D, _ToShapeND
from scipy._typing import ToComplexMax2D, to_number

__all__ = [
    "block_array",
    "block_diag",
    "bmat",
    "diags",
    "diags_array",
    "expand_dims",
    "eye",
    "eye_array",
    "hstack",
    "identity",
    "kron",
    "kronsum",
    "matrix_transpose",
    "permute_dims",
    "rand",
    "random",
    "random_array",
    "spdiags",
    "swapaxes",
    "vstack",
]

###

type _ToDType = type[complex | to_number] | np.dtype[to_number] | str

type _SpArray2D[ScalarT: to_number] = sparray[ScalarT, tuple[int, int]]
type _COOArray2D[ScalarT: to_number] = coo_array[ScalarT, tuple[int, int]]
type _CSRArray2D[ScalarT: to_number] = csr_array[ScalarT, tuple[int, int]]
type _DOKArray2D[ScalarT: to_number] = dok_array[ScalarT, tuple[int, int]]
type _SpMatrix[ScalarT: to_number] = (
    bsr_matrix[ScalarT]
    | coo_matrix[ScalarT]
    | csc_matrix[ScalarT]
    | csr_matrix[ScalarT]
    | dia_matrix[ScalarT]
    | dok_matrix[ScalarT]
    | lil_matrix[ScalarT]
)

type _ToArray1D2D[ScalarT: to_number] = onp.CanArrayND[ScalarT] | Seq[ScalarT | Seq[ScalarT] | onp.CanArrayND[ScalarT]]
type _ToDiagonals[ScalarT: to_number] = onp.CanArrayND[ScalarT] | Seq[ScalarT | Seq[ScalarT] | op.Just[onp.ArrayND[ScalarT]]]
type _ToDense2D[ScalarT: to_number] = (
    op.Just[onp.ArrayND[ScalarT]] | op.Just[onp.Matrix[ScalarT]] | Seq[Seq[ScalarT] | op.Just[onp.ArrayND[ScalarT]]]
)
type _ToSpMatrix[ScalarT: to_number] = spmatrix[ScalarT] | _ToDense2D[ScalarT]
type _ToSparse1D[ScalarT: to_number] = _spbase[ScalarT, tuple[int]] | onp.ToArray1D[Never, ScalarT]
type _ToSparse1D2D[ScalarT: to_number] = _spbase[ScalarT, tuple[int] | tuple[int, int]] | _ToDense2D[ScalarT]
type _ToSparse2D[ScalarT: to_number] = _spbase[ScalarT, tuple[int, int]] | _ToDense2D[ScalarT]

type _FmtBSR = Literal["bsr"]
type _FmtCOO = Literal["coo"]
type _FmtCSC = Literal["csc"]
type _FmtCSR = Literal["csr"]
type _FmtDIA = Literal["dia"]
type _FmtDOK = Literal["dok"]
type _FmtLIL = Literal["lil"]

# TODO(julvandenbroeck): find a way to separate float and complex
type _ToComplex1D2D = onp.CanArrayND[to_number] | Seq[onp.ToComplex | onp.ToComplex1D]
type _ToDense = onp.CanArrayND[to_number] | Seq[ToComplexMax2D]
type _Offsets = onp.ToJustInt | onp.ToJustInt1D
type _ToDiagsShape = _ToShape2D | list[int] | onp.Array1D[npc.integer]

type _DataRVS = Callable[[int], onp.ArrayND[to_number]]

type _ToBlocks[T] = Seq[Seq[T | None]]
type _ToBlocksSpArray[ScalarT: to_number] = _ToBlocks[_SpArray2D[ScalarT]]
type _ToBlocksCanStackAs[ScalarT: to_number, T] = Seq[Seq[_CanStackAs[ScalarT, T]]]
type _ToBlocksSparse[ScalarT: to_number] = _ToBlocks[_spbase[ScalarT]]
type _ToBlocksUnkown = _ToBlocks[_spbase | onp.ToComplex1D | onp.ToComplex2D] | onp.ArrayND[np.object_]

type _ToMatsDiag[ScalarT: to_number] = Iterable[_spbase[ScalarT] | onp.ToArrayND[Never, ScalarT]]
type _ToMatsDiagUnknown = Iterable[
    _spbase | onp.ArrayND[to_number] | complex | npc.number | Seq[onp.ToComplex] | Seq[onp.ToComplex1D]
]

@type_check_only
class _DataSampler(Protocol):
    def __call__(self, /, *, size: int) -> onp.ArrayND[to_number]: ...

@type_check_only
class _HasMT[MT](Protocol):
    @property
    def mT(self) -> MT: ...

###

@overload  # nasty workaround for https://github.com/microsoft/pyright/issues/10232
def expand_dims[ScalarT: to_number](
    A: sparray[ScalarT, tuple[Never] | tuple[Never, Never]], /, *, axis: onp.ToJustInt = 0
) -> coo_array[ScalarT, tuple[int, int, *tuple[Any, ...]]]: ...
@overload
def expand_dims[ScalarT: to_number](
    A: sparray[ScalarT, tuple[int]], /, *, axis: onp.ToJustInt = 0
) -> coo_array[ScalarT, tuple[int, int]]: ...
@overload
def expand_dims[ScalarT: to_number](
    A: _SpArray2D[ScalarT], /, *, axis: onp.ToJustInt = 0
) -> coo_array[ScalarT, tuple[int, int, int]]: ...
@overload
def expand_dims[ScalarT: to_number](
    A: sparray[ScalarT, tuple[int, int, int]], /, *, axis: onp.ToJustInt = 0
) -> coo_array[ScalarT, tuple[int, int, int, int]]: ...
@overload
def expand_dims[ScalarT: to_number](
    A: sparray[ScalarT, tuple[int, int, int, int, *tuple[int, ...]]], /, *, axis: onp.ToJustInt = 0
) -> coo_array[ScalarT, tuple[int, int, int, int, int, *tuple[Any, ...]]]: ...
@overload  # TODO(@jorenham): shape-typing for coo_matrix
def expand_dims[ScalarT: to_number](A: spmatrix[ScalarT], /, *, axis: onp.ToJustInt = 0) -> coo_matrix[ScalarT]: ...

#
@overload
def swapaxes[ScalarT: to_number, ShapeT: tuple[int, *tuple[int, ...]]](
    A: sparray[ScalarT, ShapeT], axis1: onp.ToJustInt, axis2: onp.ToJustInt
) -> coo_array[ScalarT, ShapeT]: ...
@overload  # TODO(@jorenham): shape-typing for coo_matrix
def swapaxes[ScalarT: to_number](A: spmatrix[ScalarT], axis1: onp.ToJustInt, axis2: onp.ToJustInt) -> coo_matrix[ScalarT]: ...

#
@overload
def permute_dims[ScalarT: to_number, ShapeT: tuple[int, *tuple[int, ...]]](
    A: sparray[ScalarT, ShapeT], axes: Seq[SupportsIndex] | None = None, copy: bool = False
) -> coo_array[ScalarT, ShapeT]: ...
@overload  # TODO(@jorenham): shape-typing for coo_matrix
def permute_dims[ScalarT: to_number](
    A: spmatrix[ScalarT], axes: Seq[SupportsIndex] | None = None, copy: bool = False
) -> coo_matrix[ScalarT]: ...

###
@overload  # diagonals: <known>, format: "dia" | None, dtype: None
def diags_array[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDIA | None = None,
    dtype: None = None,
) -> dia_array[ScalarT]: ...
@overload  # diagonals: <known>, format: "bsr", dtype: None
def diags_array[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtBSR,
    dtype: None = None,
) -> bsr_array[ScalarT]: ...
@overload  # diagonals: <known>, format: "coo", dtype: None
def diags_array[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCOO,
    dtype: None = None,
) -> _COOArray2D[ScalarT]: ...
@overload  # diagonals: <known>, format: "csc", dtype: None
def diags_array[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSC,
    dtype: None = None,
) -> csc_array[ScalarT]: ...
@overload  # diagonals: <known>, format: "csr", dtype: None
def diags_array[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSR,
    dtype: None = None,
) -> _CSRArray2D[ScalarT]: ...
@overload  # diagonals: <known>, format: "dok", dtype: None
def diags_array[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDOK,
    dtype: None = None,
) -> _DOKArray2D[ScalarT]: ...
@overload  # diagonals: <known>, format: "lil", dtype: None
def diags_array[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtLIL,
    dtype: None = None,
) -> lil_array[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "dia" | None, dtype: float64-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDIA | None = None,
    dtype: onp.AnyFloat64DType,
) -> dia_array[np.float64]: ...
@overload  # diagonals: <unknown>, format: "bsr", dtype: float64-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtBSR,
    dtype: onp.AnyFloat64DType,
) -> bsr_array[np.float64]: ...
@overload  # diagonals: <unknown>, format: "coo", dtype: float64-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCOO,
    dtype: onp.AnyFloat64DType,
) -> _COOArray2D[np.float64]: ...
@overload  # diagonals: <unknown>, format: "csc", dtype: float64-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSC,
    dtype: onp.AnyFloat64DType,
) -> csc_array[np.float64]: ...
@overload  # diagonals: <unknown>, format: "csr", dtype: float64-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSR,
    dtype: onp.AnyFloat64DType,
) -> _CSRArray2D[np.float64]: ...
@overload  # diagonals: <unknown>, format: "dok", dtype: float64-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDOK,
    dtype: onp.AnyFloat64DType,
) -> _DOKArray2D[np.float64]: ...
@overload  # diagonals: <unknown>, format: "lil", dtype: float64-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtLIL,
    dtype: onp.AnyFloat64DType,
) -> lil_array[np.float64]: ...
@overload  # diagonals: <unknown>, format: "dia" | None, dtype: bool-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDIA | None = None,
    dtype: onp.AnyBoolDType,
) -> dia_array[np.bool]: ...
@overload  # diagonals: <unknown>, format: "bsr", dtype: bool-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtBSR,
    dtype: onp.AnyBoolDType,
) -> bsr_array[np.bool]: ...
@overload  # diagonals: <unknown>, format: "coo", dtype: bool-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCOO,
    dtype: onp.AnyBoolDType,
) -> _COOArray2D[np.bool]: ...
@overload  # diagonals: <unknown>, format: "csc", dtype: bool-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSC,
    dtype: onp.AnyBoolDType,
) -> csc_array[np.bool]: ...
@overload  # diagonals: <unknown>, format: "csr", dtype: bool-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSR,
    dtype: onp.AnyBoolDType,
) -> _CSRArray2D[np.bool]: ...
@overload  # diagonals: <unknown>, format: "dok", dtype: bool-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDOK,
    dtype: onp.AnyBoolDType,
) -> _DOKArray2D[np.bool]: ...
@overload  # diagonals: <unknown>, format: "lil", dtype: bool-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtLIL,
    dtype: onp.AnyBoolDType,
) -> lil_array[np.bool]: ...
@overload  # diagonals: <unknown>, format: "dia" | None, dtype: int-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDIA | None = None,
    dtype: onp.AnyIntDType,
) -> dia_array[np.int_]: ...
@overload  # diagonals: <unknown>, format: "bsr", dtype: int-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtBSR,
    dtype: onp.AnyIntDType,
) -> bsr_array[np.int_]: ...
@overload  # diagonals: <unknown>, format: "coo", dtype: int-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCOO,
    dtype: onp.AnyIntDType,
) -> _COOArray2D[np.int_]: ...
@overload  # diagonals: <unknown>, format: "csc", dtype: int-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSC,
    dtype: onp.AnyIntDType,
) -> csc_array[np.int_]: ...
@overload  # diagonals: <unknown>, format: "csr", dtype: int-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSR,
    dtype: onp.AnyIntDType,
) -> _CSRArray2D[np.int_]: ...
@overload  # diagonals: <unknown>, format: "dok", dtype: int-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDOK,
    dtype: onp.AnyIntDType,
) -> _DOKArray2D[np.int_]: ...
@overload  # diagonals: <unknown>, format: "lil", dtype: int-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtLIL,
    dtype: onp.AnyIntDType,
) -> lil_array[np.int_]: ...
@overload  # diagonals: <unknown>, format: "dia" | None, dtype: complex128-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDIA | None = None,
    dtype: onp.AnyComplex128DType,
) -> dia_array[np.complex128]: ...
@overload  # diagonals: <unknown>, format: "bsr", dtype: complex128-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtBSR,
    dtype: onp.AnyComplex128DType,
) -> bsr_array[np.complex128]: ...
@overload  # diagonals: <unknown>, format: "coo", dtype: complex128-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCOO,
    dtype: onp.AnyComplex128DType,
) -> _COOArray2D[np.complex128]: ...
@overload  # diagonals: <unknown>, format: "csc", dtype: complex128-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSC,
    dtype: onp.AnyComplex128DType,
) -> csc_array[np.complex128]: ...
@overload  # diagonals: <unknown>, format: "csr", dtype: complex128-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSR,
    dtype: onp.AnyComplex128DType,
) -> _CSRArray2D[np.complex128]: ...
@overload  # diagonals: <unknown>, format: "dok", dtype: complex128-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDOK,
    dtype: onp.AnyComplex128DType,
) -> _DOKArray2D[np.complex128]: ...
@overload  # diagonals: <unknown>, format: "lil", dtype: complex128-like
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtLIL,
    dtype: onp.AnyComplex128DType,
) -> lil_array[np.complex128]: ...
@overload  # diagonals: <unknown>, format: "dia" | None, dtype: <known>
def diags_array[ScalarT: to_number](
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDIA | None = None,
    dtype: onp.ToDType[ScalarT],
) -> dia_array[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "bsr", dtype: <known>
def diags_array[ScalarT: to_number](
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtBSR,
    dtype: onp.ToDType[ScalarT],
) -> bsr_array[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "coo", dtype: <known>
def diags_array[ScalarT: to_number](
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCOO,
    dtype: onp.ToDType[ScalarT],
) -> _COOArray2D[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "csc", dtype: <known>
def diags_array[ScalarT: to_number](
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSC,
    dtype: onp.ToDType[ScalarT],
) -> csc_array[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "csr", dtype: <known>
def diags_array[ScalarT: to_number](
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSR,
    dtype: onp.ToDType[ScalarT],
) -> _CSRArray2D[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "dok", dtype: <known>
def diags_array[ScalarT: to_number](
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDOK,
    dtype: onp.ToDType[ScalarT],
) -> _DOKArray2D[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "lil", dtype: <known>
def diags_array[ScalarT: to_number](
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtLIL,
    dtype: onp.ToDType[ScalarT],
) -> lil_array[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "dia" | None, dtype: <unknown>
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDIA | None = None,
    dtype: _ToDType | None = None,
) -> dia_array: ...
@overload  # diagonals: <unknown>, format: "bsr", dtype: <unknown>
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtBSR,
    dtype: _ToDType | None = None,
) -> bsr_array: ...
@overload  # diagonals: <unknown>, format: "coo", dtype: <unknown>
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCOO,
    dtype: _ToDType | None = None,
) -> _COOArray2D[Any]: ...
@overload  # diagonals: <unknown>, format: "csc", dtype: <unknown>
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSC,
    dtype: _ToDType | None = None,
) -> csc_array: ...
@overload  # diagonals: <unknown>, format: "csr", dtype: <unknown>
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtCSR,
    dtype: _ToDType | None = None,
) -> _CSRArray2D[Any]: ...
@overload  # diagonals: <unknown>, format: "dok", dtype: <unknown>
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtDOK,
    dtype: _ToDType | None = None,
) -> _DOKArray2D[Any]: ...
@overload  # diagonals: <unknown>, format: "lil", dtype: <unknown>
def diags_array(
    diagonals: _ToComplex1D2D,
    /,
    *,
    offsets: _Offsets = 0,
    shape: _ToDiagsShape | None = None,
    format: _FmtLIL,
    dtype: _ToDType | None = None,
) -> lil_array: ...

# NOTE: `diags_array` should be prefered over `diags`
@overload  # diagonals: <known>, format: "dia" | None, dtype: None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    format: _FmtDIA | None = None,
    dtype: None = None,
) -> dia_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "bsr", dtype: None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtBSR,
    dtype: None = None,
) -> bsr_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "coo", dtype: None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCOO,
    dtype: None = None,
) -> coo_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "csc", dtype: None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCSC,
    dtype: None = None,
) -> csc_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "csr", dtype: None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCSR,
    dtype: None = None,
) -> csr_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "dok", dtype: None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtDOK,
    dtype: None = None,
) -> dok_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "lil", dtype: None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToDiagonals[ScalarT],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtLIL,
    dtype: None = None,
) -> lil_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "dia" | None, dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToArray1D2D[to_number],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    format: _FmtDIA | None = None,
    *,
    dtype: onp.ToDType[ScalarT],
) -> dia_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "bsr", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToArray1D2D[to_number],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtBSR,
    dtype: onp.ToDType[ScalarT],
) -> bsr_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "coo", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToArray1D2D[to_number],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCOO,
    dtype: onp.ToDType[ScalarT],
) -> coo_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "csr", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToArray1D2D[to_number],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCSR,
    dtype: onp.ToDType[ScalarT],
) -> csr_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "csc", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToArray1D2D[to_number],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCSC,
    dtype: onp.ToDType[ScalarT],
) -> csc_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "dok", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToArray1D2D[to_number],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtDOK,
    dtype: onp.ToDType[ScalarT],
) -> dok_matrix[ScalarT]: ...
@overload  # diagonals: <known>, format: "lil", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags[ScalarT: to_number](
    diagonals: _ToArray1D2D[to_number],
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtLIL,
    dtype: onp.ToDType[ScalarT],
) -> lil_matrix[ScalarT]: ...
@overload  # diagonals: <unknown>, format: "dia" | None, dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags(
    diagonals: _ToComplex1D2D,
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    format: _FmtDIA | None = None,
    dtype: _ToDType | None = None,
) -> dia_matrix: ...
@overload  # diagonals: <unknown>, format: "bsr", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags(
    diagonals: _ToComplex1D2D,
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtBSR,
    dtype: _ToDType | None = None,
) -> bsr_matrix: ...
@overload  # diagonals: <unknown>, format: "coo", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags(
    diagonals: _ToComplex1D2D,
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCOO,
    dtype: _ToDType | None = None,
) -> coo_matrix: ...
@overload  # diagonals: <unknown>, format: "csr", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags(
    diagonals: _ToComplex1D2D,
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCSR,
    dtype: _ToDType | None = None,
) -> csr_matrix: ...
@overload  # diagonals: <unknown>, format: "csc", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags(
    diagonals: _ToComplex1D2D,
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtCSC,
    dtype: _ToDType | None = None,
) -> csc_matrix: ...
@overload  # diagonals: <unknown>, format: "dok", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags(
    diagonals: _ToComplex1D2D,
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtDOK,
    dtype: _ToDType | None = None,
) -> dok_matrix: ...
@overload  # diagonals: <unknown>, format: "lil", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def diags(
    diagonals: _ToComplex1D2D,
    offsets: _Offsets = 0,
    shape: tuple[int, int] | None = None,
    *,
    format: _FmtLIL,
    dtype: _ToDType | None = None,
) -> lil_matrix: ...

# NOTE: `diags_array` should be prefered over `spdiags`
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: onp.ToJustInt, n: onp.ToJustInt, format: _FmtDIA | None = None
) -> dia_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: onp.ToJustInt, n: onp.ToJustInt, format: _FmtBSR
) -> bsr_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: onp.ToJustInt, n: onp.ToJustInt, format: _FmtCOO
) -> coo_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: onp.ToJustInt, n: onp.ToJustInt, format: _FmtCSC
) -> csc_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: onp.ToJustInt, n: onp.ToJustInt, format: _FmtCSR
) -> csr_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: onp.ToJustInt, n: onp.ToJustInt, format: _FmtDOK
) -> dok_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: onp.ToJustInt, n: onp.ToJustInt, format: _FmtLIL
) -> lil_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: tuple[int, int] | None = None, n: None = None, format: _FmtDIA | None = None
) -> dia_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: tuple[int, int] | None = None, n: None = None, *, format: _FmtBSR
) -> bsr_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: tuple[int, int] | None = None, n: None = None, *, format: _FmtCOO
) -> coo_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: tuple[int, int] | None = None, n: None = None, *, format: _FmtCSC
) -> csc_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: tuple[int, int] | None = None, n: None = None, *, format: _FmtCSR
) -> csr_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: tuple[int, int] | None = None, n: None = None, *, format: _FmtDOK
) -> dok_matrix[ScalarT]: ...
@overload
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `diags_array` instead.")
def spdiags[ScalarT: to_number](
    data: _ToArray1D2D[ScalarT], diags: _Offsets, m: tuple[int, int] | None = None, n: None = None, *, format: _FmtLIL
) -> lil_matrix[ScalarT]: ...

###
@overload  # dtype: float64-like (default), format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyFloat64DType = "d", format: _FmtDIA | None = None) -> dia_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyFloat64DType = "d", *, format: _FmtBSR) -> bsr_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyFloat64DType = "d", *, format: _FmtCOO) -> coo_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyFloat64DType = "d", *, format: _FmtCSC) -> csc_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyFloat64DType = "d", *, format: _FmtCSR) -> csr_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyFloat64DType = "d", *, format: _FmtDOK) -> dok_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyFloat64DType = "d", *, format: _FmtLIL) -> lil_matrix[np.float64]: ...
@overload  # dtype: bool-like, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyBoolDType, format: _FmtDIA | None = None) -> dia_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyBoolDType, format: _FmtBSR) -> bsr_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyBoolDType, format: _FmtCOO) -> coo_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyBoolDType, format: _FmtCSC) -> csc_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyBoolDType, format: _FmtCSR) -> csr_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyBoolDType, format: _FmtDOK) -> dok_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyBoolDType, format: _FmtLIL) -> lil_matrix[np.bool]: ...
@overload  # dtype: int-like, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyIntDType, format: _FmtDIA | None = None) -> dia_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyIntDType, format: _FmtBSR) -> bsr_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyIntDType, format: _FmtCOO) -> coo_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyIntDType, format: _FmtCSC) -> csc_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyIntDType, format: _FmtCSR) -> csr_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyIntDType, format: _FmtDOK) -> dok_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyIntDType, format: _FmtLIL) -> lil_matrix[np.int_]: ...
@overload  # dtype: complex128-like, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyComplex128DType, format: _FmtDIA | None = None) -> dia_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyComplex128DType, format: _FmtBSR) -> bsr_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyComplex128DType, format: _FmtCOO) -> coo_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyComplex128DType, format: _FmtCSC) -> csc_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyComplex128DType, format: _FmtCSR) -> csr_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyComplex128DType, format: _FmtDOK) -> dok_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: onp.AnyComplex128DType, format: _FmtLIL) -> lil_matrix[np.complex128]: ...
@overload  # dtype: <known>, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity[ScalarT: to_number](
    n: onp.ToJustInt, dtype: onp.ToDType[ScalarT], format: _FmtDIA | None = None
) -> dia_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity[ScalarT: to_number](n: onp.ToJustInt, dtype: onp.ToDType[ScalarT], format: _FmtBSR) -> bsr_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity[ScalarT: to_number](n: onp.ToJustInt, dtype: onp.ToDType[ScalarT], format: _FmtCOO) -> coo_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity[ScalarT: to_number](n: onp.ToJustInt, dtype: onp.ToDType[ScalarT], format: _FmtCSC) -> csc_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity[ScalarT: to_number](n: onp.ToJustInt, dtype: onp.ToDType[ScalarT], format: _FmtCSR) -> csr_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity[ScalarT: to_number](n: onp.ToJustInt, dtype: onp.ToDType[ScalarT], format: _FmtDOK) -> dok_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity[ScalarT: to_number](n: onp.ToJustInt, dtype: onp.ToDType[ScalarT], format: _FmtLIL) -> lil_matrix[ScalarT]: ...
@overload  # dtype: <unknown>, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: _ToDType, format: _FmtDIA | None = None) -> dia_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: _ToDType, format: _FmtBSR) -> bsr_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: _ToDType, format: _FmtCOO) -> coo_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: _ToDType, format: _FmtCSC) -> csc_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: _ToDType, format: _FmtCSR) -> csr_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: _ToDType, format: _FmtDOK) -> dok_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def identity(n: onp.ToJustInt, dtype: _ToDType, format: _FmtLIL) -> lil_matrix[Any]: ...

#
@overload  # dtype: float64-like (default), format: "dia" | None
def eye_array(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    *,
    k: onp.ToJustInt = 0,
    dtype: onp.AnyFloat64DType = ...,
    format: _FmtDIA | None = None,
) -> dia_array[np.float64]: ...
@overload  # dtype: float64-like (default), format: "bsr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., format: _FmtBSR
) -> bsr_array[np.float64]: ...
@overload  # dtype: float64-like (default), format: "coo"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., format: _FmtCOO
) -> _COOArray2D[np.float64]: ...
@overload  # dtype: float64-like (default), format: "csc"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., format: _FmtCSC
) -> csc_array[np.float64]: ...
@overload  # dtype: float64-like (default), format: "csr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., format: _FmtCSR
) -> _CSRArray2D[np.float64]: ...
@overload  # dtype: float64-like (default), format: "dok"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., format: _FmtDOK
) -> _DOKArray2D[np.float64]: ...
@overload  # dtype: float64-like (default), format: "lil"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., format: _FmtLIL
) -> lil_array[np.float64]: ...
@overload  # dtype: bool-like, format: "dia" | None
def eye_array(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    *,
    k: onp.ToJustInt = 0,
    dtype: onp.AnyBoolDType,
    format: _FmtDIA | None = None,
) -> dia_array[np.bool]: ...
@overload  # dtype: bool-like, format: "bsr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyBoolDType, format: _FmtBSR
) -> bsr_array[np.bool]: ...
@overload  # dtype: bool-like, format: "coo"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyBoolDType, format: _FmtCOO
) -> _COOArray2D[np.bool]: ...
@overload  # dtype: bool-like, format: "csc"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyBoolDType, format: _FmtCSC
) -> csc_array[np.bool]: ...
@overload  # dtype: bool-like, format: "csr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyBoolDType, format: _FmtCSR
) -> _CSRArray2D[np.bool]: ...
@overload  # dtype: bool-like, format: "dok"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyBoolDType, format: _FmtDOK
) -> _DOKArray2D[np.bool]: ...
@overload  # dtype: bool-like, format: "lil"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyBoolDType, format: _FmtLIL
) -> lil_array[np.bool]: ...
@overload  # dtype: int-like, format: "dia" | None
def eye_array(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    *,
    k: onp.ToJustInt = 0,
    dtype: onp.AnyIntDType,
    format: _FmtDIA | None = None,
) -> dia_array[np.int_]: ...
@overload  # dtype: int-like, format: "bsr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyIntDType, format: _FmtBSR
) -> bsr_array[np.int_]: ...
@overload  # dtype: int-like, format: "coo"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyIntDType, format: _FmtCOO
) -> _COOArray2D[np.int_]: ...
@overload  # dtype: int-like, format: "csc"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyIntDType, format: _FmtCSC
) -> csc_array[np.int_]: ...
@overload  # dtype: int-like, format: "csr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyIntDType, format: _FmtCSR
) -> _CSRArray2D[np.int_]: ...
@overload  # dtype: int-like, format: "dok"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyIntDType, format: _FmtDOK
) -> _DOKArray2D[np.int_]: ...
@overload  # dtype: int-like, format: "lil"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyIntDType, format: _FmtLIL
) -> lil_array[np.int_]: ...
@overload  # dtype: complex128-like, format: "dia" | None
def eye_array(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    *,
    k: onp.ToJustInt = 0,
    dtype: onp.AnyComplex128DType,
    format: _FmtDIA | None = None,
) -> dia_array[np.complex128]: ...
@overload  # dtype: complex128-like, format: "bsr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyComplex128DType, format: _FmtBSR
) -> bsr_array[np.complex128]: ...
@overload  # dtype: complex128-like, format: "coo"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyComplex128DType, format: _FmtCOO
) -> _COOArray2D[np.complex128]: ...
@overload  # dtype: complex128-like, format: "csc"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyComplex128DType, format: _FmtCSC
) -> csc_array[np.complex128]: ...
@overload  # dtype: complex128-like, format: "csr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyComplex128DType, format: _FmtCSR
) -> _CSRArray2D[np.complex128]: ...
@overload  # dtype: complex128-like, format: "dok"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyComplex128DType, format: _FmtDOK
) -> _DOKArray2D[np.complex128]: ...
@overload  # dtype: complex128-like, format: "lil"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.AnyComplex128DType, format: _FmtLIL
) -> lil_array[np.complex128]: ...
@overload  # dtype: <known>, format: "dia" | None
def eye_array[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    *,
    k: onp.ToJustInt = 0,
    dtype: onp.ToDType[ScalarT],
    format: _FmtDIA | None = None,
) -> dia_array[ScalarT]: ...
@overload  # dtype: <known>, format: "bsr"
def eye_array[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.ToDType[ScalarT], format: _FmtBSR
) -> bsr_array[ScalarT]: ...
@overload  # dtype: <known>, format: "coo"
def eye_array[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.ToDType[ScalarT], format: _FmtCOO
) -> _COOArray2D[ScalarT]: ...
@overload  # dtype: <known>, format: "csc"
def eye_array[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.ToDType[ScalarT], format: _FmtCSC
) -> csc_array[ScalarT]: ...
@overload  # dtype: <known>, format: "csr"
def eye_array[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.ToDType[ScalarT], format: _FmtCSR
) -> _CSRArray2D[ScalarT]: ...
@overload  # dtype: <known>, format: "dok"
def eye_array[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.ToDType[ScalarT], format: _FmtDOK
) -> _DOKArray2D[ScalarT]: ...
@overload  # dtype: <known>, format: "lil"
def eye_array[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: onp.ToDType[ScalarT], format: _FmtLIL
) -> lil_array[ScalarT]: ...
@overload  # dtype: <unknown>, format: "dia" | None
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: _ToDType, format: _FmtDIA | None = None
) -> dia_array[Any]: ...
@overload  # dtype: <unknown>, format: "bsr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: _ToDType, format: _FmtBSR
) -> bsr_array[Any]: ...
@overload  # dtype: <unknown>, format: "coo"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: _ToDType, format: _FmtCOO
) -> _COOArray2D[Any]: ...
@overload  # dtype: <unknown>, format: "csc"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: _ToDType, format: _FmtCSC
) -> csc_array[Any]: ...
@overload  # dtype: <unknown>, format: "csr"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: _ToDType, format: _FmtCSR
) -> _CSRArray2D[Any]: ...
@overload  # dtype: <unknown>, format: "dok"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: _ToDType, format: _FmtDOK
) -> _DOKArray2D[Any]: ...
@overload  # dtype: <unknown>, format: "lil"
def eye_array(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, *, k: onp.ToJustInt = 0, dtype: _ToDType, format: _FmtLIL
) -> lil_array[Any]: ...

# NOTE: `eye_array` should be prefered over `eye`
@overload  # dtype: float64-like (default), format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    k: onp.ToJustInt = 0,
    dtype: onp.AnyFloat64DType = ...,
    format: _FmtDIA | None = None,
) -> dia_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., *, format: _FmtBSR
) -> bsr_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., *, format: _FmtCOO
) -> coo_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., *, format: _FmtCSC
) -> csc_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., *, format: _FmtCSR
) -> csr_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., *, format: _FmtDOK
) -> dok_matrix[np.float64]: ...
@overload  # dtype: float64-like (default), format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, dtype: onp.AnyFloat64DType = ..., *, format: _FmtLIL
) -> lil_matrix[np.float64]: ...
@overload  # dtype: bool-like, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    k: onp.ToJustInt = 0,
    *,
    dtype: onp.AnyBoolDType,
    format: _FmtDIA | None = None,
) -> dia_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyBoolDType, format: _FmtBSR
) -> bsr_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyBoolDType, format: _FmtCOO
) -> coo_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyBoolDType, format: _FmtCSC
) -> csc_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyBoolDType, format: _FmtCSR
) -> csr_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyBoolDType, format: _FmtDOK
) -> dok_matrix[np.bool]: ...
@overload  # dtype: bool-like, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyBoolDType, format: _FmtLIL
) -> lil_matrix[np.bool]: ...
@overload  # dtype: int-like, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    k: onp.ToJustInt = 0,
    *,
    dtype: onp.AnyIntDType,
    format: _FmtDIA | None = None,
) -> dia_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyIntDType, format: _FmtBSR
) -> bsr_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyIntDType, format: _FmtCOO
) -> coo_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyIntDType, format: _FmtCSC
) -> csc_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyIntDType, format: _FmtCSR
) -> csr_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyIntDType, format: _FmtDOK
) -> dok_matrix[np.int_]: ...
@overload  # dtype: int-like, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyIntDType, format: _FmtLIL
) -> lil_matrix[np.int_]: ...
@overload  # dtype: complex128-like, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    k: onp.ToJustInt = 0,
    *,
    dtype: onp.AnyComplex128DType,
    format: _FmtDIA | None = None,
) -> dia_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyComplex128DType, format: _FmtBSR
) -> bsr_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyComplex128DType, format: _FmtCOO
) -> coo_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyComplex128DType, format: _FmtCSC
) -> csc_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyComplex128DType, format: _FmtCSR
) -> csr_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyComplex128DType, format: _FmtDOK
) -> dok_matrix[np.complex128]: ...
@overload  # dtype: complex128-like, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.AnyComplex128DType, format: _FmtLIL
) -> lil_matrix[np.complex128]: ...
@overload  # dtype: <known>, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt | None = None,
    k: onp.ToJustInt = 0,
    *,
    dtype: onp.ToDType[ScalarT],
    format: _FmtDIA | None = None,
) -> dia_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.ToDType[ScalarT], format: _FmtBSR
) -> bsr_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.ToDType[ScalarT], format: _FmtCOO
) -> coo_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.ToDType[ScalarT], format: _FmtCSC
) -> csc_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.ToDType[ScalarT], format: _FmtCSR
) -> csr_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.ToDType[ScalarT], format: _FmtDOK
) -> dok_matrix[ScalarT]: ...
@overload  # dtype: <known>, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye[ScalarT: to_number](
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: onp.ToDType[ScalarT], format: _FmtLIL
) -> lil_matrix[ScalarT]: ...
@overload  # dtype: <unknown>, format: "dia" | None
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: _ToDType, format: _FmtDIA | None = None
) -> dia_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "bsr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: _ToDType, format: _FmtBSR
) -> bsr_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "coo"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: _ToDType, format: _FmtCOO
) -> coo_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "csc"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: _ToDType, format: _FmtCSC
) -> csc_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "csr"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: _ToDType, format: _FmtCSR
) -> csr_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "dok"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: _ToDType, format: _FmtDOK
) -> dok_matrix[Any]: ...
@overload  # dtype: <unknown>, format: "lil"
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `eye_array` instead.")
def eye(
    m: onp.ToJustInt, n: onp.ToJustInt | None = None, k: onp.ToJustInt = 0, *, dtype: _ToDType, format: _FmtLIL
) -> lil_matrix[Any]: ...

#
@overload  # A: spmatrix or 2d array-like, B: spmatrix, format: None (default)
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: None = None) -> bsr_matrix[ST] | coo_matrix[ST]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "bsr"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: _FmtBSR) -> bsr_matrix[ST]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "coo"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: _FmtCOO) -> coo_matrix[ST]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "csc"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: _FmtCSC) -> csc_matrix[ST]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "csr"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: _FmtCSR) -> csr_matrix[ST]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "dia"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: _FmtDIA) -> dia_matrix[ST]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "dok"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: _FmtDOK) -> dok_matrix[ST]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "lil"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kron[ST: to_number](A: _ToSpMatrix[ST], B: _ToSpMatrix[ST], format: _FmtLIL) -> lil_matrix[ST]: ...
@overload  # 1d, format: "coo" (default)
def kron[ST: to_number, ShapeT: tuple[int]](
    A: sparray[ST, ShapeT], B: _ToSparse1D[ST], format: _FmtCOO | None = None
) -> coo_array[ST, ShapeT]: ...
@overload  # 1d, format: "csr"
def kron[ST: to_number, ShapeT: tuple[int]](
    A: sparray[ST, ShapeT], B: _ToSparse1D[ST], format: _FmtCSR
) -> csr_array[ST, ShapeT]: ...
@overload  # 1d, format: "dok"
def kron[ST: to_number, ShapeT: tuple[int]](
    A: sparray[ST, ShapeT], B: _ToSparse1D[ST], format: _FmtDOK
) -> dok_array[ST, ShapeT]: ...
@overload  # >2d, format: "coo" (default)
def kron[ST: to_number, ShapeT: tuple[int, int, int, *tuple[int, ...]]](
    A: sparray[ST, ShapeT], B: sparray[ST, ShapeT], format: _FmtCOO | None = None
) -> coo_array[ST, ShapeT]: ...
@overload  # A: sparray, B: sparse, format: None (default)
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: None = None) -> bsr_array[ST] | _COOArray2D[ST]: ...
@overload  # A: sparray, B: sparse, format: "bsr"
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: _FmtBSR) -> bsr_array[ST]: ...
@overload  # A: sparray, B: sparse, format: "coo"
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: _FmtCOO) -> _COOArray2D[ST]: ...
@overload  # A: sparray, B: sparse, format: "csc"
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: _FmtCSC) -> csc_array[ST]: ...
@overload  # A: sparray, B: sparse, format: "csr"
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: _FmtCSR) -> _CSRArray2D[ST]: ...
@overload  # A: sparray, B: sparse, format: "dia"
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: _FmtDIA) -> dia_array[ST]: ...
@overload  # A: sparray, B: sparse, format: "dok"
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: _FmtDOK) -> _DOKArray2D[ST]: ...
@overload  # A: sparray, B: sparse, format: "lil"
def kron[ST: to_number](A: _SpArray2D[ST], B: _ToSparse1D2D[ST], format: _FmtLIL) -> lil_array[ST]: ...
@overload  # A: sparse, B: sparray, format: None (default)
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: None = None) -> bsr_array[ST] | _COOArray2D[ST]: ...
@overload  # A: sparse, B: sparray, format: "bsr"
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: _FmtBSR) -> bsr_array[ST]: ...
@overload  # A: sparray, B: sparse, format: "coo"
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: _FmtCOO) -> _COOArray2D[ST]: ...
@overload  # A: sparray, B: sparse, format: "csc"
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: _FmtCSC) -> csc_array[ST]: ...
@overload  # A: sparray, B: sparse, format: "csr"
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: _FmtCSR) -> _CSRArray2D[ST]: ...
@overload  # A: sparray, B: sparse, format: "dia"
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: _FmtDIA) -> dia_array[ST]: ...
@overload  # A: sparray, B: sparse, format: "dok"
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: _FmtDOK) -> _DOKArray2D[ST]: ...
@overload  # A: sparray, B: sparse, format: "lil"
def kron[ST: to_number](A: _ToSparse1D2D[ST], B: _SpArray2D[ST], format: _FmtLIL) -> lil_array[ST]: ...
@overload  # A: sparse or array-like, B: array-like  (fallback)
def kron(A: _spbase | _ToDense, B: _ToDense, format: _Format | None = None) -> Any: ...
@overload  # A: array-like, B: sparse  (fallback)
def kron(A: _ToDense, B: _spbase, format: _Format | None = None) -> Any: ...

#
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "csr" | None
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kronsum[ScalarT: to_number](
    A: _ToSpMatrix[ScalarT], B: _ToSpMatrix[ScalarT], format: _FmtCSR | None = None
) -> csr_matrix[ScalarT]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "bsr"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kronsum[ScalarT: to_number](A: _ToSpMatrix[ScalarT], B: _ToSpMatrix[ScalarT], format: _FmtBSR) -> bsr_matrix[ScalarT]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "coo"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kronsum[ScalarT: to_number](A: _ToSpMatrix[ScalarT], B: _ToSpMatrix[ScalarT], format: _FmtCOO) -> coo_matrix[ScalarT]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "csc"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kronsum[ScalarT: to_number](A: _ToSpMatrix[ScalarT], B: _ToSpMatrix[ScalarT], format: _FmtCSC) -> csc_matrix[ScalarT]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "dia"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kronsum[ScalarT: to_number](A: _ToSpMatrix[ScalarT], B: _ToSpMatrix[ScalarT], format: _FmtDIA) -> dia_matrix[ScalarT]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "dok"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kronsum[ScalarT: to_number](A: _ToSpMatrix[ScalarT], B: _ToSpMatrix[ScalarT], format: _FmtDOK) -> dok_matrix[ScalarT]: ...
@overload  # A: spmatrix or 2d array-like, B: spmatrix or 2d array-like, format: "lil"
@deprecated("Returning a sparse matrix is deprecated. Use a sparse array as input instead.")
def kronsum[ScalarT: to_number](A: _ToSpMatrix[ScalarT], B: _ToSpMatrix[ScalarT], format: _FmtLIL) -> lil_matrix[ScalarT]: ...
@overload  # A: sparray, B: sparse, format: "csr" | None
def kronsum[ScalarT: to_number](
    A: _SpArray2D[ScalarT], B: _ToSparse2D[ScalarT], format: _FmtCSR | None = None
) -> _CSRArray2D[ScalarT]: ...
@overload  # A: sparray, B: sparse, format: "bsr"
def kronsum[ScalarT: to_number](A: _SpArray2D[ScalarT], B: _ToSparse2D[ScalarT], format: _FmtBSR) -> bsr_array[ScalarT]: ...
@overload  # A: sparray, B: sparse, format: "coo"
def kronsum[ScalarT: to_number](A: _SpArray2D[ScalarT], B: _ToSparse2D[ScalarT], format: _FmtCOO) -> _COOArray2D[ScalarT]: ...
@overload  # A: sparray, B: sparse, format: "csc"
def kronsum[ScalarT: to_number](A: _SpArray2D[ScalarT], B: _ToSparse2D[ScalarT], format: _FmtCSC) -> csc_array[ScalarT]: ...
@overload  # A: sparray, B: sparse, format: "dia"
def kronsum[ScalarT: to_number](A: _SpArray2D[ScalarT], B: _ToSparse2D[ScalarT], format: _FmtDIA) -> dia_array[ScalarT]: ...
@overload  # A: sparray, B: sparse, format: "dok"
def kronsum[ScalarT: to_number](A: _SpArray2D[ScalarT], B: _ToSparse2D[ScalarT], format: _FmtDOK) -> _DOKArray2D[ScalarT]: ...
@overload  # A: sparray, B: sparse, format: "lil"
def kronsum[ScalarT: to_number](A: _SpArray2D[ScalarT], B: _ToSparse2D[ScalarT], format: _FmtLIL) -> lil_array[ScalarT]: ...
@overload  # A: sparse, B: sparray, format: "csr" | None
def kronsum[ScalarT: to_number](
    A: _ToSparse2D[ScalarT], B: _SpArray2D[ScalarT], format: _FmtCSR | None = None
) -> _CSRArray2D[ScalarT]: ...
@overload  # A: sparse, B: sparray, format: "bsr"
def kronsum[ScalarT: to_number](A: _ToSparse2D[ScalarT], B: _SpArray2D[ScalarT], format: _FmtBSR) -> bsr_array[ScalarT]: ...
@overload  # A: sparse, B: sparray, format: "coo"
def kronsum[ScalarT: to_number](A: _ToSparse2D[ScalarT], B: _SpArray2D[ScalarT], format: _FmtCOO) -> _COOArray2D[ScalarT]: ...
@overload  # A: sparse, B: sparray, format: "csc"
def kronsum[ScalarT: to_number](A: _ToSparse2D[ScalarT], B: _SpArray2D[ScalarT], format: _FmtCSC) -> csc_array[ScalarT]: ...
@overload  # A: sparse, B: sparray, format: "dia"
def kronsum[ScalarT: to_number](A: _ToSparse2D[ScalarT], B: _SpArray2D[ScalarT], format: _FmtDIA) -> dia_array[ScalarT]: ...
@overload  # A: sparse, B: sparray, format: "dok"
def kronsum[ScalarT: to_number](A: _ToSparse2D[ScalarT], B: _SpArray2D[ScalarT], format: _FmtDOK) -> _DOKArray2D[ScalarT]: ...
@overload  # A: sparse, B: sparray, format: "lil"
def kronsum[ScalarT: to_number](A: _ToSparse2D[ScalarT], B: _SpArray2D[ScalarT], format: _FmtLIL) -> lil_array[ScalarT]: ...
@overload  # A: sparse or 2d array-like, B: 2d array-like  (fallback)
def kronsum(A: _spbase[Any, tuple[int, int]] | onp.ToComplex2D, B: onp.ToComplex2D, format: _Format | None = None) -> Any: ...
@overload  # A: 2d array-like, B: sparse  (fallback)
def kronsum(A: onp.ToComplex2D, B: _spbase[Any, tuple[int, int]], format: _Format | None = None) -> Any: ...

# NOTE: keep in sync with `vstack`
# NOTE: the bound of `T` stops mypy from joining blocks of different formats to `_spbase`
@overload  # type: ignore[performance-limit]  # sparray, format: <default>, dtype: <default>
def hstack[T: sparray | spmatrix](blocks: Seq[_CanStack[T]], format: None = None, dtype: None = None) -> T: ...
@overload  # sparray, format: "bsr", dtype: <default>
def hstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtBSR, dtype: None = None) -> bsr_array[ScalarT]: ...
@overload  # sparray, format: "coo", dtype: <default>
def hstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtCOO, dtype: None = None) -> _COOArray2D[ScalarT]: ...
@overload  # sparray, format: "csc", dtype: <default>
def hstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtCSC, dtype: None = None) -> csc_array[ScalarT]: ...
@overload  # sparray, format: "csr", dtype: <default>
def hstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtCSR, dtype: None = None) -> _CSRArray2D[ScalarT]: ...
@overload  # sparray, format: "dia", dtype: <default>
def hstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtDIA, dtype: None = None) -> dia_array[ScalarT]: ...
@overload  # sparray, format: "dok", dtype: <default>
def hstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtDOK, dtype: None = None) -> _DOKArray2D[ScalarT]: ...
@overload  # sparray, format: "lil", dtype: <default>
def hstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtLIL, dtype: None = None) -> lil_array[ScalarT]: ...
@overload  # sparray, format: <default>, dtype: float64-like
def hstack[T: sparray | spmatrix](
    blocks: Seq[_CanStackAs[np.float64, T]], format: None = None, *, dtype: onp.AnyFloat64DType
) -> T: ...
@overload  # sparray, format: "bsr", dtype: float64-like
def hstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyFloat64DType) -> bsr_array[np.float64]: ...
@overload  # sparray, format: "coo", dtype: float64-like
def hstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyFloat64DType) -> _COOArray2D[np.float64]: ...
@overload  # sparray, format: "csc", dtype: float64-like
def hstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyFloat64DType) -> csc_array[np.float64]: ...
@overload  # sparray, format: "csr", dtype: float64-like
def hstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyFloat64DType) -> _CSRArray2D[np.float64]: ...
@overload  # sparray, format: "dia", dtype: float64-like
def hstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyFloat64DType) -> dia_array[np.float64]: ...
@overload  # sparray, format: "dok", dtype: float64-like
def hstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyFloat64DType) -> _DOKArray2D[np.float64]: ...
@overload  # sparray, format: "lil", dtype: float64-like
def hstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyFloat64DType) -> lil_array[np.float64]: ...
@overload  # sparray, format: <default>, dtype: bool-like
def hstack[T: sparray | spmatrix](blocks: Seq[_CanStackAs[np.bool, T]], format: None = None, *, dtype: onp.AnyBoolDType) -> T: ...
@overload  # sparray, format: "bsr", dtype: bool-like
def hstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyBoolDType) -> bsr_array[np.bool]: ...
@overload  # sparray, format: "coo", dtype: bool-like
def hstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyBoolDType) -> _COOArray2D[np.bool]: ...
@overload  # sparray, format: "csc", dtype: bool-like
def hstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyBoolDType) -> csc_array[np.bool]: ...
@overload  # sparray, format: "csr", dtype: bool-like
def hstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyBoolDType) -> _CSRArray2D[np.bool]: ...
@overload  # sparray, format: "dia", dtype: bool-like
def hstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyBoolDType) -> dia_array[np.bool]: ...
@overload  # sparray, format: "dok", dtype: bool-like
def hstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyBoolDType) -> _DOKArray2D[np.bool]: ...
@overload  # sparray, format: "lil", dtype: bool-like
def hstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyBoolDType) -> lil_array[np.bool]: ...
@overload  # sparray, format: <default>, dtype: int-like
def hstack[T: sparray | spmatrix](blocks: Seq[_CanStackAs[np.int_, T]], format: None = None, *, dtype: onp.AnyIntDType) -> T: ...
@overload  # sparray, format: "bsr", dtype: int-like
def hstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyIntDType) -> bsr_array[np.int_]: ...
@overload  # sparray, format: "coo", dtype: int-like
def hstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyIntDType) -> _COOArray2D[np.int_]: ...
@overload  # sparray, format: "csc", dtype: int-like
def hstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyIntDType) -> csc_array[np.int_]: ...
@overload  # sparray, format: "csr", dtype: int-like
def hstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyIntDType) -> _CSRArray2D[np.int_]: ...
@overload  # sparray, format: "dia", dtype: int-like
def hstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyIntDType) -> dia_array[np.int_]: ...
@overload  # sparray, format: "dok", dtype: int-like
def hstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyIntDType) -> _DOKArray2D[np.int_]: ...
@overload  # sparray, format: "lil", dtype: int-like
def hstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyIntDType) -> lil_array[np.int_]: ...
@overload  # sparray, format: <default>, dtype: complex128-like
def hstack[T: sparray | spmatrix](
    blocks: Seq[_CanStackAs[np.complex128, T]], format: None = None, *, dtype: onp.AnyComplex128DType
) -> T: ...
@overload  # sparray, format: "bsr", dtype: complex128-like
def hstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyComplex128DType) -> bsr_array[np.complex128]: ...
@overload  # sparray, format: "coo", dtype: complex128-like
def hstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyComplex128DType) -> _COOArray2D[np.complex128]: ...
@overload  # sparray, format: "csc", dtype: complex128-like
def hstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyComplex128DType) -> csc_array[np.complex128]: ...
@overload  # sparray, format: "csr", dtype: complex128-like
def hstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyComplex128DType) -> _CSRArray2D[np.complex128]: ...
@overload  # sparray, format: "dia", dtype: complex128-like
def hstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyComplex128DType) -> dia_array[np.complex128]: ...
@overload  # sparray, format: "dok", dtype: complex128-like
def hstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyComplex128DType) -> _DOKArray2D[np.complex128]: ...
@overload  # sparray, format: "lil", dtype: complex128-like
def hstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyComplex128DType) -> lil_array[np.complex128]: ...
@overload  # sparray, format: <default>, dtype: <known>
def hstack[ScalarT: to_number, T](
    blocks: Seq[_CanStackAs[ScalarT, T]], format: None = None, *, dtype: onp.ToDType[ScalarT]
) -> T: ...
@overload  # sparray, format: "bsr", dtype: <known>
def hstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtBSR, dtype: onp.ToDType[ScalarT]) -> bsr_array[ScalarT]: ...
@overload  # sparray, format: "coo", dtype: <known>
def hstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtCOO, dtype: onp.ToDType[ScalarT]) -> _COOArray2D[ScalarT]: ...
@overload  # sparray, format: "csc", dtype: <known>
def hstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtCSC, dtype: onp.ToDType[ScalarT]) -> csc_array[ScalarT]: ...
@overload  # sparray, format: "csr", dtype: <known>
def hstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtCSR, dtype: onp.ToDType[ScalarT]) -> _CSRArray2D[ScalarT]: ...
@overload  # sparray, format: "dia", dtype: <known>
def hstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtDIA, dtype: onp.ToDType[ScalarT]) -> dia_array[ScalarT]: ...
@overload  # sparray, format: "dok", dtype: <known>
def hstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtDOK, dtype: onp.ToDType[ScalarT]) -> _DOKArray2D[ScalarT]: ...
@overload  # sparray, format: "lil", dtype: <known>
def hstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtLIL, dtype: onp.ToDType[ScalarT]) -> lil_array[ScalarT]: ...
@overload  # sparray, format: <default>, dtype: <unknown>
def hstack[T: sparray | spmatrix](blocks: Seq[_CanStackAs[Any, T]], format: None = None, *, dtype: _ToDType) -> T: ...
@overload  # sparray, format: "bsr", dtype: <unknown>
def hstack(blocks: Seq[sparray], format: _FmtBSR, dtype: _ToDType) -> bsr_array: ...
@overload  # sparray, format: "coo", dtype: <unknown>
def hstack(blocks: Seq[sparray], format: _FmtCOO, dtype: _ToDType) -> _COOArray2D[Any]: ...
@overload  # sparray, format: "csc", dtype: <unknown>
def hstack(blocks: Seq[sparray], format: _FmtCSC, dtype: _ToDType) -> csc_array: ...
@overload  # sparray, format: "csr", dtype: <unknown>
def hstack(blocks: Seq[sparray], format: _FmtCSR, dtype: _ToDType) -> _CSRArray2D[Any]: ...
@overload  # sparray, format: "dia", dtype: <unknown>
def hstack(blocks: Seq[sparray], format: _FmtDIA, dtype: _ToDType) -> dia_array: ...
@overload  # sparray, format: "dok", dtype: <unknown>
def hstack(blocks: Seq[sparray], format: _FmtDOK, dtype: _ToDType) -> _DOKArray2D[Any]: ...
@overload  # sparray, format: "lil", dtype: <unknown>
def hstack(blocks: Seq[sparray], format: _FmtLIL, dtype: _ToDType) -> lil_array: ...
@overload
def hstack(
    blocks: Seq[_spbase | spmatrix | onp.ToComplex1D | onp.ToComplex2D | None],
    format: _Format | None = None,
    dtype: _ToDType | None = None,
) -> Any: ...

# NOTE: keep in sync with `hstack`
# NOTE: the bound of `T` stops mypy from joining blocks of different formats to `_spbase`
@overload  # type: ignore[performance-limit]  # sparray, format: <default>, dtype: <default>
def vstack[T: sparray | spmatrix](blocks: Seq[_CanStack[T]], format: None = None, dtype: None = None) -> T: ...
@overload  # sparray, format: "bsr", dtype: <default>
def vstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtBSR, dtype: None = None) -> bsr_array[ScalarT]: ...
@overload  # sparray, format: "coo", dtype: <default>
def vstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtCOO, dtype: None = None) -> _COOArray2D[ScalarT]: ...
@overload  # sparray, format: "csc", dtype: <default>
def vstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtCSC, dtype: None = None) -> csc_array[ScalarT]: ...
@overload  # sparray, format: "csr", dtype: <default>
def vstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtCSR, dtype: None = None) -> _CSRArray2D[ScalarT]: ...
@overload  # sparray, format: "dia", dtype: <default>
def vstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtDIA, dtype: None = None) -> dia_array[ScalarT]: ...
@overload  # sparray, format: "dok", dtype: <default>
def vstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtDOK, dtype: None = None) -> _DOKArray2D[ScalarT]: ...
@overload  # sparray, format: "lil", dtype: <default>
def vstack[ScalarT: to_number](blocks: Seq[_SpArray2D[ScalarT]], format: _FmtLIL, dtype: None = None) -> lil_array[ScalarT]: ...
@overload  # sparray, format: <default>, dtype: float64-like
def vstack[T: sparray | spmatrix](
    blocks: Seq[_CanStackAs[np.float64, T]], format: None = None, *, dtype: onp.AnyFloat64DType
) -> T: ...
@overload  # sparray, format: "bsr", dtype: float64-like
def vstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyFloat64DType) -> bsr_array[np.float64]: ...
@overload  # sparray, format: "coo", dtype: float64-like
def vstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyFloat64DType) -> _COOArray2D[np.float64]: ...
@overload  # sparray, format: "csc", dtype: float64-like
def vstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyFloat64DType) -> csc_array[np.float64]: ...
@overload  # sparray, format: "csr", dtype: float64-like
def vstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyFloat64DType) -> _CSRArray2D[np.float64]: ...
@overload  # sparray, format: "dia", dtype: float64-like
def vstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyFloat64DType) -> dia_array[np.float64]: ...
@overload  # sparray, format: "dok", dtype: float64-like
def vstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyFloat64DType) -> _DOKArray2D[np.float64]: ...
@overload  # sparray, format: "lil", dtype: float64-like
def vstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyFloat64DType) -> lil_array[np.float64]: ...
@overload  # sparray, format: <default>, dtype: bool-like
def vstack[T: sparray | spmatrix](blocks: Seq[_CanStackAs[np.bool, T]], format: None = None, *, dtype: onp.AnyBoolDType) -> T: ...
@overload  # sparray, format: "bsr", dtype: bool-like
def vstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyBoolDType) -> bsr_array[np.bool]: ...
@overload  # sparray, format: "coo", dtype: bool-like
def vstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyBoolDType) -> _COOArray2D[np.bool]: ...
@overload  # sparray, format: "csc", dtype: bool-like
def vstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyBoolDType) -> csc_array[np.bool]: ...
@overload  # sparray, format: "csr", dtype: bool-like
def vstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyBoolDType) -> _CSRArray2D[np.bool]: ...
@overload  # sparray, format: "dia", dtype: bool-like
def vstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyBoolDType) -> dia_array[np.bool]: ...
@overload  # sparray, format: "dok", dtype: bool-like
def vstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyBoolDType) -> _DOKArray2D[np.bool]: ...
@overload  # sparray, format: "lil", dtype: bool-like
def vstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyBoolDType) -> lil_array[np.bool]: ...
@overload  # sparray, format: <default>, dtype: int-like
def vstack[T: sparray | spmatrix](blocks: Seq[_CanStackAs[np.int_, T]], format: None = None, *, dtype: onp.AnyIntDType) -> T: ...
@overload  # sparray, format: "bsr", dtype: int-like
def vstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyIntDType) -> bsr_array[np.int_]: ...
@overload  # sparray, format: "coo", dtype: int-like
def vstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyIntDType) -> _COOArray2D[np.int_]: ...
@overload  # sparray, format: "csc", dtype: int-like
def vstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyIntDType) -> csc_array[np.int_]: ...
@overload  # sparray, format: "csr", dtype: int-like
def vstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyIntDType) -> _CSRArray2D[np.int_]: ...
@overload  # sparray, format: "dia", dtype: int-like
def vstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyIntDType) -> dia_array[np.int_]: ...
@overload  # sparray, format: "dok", dtype: int-like
def vstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyIntDType) -> _DOKArray2D[np.int_]: ...
@overload  # sparray, format: "lil", dtype: int-like
def vstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyIntDType) -> lil_array[np.int_]: ...
@overload  # sparray, format: <default>, dtype: complex128-like
def vstack[T: sparray | spmatrix](
    blocks: Seq[_CanStackAs[np.complex128, T]], format: None = None, *, dtype: onp.AnyComplex128DType
) -> T: ...
@overload  # sparray, format: "bsr", dtype: complex128-like
def vstack(blocks: Seq[sparray], format: _FmtBSR, dtype: onp.AnyComplex128DType) -> bsr_array[np.complex128]: ...
@overload  # sparray, format: "coo", dtype: complex128-like
def vstack(blocks: Seq[sparray], format: _FmtCOO, dtype: onp.AnyComplex128DType) -> _COOArray2D[np.complex128]: ...
@overload  # sparray, format: "csc", dtype: complex128-like
def vstack(blocks: Seq[sparray], format: _FmtCSC, dtype: onp.AnyComplex128DType) -> csc_array[np.complex128]: ...
@overload  # sparray, format: "csr", dtype: complex128-like
def vstack(blocks: Seq[sparray], format: _FmtCSR, dtype: onp.AnyComplex128DType) -> _CSRArray2D[np.complex128]: ...
@overload  # sparray, format: "dia", dtype: complex128-like
def vstack(blocks: Seq[sparray], format: _FmtDIA, dtype: onp.AnyComplex128DType) -> dia_array[np.complex128]: ...
@overload  # sparray, format: "dok", dtype: complex128-like
def vstack(blocks: Seq[sparray], format: _FmtDOK, dtype: onp.AnyComplex128DType) -> _DOKArray2D[np.complex128]: ...
@overload  # sparray, format: "lil", dtype: complex128-like
def vstack(blocks: Seq[sparray], format: _FmtLIL, dtype: onp.AnyComplex128DType) -> lil_array[np.complex128]: ...
@overload  # sparray, format: <default>, dtype: <known>
def vstack[ScalarT: to_number, T](
    blocks: Seq[_CanStackAs[ScalarT, T]], format: None = None, *, dtype: onp.ToDType[ScalarT]
) -> T: ...
@overload  # sparray, format: "bsr", dtype: <known>
def vstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtBSR, dtype: onp.ToDType[ScalarT]) -> bsr_array[ScalarT]: ...
@overload  # sparray, format: "coo", dtype: <known>
def vstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtCOO, dtype: onp.ToDType[ScalarT]) -> _COOArray2D[ScalarT]: ...
@overload  # sparray, format: "csc", dtype: <known>
def vstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtCSC, dtype: onp.ToDType[ScalarT]) -> csc_array[ScalarT]: ...
@overload  # sparray, format: "csr", dtype: <known>
def vstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtCSR, dtype: onp.ToDType[ScalarT]) -> _CSRArray2D[ScalarT]: ...
@overload  # sparray, format: "dia", dtype: <known>
def vstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtDIA, dtype: onp.ToDType[ScalarT]) -> dia_array[ScalarT]: ...
@overload  # sparray, format: "dok", dtype: <known>
def vstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtDOK, dtype: onp.ToDType[ScalarT]) -> _DOKArray2D[ScalarT]: ...
@overload  # sparray, format: "lil", dtype: <known>
def vstack[ScalarT: to_number](blocks: Seq[sparray], format: _FmtLIL, dtype: onp.ToDType[ScalarT]) -> lil_array[ScalarT]: ...
@overload  # sparray, format: <default>, dtype: <unknown>
def vstack[T: sparray | spmatrix](blocks: Seq[_CanStackAs[Any, T]], format: None = None, *, dtype: _ToDType) -> T: ...
@overload  # sparray, format: "bsr", dtype: <unknown>
def vstack(blocks: Seq[sparray], format: _FmtBSR, dtype: _ToDType) -> bsr_array: ...
@overload  # sparray, format: "coo", dtype: <unknown>
def vstack(blocks: Seq[sparray], format: _FmtCOO, dtype: _ToDType) -> _COOArray2D[Any]: ...
@overload  # sparray, format: "csc", dtype: <unknown>
def vstack(blocks: Seq[sparray], format: _FmtCSC, dtype: _ToDType) -> csc_array: ...
@overload  # sparray, format: "csr", dtype: <unknown>
def vstack(blocks: Seq[sparray], format: _FmtCSR, dtype: _ToDType) -> _CSRArray2D[Any]: ...
@overload  # sparray, format: "dia", dtype: <unknown>
def vstack(blocks: Seq[sparray], format: _FmtDIA, dtype: _ToDType) -> dia_array: ...
@overload  # sparray, format: "dok", dtype: <unknown>
def vstack(blocks: Seq[sparray], format: _FmtDOK, dtype: _ToDType) -> _DOKArray2D[Any]: ...
@overload  # sparray, format: "lil", dtype: <unknown>
def vstack(blocks: Seq[sparray], format: _FmtLIL, dtype: _ToDType) -> lil_array: ...
@overload
def vstack(
    blocks: Seq[_spbase | spmatrix | onp.ToComplex1D | onp.ToComplex2D | None],
    format: _Format | None = None,
    dtype: _ToDType | None = None,
) -> Any: ...

#
@overload  # type: ignore[performance-limit]  # blocks: <array, known>, format: <default>, dtype: <default>
def block_array[T: sparray](blocks: Seq[Seq[_CanStack[T]]], *, format: None = None, dtype: None = None) -> T: ...
@overload  # blocks: <sparse | None, known>, format: <default>, dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSparse[ScalarT], *, format: None = None, dtype: None = None
) -> _COOArray2D[ScalarT] | Any: ...
@overload  # blocks: <matrix | None, unknown>, format: <default>, dtype: <unknown>
def block_array(
    blocks: _ToBlocks[spmatrix], *, format: None = None, dtype: _ToDType | onp.ToDType[to_number] | None
) -> _COOArray2D[Any] | Any: ...
@overload  # blocks: <array, known>, format: "bsr", dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSpArray[ScalarT], *, format: _FmtBSR, dtype: None = None
) -> bsr_array[ScalarT]: ...
@overload  # blocks: <array, known>, format: "coo", dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSpArray[ScalarT], *, format: _FmtCOO, dtype: None = None
) -> _COOArray2D[ScalarT]: ...
@overload  # blocks: <array, known>, format: "csc", dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSpArray[ScalarT], *, format: _FmtCSC, dtype: None = None
) -> csc_array[ScalarT]: ...
@overload  # blocks: <array, known>, format: "csr", dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSpArray[ScalarT], *, format: _FmtCSR, dtype: None = None
) -> _CSRArray2D[ScalarT]: ...
@overload  # blocks: <array, known>, format: "dia", dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSpArray[ScalarT], *, format: _FmtDIA, dtype: None = None
) -> dia_array[ScalarT]: ...
@overload  # blocks: <array, known>, format: "dok", dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSpArray[ScalarT], *, format: _FmtDOK, dtype: None = None
) -> _DOKArray2D[ScalarT]: ...
@overload  # blocks: <array, known>, format: "lil", dtype: <default>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksSpArray[ScalarT], *, format: _FmtLIL, dtype: None = None
) -> lil_array[ScalarT]: ...
@overload  # blocks: <known, float64>, format: <default>, dtype: float64-like
def block_array[T](blocks: _ToBlocksCanStackAs[np.float64, T], *, format: None = None, dtype: onp.AnyFloat64DType) -> T: ...
@overload  # blocks: <unknown, unknown>, format: "bsr", dtype: float64-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtBSR, dtype: onp.AnyFloat64DType) -> bsr_array[np.float64]: ...
@overload  # blocks: <unknown, unknown>, format: "coo", dtype: float64-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCOO, dtype: onp.AnyFloat64DType) -> _COOArray2D[np.float64]: ...
@overload  # blocks: <unknown, unknown>, format: "csc", dtype: float64-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSC, dtype: onp.AnyFloat64DType) -> csc_array[np.float64]: ...
@overload  # blocks: <unknown, unknown>, format: "csr", dtype: float64-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSR, dtype: onp.AnyFloat64DType) -> _CSRArray2D[np.float64]: ...
@overload  # blocks: <unknown, unknown>, format: "dia", dtype: float64-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDIA, dtype: onp.AnyFloat64DType) -> dia_array[np.float64]: ...
@overload  # blocks: <unknown, unknown>, format: "dok", dtype: float64-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDOK, dtype: onp.AnyFloat64DType) -> _DOKArray2D[np.float64]: ...
@overload  # blocks: <unknown, unknown>, format: "lil", dtype: float64-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtLIL, dtype: onp.AnyFloat64DType) -> lil_array[np.float64]: ...
@overload  # blocks: <known, bool_>, format: <default>, dtype: bool-like
def block_array[T](blocks: _ToBlocksCanStackAs[np.bool, T], *, format: None = None, dtype: onp.AnyBoolDType) -> T: ...
@overload  # blocks: <unknown, unknown>, format: "bsr", dtype: bool-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtBSR, dtype: onp.AnyBoolDType) -> bsr_array[np.bool]: ...
@overload  # blocks: <unknown, unknown>, format: "coo", dtype: bool-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCOO, dtype: onp.AnyBoolDType) -> _COOArray2D[np.bool]: ...
@overload  # blocks: <unknown, unknown>, format: "csc", dtype: bool-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSC, dtype: onp.AnyBoolDType) -> csc_array[np.bool]: ...
@overload  # blocks: <unknown, unknown>, format: "csr", dtype: bool-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSR, dtype: onp.AnyBoolDType) -> _CSRArray2D[np.bool]: ...
@overload  # blocks: <unknown, unknown>, format: "dia", dtype: bool-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDIA, dtype: onp.AnyBoolDType) -> dia_array[np.bool]: ...
@overload  # blocks: <unknown, unknown>, format: "dok", dtype: bool-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDOK, dtype: onp.AnyBoolDType) -> _DOKArray2D[np.bool]: ...
@overload  # blocks: <unknown, unknown>, format: "lil", dtype: bool-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtLIL, dtype: onp.AnyBoolDType) -> lil_array[np.bool]: ...
@overload  # blocks: <known, int_>, format: <default>, dtype: int-like
def block_array[T](blocks: _ToBlocksCanStackAs[np.int64, T], *, format: None = None, dtype: onp.AnyIntDType) -> T: ...
@overload  # blocks: <unknown, unknown>, format: "bsr", dtype: int-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtBSR, dtype: onp.AnyIntDType) -> bsr_array[np.int_]: ...
@overload  # blocks: <unknown, unknown>, format: "coo", dtype: int-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCOO, dtype: onp.AnyIntDType) -> _COOArray2D[np.int_]: ...
@overload  # blocks: <unknown, unknown>, format: "csc", dtype: int-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSC, dtype: onp.AnyIntDType) -> csc_array[np.int_]: ...
@overload  # blocks: <unknown, unknown>, format: "csr", dtype: int-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSR, dtype: onp.AnyIntDType) -> _CSRArray2D[np.int_]: ...
@overload  # blocks: <unknown, unknown>, format: "dia", dtype: int-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDIA, dtype: onp.AnyIntDType) -> dia_array[np.int_]: ...
@overload  # blocks: <unknown, unknown>, format: "dok", dtype: int-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDOK, dtype: onp.AnyIntDType) -> _DOKArray2D[np.int_]: ...
@overload  # blocks: <unknown, unknown>, format: "lil", dtype: int-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtLIL, dtype: onp.AnyIntDType) -> lil_array[np.int_]: ...
@overload  # blocks: <known, complex128>, format: <default>, dtype: complex128-like
def block_array[T](blocks: _ToBlocksCanStackAs[np.complex128, T], *, format: None = None, dtype: onp.AnyComplex128DType) -> T: ...
@overload  # blocks: <unknown, unknown>, format: "bsr", dtype: complex128-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtBSR, dtype: onp.AnyComplex128DType) -> bsr_array[np.complex128]: ...
@overload  # blocks: <unknown, unknown>, format: "coo", dtype: complex128-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCOO, dtype: onp.AnyComplex128DType) -> _COOArray2D[np.complex128]: ...
@overload  # blocks: <unknown, unknown>, format: "csc", dtype: complex128-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSC, dtype: onp.AnyComplex128DType) -> csc_array[np.complex128]: ...
@overload  # blocks: <unknown, unknown>, format: "csr", dtype: complex128-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSR, dtype: onp.AnyComplex128DType) -> _CSRArray2D[np.complex128]: ...
@overload  # blocks: <unknown, unknown>, format: "dia", dtype: complex128-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDIA, dtype: onp.AnyComplex128DType) -> dia_array[np.complex128]: ...
@overload  # blocks: <unknown, unknown>, format: "dok", dtype: complex128-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDOK, dtype: onp.AnyComplex128DType) -> _DOKArray2D[np.complex128]: ...
@overload  # blocks: <unknown, unknown>, format: "lil", dtype: complex128-like
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtLIL, dtype: onp.AnyComplex128DType) -> lil_array[np.complex128]: ...
@overload  # blocks: <known, known>, format: <default>, dtype: <known>
def block_array[ScalarT: to_number, T](
    blocks: _ToBlocksCanStackAs[ScalarT, T], *, format: None = None, dtype: onp.ToDType[ScalarT]
) -> T: ...
@overload  # blocks: <unknown, unknown>, format: "bsr", dtype: <known>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksUnkown, *, format: _FmtBSR, dtype: onp.ToDType[ScalarT]
) -> bsr_array[ScalarT]: ...
@overload  # blocks: <unknown, unknown>, format: "coo", dtype: <known>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksUnkown, *, format: _FmtCOO, dtype: onp.ToDType[ScalarT]
) -> _COOArray2D[ScalarT]: ...
@overload  # blocks: <unknown, unknown>, format: "csc", dtype: <known>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksUnkown, *, format: _FmtCSC, dtype: onp.ToDType[ScalarT]
) -> csc_array[ScalarT]: ...
@overload  # blocks: <unknown, unknown>, format: "csr", dtype: <known>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksUnkown, *, format: _FmtCSR, dtype: onp.ToDType[ScalarT]
) -> _CSRArray2D[ScalarT]: ...
@overload  # blocks: <unknown, unknown>, format: "dia", dtype: <known>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksUnkown, *, format: _FmtDIA, dtype: onp.ToDType[ScalarT]
) -> dia_array[ScalarT]: ...
@overload  # blocks: <unknown>, format: "dok", dtype: <known>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksUnkown, *, format: _FmtDOK, dtype: onp.ToDType[ScalarT]
) -> _DOKArray2D[ScalarT]: ...
@overload  # blocks: <unknown, unknown>, format: "lil", dtype: <known>
def block_array[ScalarT: to_number](
    blocks: _ToBlocksUnkown, *, format: _FmtLIL, dtype: onp.ToDType[ScalarT]
) -> lil_array[ScalarT]: ...
@overload  # blocks: <known, unknown>, format: <default>, dtype: <unknown>
def block_array[T](blocks: _ToBlocksCanStackAs[Any, T], *, format: None = None, dtype: _ToDType | None = None) -> T: ...
@overload  # blocks: <unknown, unknown>, format: "bsr", dtype: <unknown>
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtBSR, dtype: _ToDType | None = None) -> bsr_array: ...
@overload  # blocks: <unknown, unknown>, format: "coo" | <default>, dtype: <unknown>
def block_array(
    blocks: _ToBlocksUnkown, *, format: _FmtCOO | None = None, dtype: _ToDType | None = None
) -> _COOArray2D[Any] | Any: ...
@overload  # blocks: <unknown, unknown>, format: "csc", dtype: <unknown>
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSC, dtype: _ToDType | None = None) -> csc_array: ...
@overload  # blocks: <unknown, unknown>, format: "csr", dtype: <unknown>
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtCSR, dtype: _ToDType | None = None) -> _CSRArray2D[Any]: ...
@overload  # blocks: <unknown, unknown>, format: "dia", dtype: <unknown>
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDIA, dtype: _ToDType | None = None) -> dia_array: ...
@overload  # blocks: <unknown, unknown>, format: "dok", dtype: <unknown>
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtDOK, dtype: _ToDType | None = None) -> _DOKArray2D[Any]: ...
@overload  # blocks: <unknown, unknown>, format: "lil", dtype: <unknown>
def block_array(blocks: _ToBlocksUnkown, *, format: _FmtLIL, dtype: _ToDType | None = None) -> lil_array: ...

# NOTE: the overloads with `None` blocks return `... | Any`, because if there's no actual `None` at runtime,
# the result will be csr or csc instead of coo. Also, all-`None` blocks match both matrix and array overloads.
# NOTE: the bound of `T` stops mypy from joining blocks of different formats to `_spbase`
@overload  # blocks: <known, known>, format: <default>, dtype: <default>
def bmat[T: sparray | spmatrix](blocks: Seq[Seq[_CanStack[T]]], format: None = None, dtype: None = None) -> T: ...
@overload  # blocks: <matrix | None, known>, format: <default>, dtype: <default>
def bmat[ScalarT: to_number](
    blocks: _ToBlocks[spmatrix[ScalarT]], format: None = None, dtype: None = None
) -> coo_matrix[ScalarT] | Any: ...
@overload  # blocks: <sparse | None, known>, format: <default>, dtype: <default>
def bmat[ScalarT: to_number](
    blocks: _ToBlocksSparse[ScalarT], format: None = None, dtype: None = None
) -> _COOArray2D[ScalarT] | Any: ...
@overload  # blocks: <matrix, known>, format: <otherwise>, dtype: <default>
def bmat[ScalarT: to_number](blocks: _ToBlocks[spmatrix[ScalarT]], format: _Format, dtype: None = None) -> _SpMatrix[ScalarT]: ...
@overload  # blocks: <unknown, unknown>, format: <unknown>, dtype: <default>
def bmat(blocks: _ToBlocksUnkown, format: _Format | None = None, dtype: None = None) -> Any: ...
@overload  # blocks: <known, known>, format: <default>, dtype: <known>
def bmat[ScalarT: to_number, T](
    blocks: Seq[Seq[_CanStackAs[ScalarT, T]]], format: None = None, *, dtype: onp.ToDType[ScalarT]
) -> T: ...
@overload  # blocks: <matrix | None, unknown>, format: <default>, dtype: <known>
def bmat[ScalarT: to_number](
    blocks: _ToBlocks[spmatrix], format: None = None, *, dtype: onp.ToDType[ScalarT]
) -> coo_matrix[ScalarT] | Any: ...
@overload  # blocks: <sparse | None, unknown>, format: <default>, dtype: <known>
def bmat[ScalarT: to_number](
    blocks: _ToBlocksSparse[Any], format: None = None, *, dtype: onp.ToDType[ScalarT]
) -> _COOArray2D[ScalarT] | Any: ...
@overload  # blocks: <matrix, unknown>, format: <otherwise>, dtype: <known>
def bmat[ScalarT: to_number](blocks: _ToBlocks[spmatrix], format: _Format, dtype: onp.ToDType[ScalarT]) -> _SpMatrix[ScalarT]: ...
@overload  # blocks: <unknown, unknown>, format: <otherwise>, dtype: <known>
def bmat[ScalarT: to_number](
    blocks: _ToBlocksUnkown, format: _Format, dtype: onp.ToDType[ScalarT]
) -> _SpMatrix[ScalarT] | _SpArray2D[ScalarT]: ...
@overload  # blocks: <known, unknown>, format: <default>, dtype: <unknown>
def bmat[T: sparray | spmatrix](blocks: Seq[Seq[_CanStackAs[Any, T]]], format: None = None, *, dtype: _ToDType) -> T: ...
@overload  # blocks: <matrix | None, unknown>, format: <default>, dtype: <unknown>
def bmat(blocks: _ToBlocks[spmatrix], format: None = None, *, dtype: _ToDType) -> coo_matrix[Any] | Any: ...
@overload  # blocks: <sparse | None, unknown>, format: <default>, dtype: <unknown>
def bmat(blocks: _ToBlocksSparse[Any], format: None = None, *, dtype: _ToDType) -> _COOArray2D[Any] | Any: ...
@overload  # blocks: <matrix, unknown>, format: <otherwise>, dtype: <unknown>
def bmat(blocks: _ToBlocks[spmatrix[to_number]], format: _Format, *, dtype: _ToDType) -> _SpMatrix[Any]: ...
@overload  # blocks: <unknown, unknown>, format: <otherwise>, dtype: <unknown>
def bmat(blocks: _ToBlocksUnkown, format: _Format, *, dtype: _ToDType) -> _SpMatrix[Any] | _SpArray2D[Any]: ...
@overload  # blocks: <unknown, unknown>, format: <default>, dtype: <unknown>
def bmat(blocks: _ToBlocksUnkown, format: None = None, *, dtype: _ToDType) -> Any: ...

#
@overload  # type: ignore[performance-limit]  # mats: <array, known>, format: <default>, dtype: None
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray[ScalarT]], format: _FmtCOO | None = None, dtype: None = None
) -> _COOArray2D[ScalarT]: ...
@overload  # mats: <array, known>, format: "bsr", dtype: None
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray[ScalarT]], format: _FmtBSR, dtype: None = None
) -> bsr_array[ScalarT]: ...
@overload  # mats: <array, known>, format: "csc", dtype: None
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray[ScalarT]], format: _FmtCSC, dtype: None = None
) -> csc_array[ScalarT]: ...
@overload  # mats: <array, known>, format: "csr", dtype: None
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray[ScalarT]], format: _FmtCSR, dtype: None = None
) -> _CSRArray2D[ScalarT]: ...
@overload  # mats: <array, known>, format: "dia", dtype: None
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray[ScalarT]], format: _FmtDIA, dtype: None = None
) -> dia_array[ScalarT]: ...
@overload  # mats: <array, known>, format: "dok", dtype: None
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray[ScalarT]], format: _FmtDOK, dtype: None = None
) -> _DOKArray2D[ScalarT]: ...
@overload  # mats: <array, known>, format: "lil", dtype: None
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray[ScalarT]], format: _FmtLIL, dtype: None = None
) -> lil_array[ScalarT]: ...
@overload  # mats: <array, unknown>, format: <default>, dtype: float64-like
def block_diag(
    mats: Iterable[sparray], format: _FmtCOO | None = None, *, dtype: onp.AnyFloat64DType
) -> _COOArray2D[np.float64]: ...
@overload  # mats: <array, unknown>, format: "bsr", dtype: float64-like
def block_diag(mats: Iterable[sparray], format: _FmtBSR, dtype: onp.AnyFloat64DType) -> bsr_array[np.float64]: ...
@overload  # mats: <array, unknown>, format: "csc", dtype: float64-like
def block_diag(mats: Iterable[sparray], format: _FmtCSC, dtype: onp.AnyFloat64DType) -> csc_array[np.float64]: ...
@overload  # mats: <array, unknown>, format: "csr", dtype: float64-like
def block_diag(mats: Iterable[sparray], format: _FmtCSR, dtype: onp.AnyFloat64DType) -> _CSRArray2D[np.float64]: ...
@overload  # mats: <array, unknown>, format: "dia", dtype: float64-like
def block_diag(mats: Iterable[sparray], format: _FmtDIA, dtype: onp.AnyFloat64DType) -> dia_array[np.float64]: ...
@overload  # mats: <array, unknown>, format: "dok", dtype: float64-like
def block_diag(mats: Iterable[sparray], format: _FmtDOK, dtype: onp.AnyFloat64DType) -> _DOKArray2D[np.float64]: ...
@overload  # mats: <array, unknown>, format: "lil", dtype: float64-like
def block_diag(mats: Iterable[sparray], format: _FmtLIL, dtype: onp.AnyFloat64DType) -> lil_array[np.float64]: ...
@overload  # mats: <array, unknown>, format: <default>, dtype: bool-like
def block_diag(mats: Iterable[sparray], format: _FmtCOO | None = None, *, dtype: onp.AnyBoolDType) -> _COOArray2D[np.bool]: ...
@overload  # mats: <array, unknown>, format: "bsr", dtype: bool-like
def block_diag(mats: Iterable[sparray], format: _FmtBSR, dtype: onp.AnyBoolDType) -> bsr_array[np.bool]: ...
@overload  # mats: <array, unknown>, format: "csc", dtype: bool-like
def block_diag(mats: Iterable[sparray], format: _FmtCSC, dtype: onp.AnyBoolDType) -> csc_array[np.bool]: ...
@overload  # mats: <array, unknown>, format: "csr", dtype: bool-like
def block_diag(mats: Iterable[sparray], format: _FmtCSR, dtype: onp.AnyBoolDType) -> _CSRArray2D[np.bool]: ...
@overload  # mats: <array, unknown>, format: "dia", dtype: bool-like
def block_diag(mats: Iterable[sparray], format: _FmtDIA, dtype: onp.AnyBoolDType) -> dia_array[np.bool]: ...
@overload  # mats: <array, unknown>, format: "dok", dtype: bool-like
def block_diag(mats: Iterable[sparray], format: _FmtDOK, dtype: onp.AnyBoolDType) -> _DOKArray2D[np.bool]: ...
@overload  # mats: <array, unknown>, format: "lil", dtype: bool-like
def block_diag(mats: Iterable[sparray], format: _FmtLIL, dtype: onp.AnyBoolDType) -> lil_array[np.bool]: ...
@overload  # mats: <array, unknown>, format: <default>, dtype: int-like
def block_diag(mats: Iterable[sparray], format: _FmtCOO | None = None, *, dtype: onp.AnyIntDType) -> _COOArray2D[np.int_]: ...
@overload  # mats: <array, unknown>, format: "bsr", dtype: int-like
def block_diag(mats: Iterable[sparray], format: _FmtBSR, dtype: onp.AnyIntDType) -> bsr_array[np.int_]: ...
@overload  # mats: <array, unknown>, format: "csc", dtype: int-like
def block_diag(mats: Iterable[sparray], format: _FmtCSC, dtype: onp.AnyIntDType) -> csc_array[np.int_]: ...
@overload  # mats: <array, unknown>, format: "csr", dtype: int-like
def block_diag(mats: Iterable[sparray], format: _FmtCSR, dtype: onp.AnyIntDType) -> _CSRArray2D[np.int_]: ...
@overload  # mats: <array, unknown>, format: "dia", dtype: int-like
def block_diag(mats: Iterable[sparray], format: _FmtDIA, dtype: onp.AnyIntDType) -> dia_array[np.int_]: ...
@overload  # mats: <array, unknown>, format: "dok", dtype: int-like
def block_diag(mats: Iterable[sparray], format: _FmtDOK, dtype: onp.AnyIntDType) -> _DOKArray2D[np.int_]: ...
@overload  # mats: <array, unknown>, format: "lil", dtype: int-like
def block_diag(mats: Iterable[sparray], format: _FmtLIL, dtype: onp.AnyIntDType) -> lil_array[np.int_]: ...
@overload  # mats: <array, unknown>, format: <default>, dtype: complex128-like
def block_diag(
    mats: Iterable[sparray], format: _FmtCOO | None = None, *, dtype: onp.AnyComplex128DType
) -> _COOArray2D[np.complex128]: ...
@overload  # mats: <array, unknown>, format: "bsr", dtype: complex128-like
def block_diag(mats: Iterable[sparray], format: _FmtBSR, dtype: onp.AnyComplex128DType) -> bsr_array[np.complex128]: ...
@overload  # mats: <array, unknown>, format: "csc", dtype: complex128-like
def block_diag(mats: Iterable[sparray], format: _FmtCSC, dtype: onp.AnyComplex128DType) -> csc_array[np.complex128]: ...
@overload  # mats: <array, unknown>, format: "csr", dtype: complex128-like
def block_diag(mats: Iterable[sparray], format: _FmtCSR, dtype: onp.AnyComplex128DType) -> _CSRArray2D[np.complex128]: ...
@overload  # mats: <array, unknown>, format: "dia", dtype: complex128-like
def block_diag(mats: Iterable[sparray], format: _FmtDIA, dtype: onp.AnyComplex128DType) -> dia_array[np.complex128]: ...
@overload  # mats: <array, unknown>, format: "dok", dtype: complex128-like
def block_diag(mats: Iterable[sparray], format: _FmtDOK, dtype: onp.AnyComplex128DType) -> _DOKArray2D[np.complex128]: ...
@overload  # mats: <array, unknown>, format: "lil", dtype: complex128-like
def block_diag(mats: Iterable[sparray], format: _FmtLIL, dtype: onp.AnyComplex128DType) -> lil_array[np.complex128]: ...
@overload  # mats: <array, unknown>, format: <default>, dtype: <known>
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray], format: _FmtCOO | None = None, *, dtype: onp.ToDType[ScalarT]
) -> _COOArray2D[ScalarT]: ...
@overload  # mats: <array, unknown>, format: "bsr", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray], format: _FmtBSR, dtype: onp.ToDType[ScalarT]
) -> bsr_array[ScalarT]: ...
@overload  # mats: <array, unknown>, format: "csc", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray], format: _FmtCSC, dtype: onp.ToDType[ScalarT]
) -> csc_array[ScalarT]: ...
@overload  # mats: <array, unknown>, format: "csr", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray], format: _FmtCSR, dtype: onp.ToDType[ScalarT]
) -> _CSRArray2D[ScalarT]: ...
@overload  # mats: <array, unknown>, format: "dia", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray], format: _FmtDIA, dtype: onp.ToDType[ScalarT]
) -> dia_array[ScalarT]: ...
@overload  # mats: <array, unknown>, format: "dok", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray], format: _FmtDOK, dtype: onp.ToDType[ScalarT]
) -> _DOKArray2D[ScalarT]: ...
@overload  # mats: <array, unknown>, format: "lil", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: Iterable[sparray], format: _FmtLIL, dtype: onp.ToDType[ScalarT]
) -> lil_array[ScalarT]: ...
@overload  # mats: <unknown, known>, format: <default>, dtype: None
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiag[ScalarT], format: _FmtCOO | None = None, dtype: None = None
) -> _COOArray2D[ScalarT] | coo_matrix[ScalarT]: ...
@overload  # mats: <unknown, known>, format: "bsr", dtype: None
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiag[ScalarT], format: _FmtBSR, dtype: None = None
) -> bsr_array[ScalarT] | bsr_matrix[ScalarT]: ...
@overload  # mats: <unknown, known>, format: "csc", dtype: None
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiag[ScalarT], format: _FmtCSC, dtype: None = None
) -> csc_array[ScalarT] | csc_matrix[ScalarT]: ...
@overload  # mats: <unknown, known>, format: "csr", dtype: None
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiag[ScalarT], format: _FmtCSR, dtype: None = None
) -> _CSRArray2D[ScalarT] | csr_matrix[ScalarT]: ...
@overload  # mats: <unknown, known>, format: "dia", dtype: None
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiag[ScalarT], format: _FmtDIA, dtype: None = None
) -> dia_array[ScalarT] | dia_matrix[ScalarT]: ...
@overload  # mats: <unknown, known>, format: "dok", dtype: None
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiag[ScalarT], format: _FmtDOK, dtype: None = None
) -> _DOKArray2D[ScalarT] | dok_matrix[ScalarT]: ...
@overload  # mats: <unknown, known>, format: "lil", dtype: None
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiag[ScalarT], format: _FmtLIL, dtype: None = None
) -> lil_array[ScalarT] | lil_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: <default>, dtype: <known>
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiagUnknown, format: _FmtCOO | None = None, *, dtype: onp.ToDType[ScalarT]
) -> _COOArray2D[ScalarT] | coo_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: "bsr", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiagUnknown, format: _FmtBSR, dtype: onp.ToDType[ScalarT]
) -> bsr_array[ScalarT] | bsr_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: "csc", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiagUnknown, format: _FmtCSC, dtype: onp.ToDType[ScalarT]
) -> csc_array[ScalarT] | csc_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: "csr", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiagUnknown, format: _FmtCSR, dtype: onp.ToDType[ScalarT]
) -> _CSRArray2D[ScalarT] | csr_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: "dia", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiagUnknown, format: _FmtDIA, dtype: onp.ToDType[ScalarT]
) -> dia_array[ScalarT] | dia_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: "dok", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiagUnknown, format: _FmtDOK, dtype: onp.ToDType[ScalarT]
) -> _DOKArray2D[ScalarT] | dok_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: "lil", dtype: <known>
def block_diag[ScalarT: to_number](
    mats: _ToMatsDiagUnknown, format: _FmtLIL, dtype: onp.ToDType[ScalarT]
) -> lil_array[ScalarT] | lil_matrix[ScalarT]: ...
@overload  # mats: <unknown, unknown>, format: <default>, dtype: <unknown>
def block_diag(
    mats: _ToMatsDiagUnknown, format: _FmtCOO | None = None, dtype: _ToDType | None = None
) -> _COOArray2D[Any] | coo_matrix: ...
@overload  # mats: <unknown, unknown>, format: "bsr", dtype: <unknown>
def block_diag(mats: _ToMatsDiagUnknown, format: _FmtBSR, dtype: _ToDType | None = None) -> bsr_array | bsr_matrix: ...
@overload  # mats: <unknown, unknown>, format: "csc", dtype: <unknown>
def block_diag(mats: _ToMatsDiagUnknown, format: _FmtCSC, dtype: _ToDType | None = None) -> csc_array | csc_matrix: ...
@overload  # mats: <unknown, unknown>, format: "csr", dtype: <unknown>
def block_diag(mats: _ToMatsDiagUnknown, format: _FmtCSR, dtype: _ToDType | None = None) -> _CSRArray2D[Any] | csr_matrix: ...
@overload  # mats: <unknown, unknown>, format: "dia", dtype: <unknown>
def block_diag(mats: _ToMatsDiagUnknown, format: _FmtDIA, dtype: _ToDType | None = None) -> dia_array | dia_matrix: ...
@overload  # mats: <unknown, unknown>, format: "dok", dtype: <unknown>
def block_diag(mats: _ToMatsDiagUnknown, format: _FmtDOK, dtype: _ToDType | None = None) -> _DOKArray2D[Any] | dok_matrix: ...
@overload  # mats: <unknown, unknown>, format: "lil", dtype: <unknown>
def block_diag(mats: _ToMatsDiagUnknown, format: _FmtLIL, dtype: _ToDType | None = None) -> lil_array | lil_matrix: ...

#
@overload  # shape: T, format: <default>, dtype: <default>
def random_array[ShapeT: tuple[int, *tuple[int, ...]]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> coo_array[np.float64, ShapeT]: ...
@overload  # shape: 2d, format: "bsr", dtype: <default>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtBSR,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> bsr_array[np.float64]: ...
@overload  # shape: 2d, format: "csc", dtype: <default>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSC,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csc_array[np.float64]: ...
@overload  # shape: T, format: "csr", dtype: <default>
def random_array[ShapeT: tuple[int] | tuple[int, int]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSR,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csr_array[np.float64, ShapeT]: ...
@overload  # shape: 2d, format: "dia", dtype: <default>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDIA,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dia_array[np.float64]: ...
@overload  # shape: T, format: "dok", dtype: <default>
def random_array[ShapeT: tuple[int] | tuple[int, int]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDOK,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dok_array[np.float64, ShapeT]: ...
@overload  # shape: 2d, format: "lil", dtype: <default>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtLIL,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> lil_array[np.float64]: ...
@overload  # shape: T, format: <default>, dtype: <known>
def random_array[ShapeT: tuple[int, *tuple[int, ...]], ScalarT: to_number](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> coo_array[ScalarT, ShapeT]: ...
@overload  # shape: 2d, format: "bsr", dtype: <known>
def random_array[ScalarT: to_number](
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtBSR,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> bsr_array[ScalarT]: ...
@overload  # shape: 2d, format: "csc", dtype: <known>
def random_array[ScalarT: to_number](
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSC,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csc_array[ScalarT]: ...
@overload  # shape: T, format: "csr", dtype: <known>
def random_array[ShapeT: tuple[int] | tuple[int, int], ScalarT: to_number](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSR,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csr_array[ScalarT, ShapeT]: ...
@overload  # shape: 2d, format: "dia", dtype: <known>
def random_array[ScalarT: to_number](
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDIA,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dia_array[ScalarT]: ...
@overload  # shape: T, format: "dok", dtype: <known>
def random_array[ShapeT: tuple[int] | tuple[int, int], ScalarT: to_number](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDOK,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dok_array[ScalarT, ShapeT]: ...
@overload  # shape: 2d, format: "lil", dtype: <known>
def random_array[ScalarT: to_number](
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtLIL,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> lil_array[ScalarT]: ...
@overload  # shape: T, format: <default>, dtype: complex
def random_array[ShapeT: tuple[int, *tuple[int, ...]]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> coo_array[np.complex128, ShapeT]: ...
@overload  # shape: 2d, format: "bsr", dtype: complex
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtBSR,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> bsr_array[np.complex128]: ...
@overload  # shape: 2d, format: "csc", dtype: complex
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSC,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csc_array[np.complex128]: ...
@overload  # shape: T, format: "csr", dtype: complex
def random_array[ShapeT: tuple[int] | tuple[int, int]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSR,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csr_array[np.complex128, ShapeT]: ...
@overload  # shape: 2d, format: "dia", dtype: complex
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDIA,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dia_array[np.complex128]: ...
@overload  # shape: T, format: "dok", dtype: complex
def random_array[ShapeT: tuple[int] | tuple[int, int]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDOK,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dok_array[np.complex128, ShapeT]: ...
@overload  # shape: 2d, format: "lil", dtype: complex
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtLIL,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> lil_array[np.complex128]: ...
@overload  # shape: T, format: <default>, dtype: <unknown>
def random_array[ShapeT: tuple[int, *tuple[int, ...]]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: _ToDType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> coo_array[Any, ShapeT]: ...
@overload  # shape: 2d, format: "bsr", dtype: <unknown>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtBSR,
    dtype: _ToDType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> bsr_array[Any]: ...
@overload  # shape: 2d, format: "csc", dtype: <unknown>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSC,
    dtype: _ToDType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csc_array[Any]: ...
@overload  # shape: T, format: "csr", dtype: <unknown>
def random_array[ShapeT: tuple[int] | tuple[int, int]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtCSR,
    dtype: _ToDType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> csr_array[Any, ShapeT]: ...
@overload  # shape: 2d, format: "dia", dtype: <unknown>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDIA,
    dtype: _ToDType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dia_array[Any]: ...
@overload  # shape: T, format: "dok", dtype: <unknown>
def random_array[ShapeT: tuple[int] | tuple[int, int]](
    shape: ShapeT,
    *,
    density: float | npc.floating = 0.01,
    format: _FmtDOK,
    dtype: _ToDType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> dok_array[Any, ShapeT]: ...
@overload  # shape: 2d, format: "lil", dtype: <unknown>
def random_array(
    shape: tuple[int, int],
    *,
    density: float | npc.floating = 0.01,
    format: _FmtLIL,
    dtype: _ToDType,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> lil_array[Any]: ...
@overload  # shape: <unknown>, format: <unknown>, dtype: <unknown>
def random_array(
    shape: _ToShapeND,
    *,
    density: float | npc.floating = 0.01,
    format: _Format = "coo",
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_sampler: _DataSampler | None = None,
) -> coo_array[Any, tuple[Any, ...]] | Any: ...
@overload  # random_state=<given>
@deprecated("The `random_state` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def random_array(
    shape: _ToShapeND,
    *,
    density: float | npc.floating = 0.01,
    format: _Format = "coo",
    dtype: _ToDType | None = None,
    random_state: onp.random.ToRNG | None,
    data_sampler: _DataSampler | None = None,
) -> coo_array[Any, tuple[Any, ...]] | Any: ...

# NOTE: `random_array` should be prefered over `random`
@overload  # format: <default>, dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix[np.float64]: ...
@overload  # format: "bsr", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix[np.float64]: ...
@overload  # format: "csc", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix[np.float64]: ...
@overload  # format: "csr", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix[np.float64]: ...
@overload  # format: "dia", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix[np.float64]: ...
@overload  # format: "dok", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix[np.float64]: ...
@overload  # format: "lil", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix[np.float64]: ...
@overload  # format: <default>, dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    *,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix[ScalarT]: ...
@overload  # format: "bsr", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix[ScalarT]: ...
@overload  # format: "csc", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix[ScalarT]: ...
@overload  # format: "csr", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix[ScalarT]: ...
@overload  # format: "dia", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix[ScalarT]: ...
@overload  # format: "dok", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix[ScalarT]: ...
@overload  # format: "lil", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix[ScalarT]: ...
@overload  # format: <default>, dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    *,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix[np.complex128]: ...
@overload  # format: "bsr", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix[np.complex128]: ...
@overload  # format: "csc", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix[np.complex128]: ...
@overload  # format: "csr", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix[np.complex128]: ...
@overload  # format: "dia", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix[np.complex128]: ...
@overload  # format: "dok", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix[np.complex128]: ...
@overload  # format: "lil", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix[np.complex128]: ...
@overload  # format: <default>, dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix: ...
@overload  # format: "bsr", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix: ...
@overload  # format: "csc", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix: ...
@overload  # format: "csr", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix: ...
@overload  # format: "dia", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix: ...
@overload  # format: "dok", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix: ...
@overload  # format: "lil", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix: ...
@overload  # format: "bsr" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtBSR,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix: ...
@overload  # format: "csc" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtCSC,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix: ...
@overload  # format: "csr" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtCSR,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix: ...
@overload  # format: "dia" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtDIA,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix: ...
@overload  # format: "dok" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtDOK,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix: ...
@overload  # format: "lil" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def random(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtLIL,
    dtype: onp.AnyDType | None = None,
    rng: onp.random.ToRNG | None = None,
    data_rvs: _DataRVS | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix: ...

# NOTE: `random_array` should be prefered over `rand`
@overload  # format: <default>, dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix[np.float64]: ...
@overload  # format: "bsr", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix[np.float64]: ...
@overload  # format: "csc", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix[np.float64]: ...
@overload  # format: "csr", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix[np.float64]: ...
@overload  # format: "dia", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix[np.float64]: ...
@overload  # format: "dok", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix[np.float64]: ...
@overload  # format: "lil", dtype: <default>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: onp.AnyFloat64DType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix[np.float64]: ...
@overload  # format: <default>, dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    *,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix[ScalarT]: ...
@overload  # format: "bsr", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix[ScalarT]: ...
@overload  # format: "csc", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix[ScalarT]: ...
@overload  # format: "csr", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix[ScalarT]: ...
@overload  # format: "dia", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix[ScalarT]: ...
@overload  # format: "dok", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix[ScalarT]: ...
@overload  # format: "lil", dtype: <known>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand[ScalarT: to_number](
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: onp.ToDType[ScalarT],
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix[ScalarT]: ...
@overload  # format: <default>, dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    *,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix[np.complex128]: ...
@overload  # format: "bsr", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix[np.complex128]: ...
@overload  # format: "csc", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix[np.complex128]: ...
@overload  # format: "csr", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix[np.complex128]: ...
@overload  # format: "dia", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix[np.complex128]: ...
@overload  # format: "dok", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix[np.complex128]: ...
@overload  # format: "lil", dtype: complex
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: onp.AnyComplex128DType,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix[np.complex128]: ...
@overload  # format: <default>, dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    format: _FmtCOO = "coo",
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> coo_matrix: ...
@overload  # format: "bsr", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtBSR,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix: ...
@overload  # format: "csc", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSC,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix: ...
@overload  # format: "csr", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtCSR,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix: ...
@overload  # format: "dia", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDIA,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix: ...
@overload  # format: "dok", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtDOK,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix: ...
@overload  # format: "lil", dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating = 0.01,
    *,
    format: _FmtLIL,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix: ...
@overload  # format: "bsr" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtBSR,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> bsr_matrix: ...
@overload  # format: "csc" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtCSC,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> csc_matrix: ...
@overload  # format: "csr" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtCSR,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> csr_matrix: ...
@overload  # format: "dia" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtDIA,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> dia_matrix: ...
@overload  # format: "dok" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtDOK,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> dok_matrix: ...
@overload  # format: "lil" (positional), dtype: <unknown>
@deprecated("Will be removed in SciPy 2.2.0 or later. Use `random_array` instead.")
def rand(
    m: onp.ToJustInt,
    n: onp.ToJustInt,
    density: float | npc.floating,
    format: _FmtLIL,
    dtype: _ToDType | None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> lil_matrix: ...

#
def matrix_transpose[MT](A: _HasMT[MT]) -> MT: ...
