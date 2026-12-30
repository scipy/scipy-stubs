from typing import Any, Final, Generic, Literal, Self, SupportsIndex, overload, override
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._interface import LinearOperator
from scipy._typing import to_number
from scipy.sparse import (
    bsr_array,
    bsr_matrix,
    coo_array,
    coo_matrix,
    csc_array,
    csc_matrix,
    csr_array,
    csr_matrix,
    dia_array,
    dia_matrix,
    dok_array,
    dok_matrix,
    lil_array,
    lil_matrix,
    sparray,
    spmatrix,
)
from scipy.sparse._base import _spbase

__all__ = ["expm", "inv", "matrix_power"]

###

type _Structure = Literal["upper_triangular"]

type _ToCSRArray[ST: to_number] = coo_array[ST] | csr_array[ST] | dok_array[ST] | lil_array[ST]
type _ToCSRMatrix[ST: to_number] = coo_matrix[ST] | csr_matrix[ST] | dok_matrix[ST] | lil_matrix[ST]
type _ToSelf[ST: to_number] = (
    bsr_array[ST]
    | bsr_matrix[ST]
    | csc_array[ST]
    | csc_matrix[ST]
    | dia_array[ST]
    | dia_matrix[ST]
    # not the subtypes, because e.g. `coo_array` input results in a `csr_array`
    | op.Just[sparray]
    | op.Just[spmatrix]
)

type _SubF64 = npc.integer64 | npc.integer32
type _SubF32 = npc.integer16 | npc.integer8 | np.bool

_SCT_co = TypeVar("_SCT_co", bound=to_number, default=Any, covariant=True)

###

UPPER_TRIANGULAR: Final[_Structure] = "upper_triangular"

class MatrixPowerOperator(LinearOperator[_SCT_co], Generic[_SCT_co]):
    @property
    @override
    def T(self, /) -> Self: ...  # type:ignore[override] # pyright:ignore[reportIncompatibleMethodOverride] # pyrefly:ignore[bad-override] # ty:ignore[incompatible-property-override]
    def __init__(self, /, A: onp.Array2D[_SCT_co] | _spbase, p: int, structure: _Structure | None = None) -> None: ...

class ProductOperator(LinearOperator[_SCT_co], Generic[_SCT_co]):
    @property
    @override
    def T(self, /) -> Self: ...  # type:ignore[override] # pyright:ignore[reportIncompatibleMethodOverride] # pyrefly:ignore[bad-override] # ty:ignore[incompatible-property-override]
    def __init__(self, /, *args: onp.Array2D[_SCT_co] | _spbase, structure: _Structure | None = None) -> None: ...

#
@overload  # sparray T@inexact
def inv[ScalarT: npc.inexact](A: sparray[ScalarT]) -> csc_array[ScalarT]: ...
@overload  # sparray i32 | i64
def inv(A: sparray[_SubF64]) -> csc_array[np.float64]: ...  # type: ignore[overload-overlap]
@overload  # sparray +i16
def inv(A: sparray[_SubF32]) -> csc_array[np.float32]: ...
@overload  # spmatrix T@inexact
def inv[ScalarT: npc.inexact](A: spmatrix[ScalarT]) -> csc_matrix[ScalarT]: ...
@overload  # spmatrix i32 | i64
def inv(A: spmatrix[_SubF64]) -> csc_matrix[np.float64]: ...  # type: ignore[overload-overlap]
@overload  # spmatrix +i16
def inv(A: spmatrix[_SubF32]) -> csc_matrix[np.float32]: ...

#
@overload  # sparray T@inexact
def expm[ScalarT: npc.inexact](A: sparray[ScalarT]) -> csc_array[ScalarT]: ...
@overload  # sparray +i64
def expm(A: sparray[npc.integer | np.bool]) -> csc_array[np.float64]: ...
@overload  # spmatrix T@inexact
def expm[ScalarT: npc.inexact](A: spmatrix[ScalarT]) -> csc_matrix[ScalarT]: ...
@overload  # spmatrix +i64
def expm(A: spmatrix[npc.integer | np.bool]) -> csc_matrix[np.float64]: ...
@overload  # 2d T@(inexact32 | inexact64)
def expm[ScalarT: npc.inexact32 | npc.inexact64](A: onp.CanArray2D[ScalarT]) -> onp.Array2D[ScalarT]: ...
@overload  # 2d +f64
def expm(A: onp.ToArray2D[float, npc.floating64 | npc.integer | np.bool]) -> onp.Array2D[np.float64]: ...
@overload  # 2d ~c128
def expm(A: onp.ToJustComplex128_2D) -> onp.Array2D[np.complex128]: ...
@overload  # fallback
def expm(A: onp.ToComplex2D) -> onp.Array2D[Any]: ...

#
@overload
def matrix_power[ScalarT: to_number](A: _spbase[ScalarT], power: Literal[0]) -> dia_array[ScalarT]: ...
@overload
def matrix_power[SparseT: _spbase[to_number]](A: SparseT, power: Literal[1]) -> SparseT: ...  # type:ignore[overload-overlap]
@overload
def matrix_power[ScalarT: to_number](A: _ToCSRArray[ScalarT], power: Literal[2, 3, 4, 5]) -> csr_array[ScalarT]: ...
@overload
def matrix_power[ScalarT: to_number](A: _ToCSRArray[ScalarT], power: SupportsIndex) -> csr_array[ScalarT] | Any: ...
@overload
def matrix_power[ScalarT: to_number](A: _ToCSRMatrix[ScalarT], power: Literal[2, 3, 4, 5]) -> csr_matrix[ScalarT]: ...
@overload
def matrix_power[ScalarT: to_number](A: _ToCSRMatrix[ScalarT], power: SupportsIndex) -> csr_matrix[ScalarT] | Any: ...
@overload
def matrix_power[SparseT: _ToSelf[to_number]](A: SparseT, power: SupportsIndex) -> SparseT: ...
