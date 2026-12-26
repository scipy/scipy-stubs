from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, overload, type_check_only
from typing_extensions import TypeVar, deprecated

import numpy as np
import numpy_typing_compat as nptc
import optype.numpy as onp
import optype.numpy.compat as npc

from ._superlu import SuperLU
from scipy.sparse import coo_array, csc_array, csc_matrix, sparray, spmatrix
from scipy.sparse._base import SparseEfficiencyWarning, _spbase
from scipy.sparse._bsr import _bsr_base
from scipy.sparse._lil import _lil_base
from scipy.sparse._typing import _Sparse2D

__all__ = [
    "MatrixRankWarning",
    "factorized",
    "is_sptriangular",
    "spbandwidth",
    "spilu",
    "splu",
    "spsolve",
    "spsolve_triangular",
    "use_solver",
]

# pyright reports a false positive `reportOverlappingOverload` error on numpy<2.1
# pyright: reportOverlappingOverload=false

###

_NumberT_contra = TypeVar("_NumberT_contra", bound=npc.number, contravariant=True)
_InexactT_co = TypeVar("_InexactT_co", bound=npc.inexact64 | npc.inexact32, covariant=True)

# workaround for a pyright false positive `reportOverlappingOverload` with `numpy<2.1`
type _WorkaroundForPyright = tuple[int, *tuple[Any, ...]] | tuple[Any, ...]

type _PermcSpec = Literal["COLAMD", "NATURAL", "MMD_ATA", "MMD_AT_PLUS_A"]
type _Trans = Literal["N", "T", "H"]

type _ToF32Mat = _Sparse2D[np.float32] | nptc.CanArray[tuple[Any, ...], np.dtype[np.float32]]
type _ToF64Mat = _Sparse2D[np.float64 | npc.integer] | onp.ToInt2D | onp.ToJustFloat64_2D
type _ToC64Mat = _Sparse2D[np.complex64] | nptc.CanArray[tuple[Any, ...], np.dtype[np.complex64]]
type _ToC128Mat = _Sparse2D[np.complex128] | onp.ToJustComplex128_2D

type _ToFloatMat = _Sparse2D[npc.floating | npc.integer | np.bool] | onp.ToFloat2D
type _ToFloatMatStrict = _Sparse2D[npc.floating | npc.integer | np.bool] | onp.ToFloatStrict2D
type _ToComplexMat = _Sparse2D[npc.complexfloating] | onp.ToJustComplex2D
type _ToInexactMat = _Sparse2D[Any] | onp.ToComplex128_2D
type _ToInexactMatStrict = _Sparse2D[Any] | onp.ToComplex128Strict2D

type _F64 = npc.floating64 | npc.integer64 | npc.integer32
type _ToFloat = npc.floating | npc.integer | np.bool
type _ToC64 = npc.inexact32 | np.float16 | npc.integer16 | npc.integer8 | np.bool
type _ToFloatSparse2D = _spbase[_ToFloat, tuple[int, int]]
type _ToInexactSparse2D = _spbase[Any, tuple[int, int]]

type _AsF32 = npc.integer8 | npc.number16 | np.int32 | np.float16 | np.float32
type _AsF64 = npc.integer | np.float16 | np.float32 | np.float64
type _AsC64 = npc.integer8 | npc.integer16 | np.int32 | np.float16 | npc.inexact32
type _AsC128 = npc.integer | np.float16 | npc.inexact32 | npc.inexact64

@type_check_only
class _SuperLU_solve(Protocol[_NumberT_contra, _InexactT_co]):
    def __call__[ShapeT: tuple[int, ...]](
        self, rhs: onp.ArrayND[_NumberT_contra | np.bool, ShapeT]
    ) -> onp.ArrayND[_InexactT_co, ShapeT]: ...

###

@deprecated("`MatrixRankWarning` is deprecated and will be removed in SciPy 2.2.0. Functions now raise a `LinAlgError` instead.")
class MatrixRankWarning(UserWarning): ...

@deprecated(
    "`use_solver` is deprecated and will be removed in SciPy 2.2.0. "
    "Use the `use_umfpack` argument in `spsolve` and `factorized` instead. "
    "The ``assumeSortedIndices`` argument is no longer supported, "
    "since scikit-umfpack automatically detects whether the input matrix has sorted indices."
)
def use_solver(*, useUmfpack: bool = True, assumeSortedIndices: bool = False) -> None: ...

# NOTE: the mypy ignores work around a mypy bug in overload overlap checking
@overload
def factorized(A: _ToF64Mat, use_umfpack: bool = True) -> _SuperLU_solve[_AsF64, np.float64]: ...  # type: ignore[overload-overlap]
@overload
def factorized(A: _ToC128Mat, use_umfpack: bool = True) -> _SuperLU_solve[_AsC128, np.complex128]: ...  # type: ignore[overload-overlap]
@overload
def factorized(A: _ToF32Mat | _Sparse2D[np.bool], use_umfpack: bool = True) -> _SuperLU_solve[_AsF32, np.float32]: ...
@overload
def factorized(A: _ToC64Mat, use_umfpack: bool = True) -> _SuperLU_solve[_AsC64, np.complex64]: ...

#
@overload  # 2d ~f64 array, 2d float sparse
def spsolve(
    A: sparray[_F64] | onp.ToArray2D[float, _F64],
    b: _ToFloatSparse2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> csc_array[np.float64]: ...
@overload  # 2d ~f64 array, 2d complex sparse
def spsolve(
    A: sparray[_F64] | onp.ToArray2D[float, _F64],
    b: _spbase[npc.complexfloating, tuple[int, int]],
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> csc_array[np.complex128]: ...
@overload  # 2d ~c128 array, 2d sparse
def spsolve(
    A: sparray[np.complex128] | onp.ToJustComplex128_2D,
    b: _ToInexactSparse2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> csc_array[np.complex128]: ...
@overload  # 2d array, 2d sparse
def spsolve(
    A: sparray[Any] | onp.ToComplex2D,
    b: _ToInexactSparse2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> csc_array[Any]: ...
@overload  # 2d ~f64 matrix, 2d float sparse
def spsolve(
    A: spmatrix[_F64],
    b: _ToFloatSparse2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> csc_matrix[np.float64]: ...
@overload  # 2d ~c128 matrix, 2d sparse
def spsolve(
    A: spmatrix[np.complex128],
    b: _ToInexactSparse2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> csc_matrix[np.complex128]: ...
@overload  # 2d matrix, 2d sparse
def spsolve(
    A: spmatrix[Any],
    b: _ToInexactSparse2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> csc_matrix[Any]: ...
@overload  # 2d unknown sparse, 2d sparse
def spsolve(
    A: _ToInexactSparse2D,
    b: _ToInexactSparse2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> _spbase[np.float64 | Any, tuple[int, int]]: ...
@overload  # 2d ~f64, 1d float sparse
def spsolve(
    A: _Sparse2D[_F64] | onp.ToArray2D[float, _F64],
    b: _spbase[_ToFloat, tuple[int]],
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> coo_array[np.float64, tuple[int]]: ...
@overload  # 2d ~c128, 1d sparse
def spsolve(
    A: _ToC128Mat,
    b: _spbase[Any, tuple[int]],
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> coo_array[np.complex128, tuple[int]]: ...
@overload  # 2d, 1d sparse
def spsolve(
    A: _Sparse2D[Any] | onp.ToComplex2D,
    b: _spbase[Any, tuple[int]],
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> coo_array[Any, tuple[int]]: ...
@overload  # 2d +c64, 1d or 2d +c64
def spsolve[ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap,unused-ignore]  # mypy false positive with numpy<2.1
    A: _Sparse2D[_ToC64] | nptc.CanArray[tuple[Any, ...], np.dtype[_ToC64]],
    b: onp.ArrayND[_ToC64, ShapeT],
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.ArrayND[Any, ShapeT]: ...
@overload  # 2d float, 1d or 2d float
def spsolve[ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap,unused-ignore]  # mypy false positive with numpy<2.1
    A: _ToFloatMat,
    b: onp.ArrayND[_ToFloat, ShapeT],
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # 2d float, 1d float
def spsolve(
    A: _ToFloatMat,
    b: onp.ToFloatStrict1D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d float, 2d float
def spsolve(
    A: _ToFloatMat,
    b: onp.ToFloatStrict2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.Array2D[np.float64]: ...
@overload  # 2d complex, 1d or 2d complex
def spsolve[ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap,unused-ignore]  # mypy false positive with numpy<2.1
    A: _ToComplexMat,
    b: onp.ArrayND[npc.number | np.bool, ShapeT],
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # 2d complex, 1d complex
def spsolve(
    A: _ToComplexMat,
    b: onp.ToComplexStrict1D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d complex, 2d complex
def spsolve(
    A: _ToComplexMat,
    b: onp.ToComplexStrict2D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.Array2D[np.complex128]: ...
@overload  # 2d inexact, 1d or 2d inexact
def spsolve(
    A: _ToInexactMat,
    b: onp.ToComplex2D | onp.ToComplex1D,
    permc_spec: _PermcSpec | None = None,
    use_umfpack: bool = True,
    *,
    trans: _Trans = "N",
    rhs_block_size: int = 10,
) -> onp.ArrayND[np.complex128 | Any, _WorkaroundForPyright]: ...

#
@overload  # 2d +c64, 1d or 2d +c64
def spsolve_triangular[ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap,unused-ignore]  # mypy false positive with numpy<2.1
    A: _Sparse2D[_ToC64] | nptc.CanArray[tuple[Any, ...], np.dtype[_ToC64]],
    b: onp.ArrayND[_ToC64, ShapeT],
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.ArrayND[Any, ShapeT]: ...
@overload  # 2d float, 1d or 2d float
def spsolve_triangular[ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap,unused-ignore]  # mypy false positive with numpy<2.1
    A: _ToFloatMat,
    b: onp.ArrayND[_ToFloat, ShapeT],
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # 2d float, 1d float
def spsolve_triangular(
    A: _ToFloatMat,
    b: onp.ToFloatStrict1D,
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d float, 2d float
def spsolve_triangular(
    A: _ToFloatMat,
    b: _ToFloatMatStrict,
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.Array2D[np.float64]: ...
@overload  # 2d complex, 1d or 2d complex
def spsolve_triangular[ShapeT: tuple[int, ...]](  # type: ignore[overload-overlap,unused-ignore]  # mypy false positive with numpy<2.1
    A: _ToComplexMat,
    b: onp.ArrayND[npc.number | np.bool, ShapeT],
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # 2d complex, 1d complex
def spsolve_triangular(
    A: _ToComplexMat,
    b: onp.ToComplexStrict1D,
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d complex, 2d complex
def spsolve_triangular(
    A: _ToComplexMat,
    b: _ToInexactMatStrict,
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.Array2D[np.complex128]: ...
@overload  # 2d inexact, 1d or 2d inexact
def spsolve_triangular(
    A: _ToInexactMat,
    b: _ToInexactMat | onp.ToComplex1D,
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> onp.ArrayND[np.complex128 | Any, _WorkaroundForPyright]: ...

# NOTE: keep in sync with `spilu`
# NOTE: the mypy ignores work around a mypy bug in overload overlap checking
@overload  # float64
def splu(  # type: ignore[overload-overlap]
    A: _ToF64Mat,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.float64]: ...
@overload  # complex128
def splu(  # type: ignore[overload-overlap]
    A: _ToC128Mat,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.complex128]: ...
@overload  # float32
def splu(
    A: _ToF32Mat,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.float32]: ...
@overload  # complex64
def splu(
    A: _ToC64Mat,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.complex64]: ...
@overload  # floating
def splu(
    A: _ToFloatMat,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.float32 | np.float64]: ...
@overload  # complexfloating
def splu(
    A: _ToComplexMat,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.complex64 | np.complex128]: ...
@overload  # unknown
def splu(
    A: _ToInexactMat,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU: ...

# NOTE: keep in sync with `splu`
@overload  # float64
def spilu(  # type: ignore[overload-overlap]
    A: _ToF64Mat,
    drop_tol: onp.ToFloat | None = None,
    fill_factor: onp.ToFloat | None = None,
    drop_rule: str | Sequence[str] | None = None,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.float64]: ...
@overload  # complex128
def spilu(  # type: ignore[overload-overlap]
    A: _ToC128Mat,
    drop_tol: onp.ToFloat | None = None,
    fill_factor: onp.ToFloat | None = None,
    drop_rule: str | Sequence[str] | None = None,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.complex128]: ...
@overload  # float32
def spilu(
    A: _ToF32Mat,
    drop_tol: onp.ToFloat | None = None,
    fill_factor: onp.ToFloat | None = None,
    drop_rule: str | Sequence[str] | None = None,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.float32]: ...
@overload  # complex64
def spilu(
    A: _ToC64Mat,
    drop_tol: onp.ToFloat | None = None,
    fill_factor: onp.ToFloat | None = None,
    drop_rule: str | Sequence[str] | None = None,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.complex64]: ...
@overload  # floating
def spilu(
    A: _ToFloatMat,
    drop_tol: onp.ToFloat | None = None,
    fill_factor: onp.ToFloat | None = None,
    drop_rule: str | Sequence[str] | None = None,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.float32 | np.float64]: ...
@overload  # complexfloating
def spilu(
    A: _ToComplexMat,
    drop_tol: onp.ToFloat | None = None,
    fill_factor: onp.ToFloat | None = None,
    drop_rule: str | Sequence[str] | None = None,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU[np.complex64 | np.complex128]: ...
@overload
def spilu(
    A: _ToInexactMat,
    drop_tol: onp.ToFloat | None = None,
    fill_factor: onp.ToFloat | None = None,
    drop_rule: str | Sequence[str] | None = None,
    permc_spec: _PermcSpec | None = None,
    diag_pivot_thresh: onp.ToFloat | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: Mapping[str, object] | None = None,
) -> SuperLU: ...

#
@overload
@deprecated("is_sptriangular needs sparse and not BSR format. Converting to CSR.", category=SparseEfficiencyWarning)
def is_sptriangular(A: _bsr_base) -> tuple[bool, bool]: ...
@overload
def is_sptriangular(A: _spbase) -> tuple[bool, bool]: ...

#
@overload
@deprecated("spbandwidth needs sparse format not LIL and BSR. Converting to CSR.", category=SparseEfficiencyWarning)
def spbandwidth(A: _bsr_base | _lil_base) -> tuple[int, int]: ...
@overload
def spbandwidth(A: _spbase) -> tuple[int, int]: ...
