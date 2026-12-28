from typing import Any, Literal, Never, SupportsIndex, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

__all__ = ["diagsvd", "null_space", "orth", "subspace_angles", "svd", "svdvals"]

###

type _SVD_ND[ScalarT1: np.generic, ScalarT2: np.generic] = tuple[
    onp.ArrayND[ScalarT1],
    onp.ArrayND[ScalarT2],
    onp.ArrayND[ScalarT1],
]  # fmt: skip

type _ToArrayMax2D[PyScalarT, ScalarT: np.generic] = (
    onp.ToArray2D[PyScalarT, ScalarT] | onp.ToArray1D[PyScalarT, ScalarT] | PyScalarT | ScalarT
)

type _LapackDriver = Literal["gesdd", "gesvd"]

# workaround for mypy & pyright's failure to conform to the overload typing specification
type _JustAnyShape = tuple[Never, Never, Never, Never]

###

@overload  # array API
def svd[ArrayT: XPArray](
    a: ArrayT,
    full_matrices: bool = True,
    compute_uv: Literal[True] = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # array API
def svd[ArrayT: XPArray](
    a: ArrayT,
    full_matrices: bool = True,
    *,
    compute_uv: Literal[False],
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> ArrayT: ...
@overload  # nd float64
def svd(
    a: onp.ToArrayND[float, npc.floating80 | npc.floating64 | npc.integer64 | npc.integer32],
    full_matrices: bool = True,
    compute_uv: Literal[True] = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> _SVD_ND[np.float64, np.float64]: ...
@overload  # nd float32
def svd(
    a: onp.CanArrayND[np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool],
    full_matrices: bool = True,
    compute_uv: Literal[True] = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> _SVD_ND[np.float32, np.float32]: ...
@overload  # nd complex128
def svd(
    a: onp.ToArrayND[op.JustComplex, npc.complexfloating128 | npc.complexfloating160],
    full_matrices: bool = True,
    compute_uv: Literal[True] = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> _SVD_ND[np.complex128, np.float64]: ...
@overload  # nd complex64
def svd(
    a: onp.CanArrayND[np.complex64],
    full_matrices: bool = True,
    compute_uv: Literal[True] = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> _SVD_ND[np.complex64, np.float32]: ...
@overload  # nd float64 | complex128, compute_uv=False (keyword)
def svd(
    a: onp.ToArrayND[complex, npc.inexact80 | npc.inexact64 | npc.integer64 | npc.integer32],
    full_matrices: bool = True,
    *,
    compute_uv: Literal[False],
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.ArrayND[np.float64]: ...
@overload  # nd float32 | complex64, compute_uv=False (keyword)
def svd(
    a: onp.CanArrayND[npc.inexact32 | np.float16 | npc.integer16 | npc.integer8 | np.bool],
    full_matrices: bool = True,
    *,
    compute_uv: Literal[False],
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.ArrayND[np.float32]: ...
@overload  # fallback
def svd(
    a: onp.ToComplexND,
    full_matrices: bool = True,
    compute_uv: Literal[True] = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> _SVD_ND[np.float64 | Any, np.float64 | Any]: ...
@overload  # fallback, compute_uv=False (keyword)
def svd(
    a: onp.ToComplexND,
    full_matrices: bool = True,
    *,
    compute_uv: Literal[False],
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.ArrayND[np.float64 | Any]: ...

#
@overload  # array API
def svdvals[ArrayT: XPArray](a: ArrayT, overwrite_a: bool = False, check_finite: bool = True) -> ArrayT: ...
@overload
def svdvals(  # type: ignore[overload-overlap]
    a: onp.ToArrayND[complex, npc.number64 | npc.inexact80 | npc.integer32], overwrite_a: bool = False, check_finite: bool = True
) -> onp.ArrayND[np.float64]: ...
@overload
def svdvals(
    a: onp.ToArrayND[np.float32, npc.inexact32 | npc.number16 | npc.integer8 | np.bool],
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float32]: ...
@overload
def svdvals(a: onp.ToComplexND, overwrite_a: bool = False, check_finite: bool = True) -> onp.ArrayND[np.float64 | np.float32]: ...

#
@overload  # array API
def diagsvd[ArrayT: XPArray](s: ArrayT, M: SupportsIndex, N: SupportsIndex) -> ArrayT: ...
@overload
def diagsvd[ScalarT: npc.number | np.bool](
    s: onp.ToArrayND[ScalarT, ScalarT], M: SupportsIndex, N: SupportsIndex
) -> onp.ArrayND[ScalarT]: ...
@overload
def diagsvd(s: onp.SequenceND[bool], M: SupportsIndex, N: SupportsIndex) -> onp.ArrayND[np.bool]: ...
@overload
def diagsvd(s: onp.SequenceND[op.JustInt], M: SupportsIndex, N: SupportsIndex) -> onp.ArrayND[np.int_]: ...
@overload
def diagsvd(s: onp.SequenceND[op.Just[float]], M: SupportsIndex, N: SupportsIndex) -> onp.ArrayND[np.float64]: ...

#
@overload  # array API
def orth[ArrayT: XPArray](
    A: ArrayT,
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> ArrayT: ...
@overload
def orth(
    A: _ToArrayMax2D[float, npc.floating80 | npc.floating64 | npc.integer64 | npc.integer32],
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[np.float64]: ...
@overload
def orth(
    A: _ToArrayMax2D[op.JustComplex, npc.complexfloating160 | npc.complexfloating128],
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[np.complex128]: ...
@overload
def orth[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToArrayMax2D[InexactT, InexactT],
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[InexactT]: ...
@overload
def orth(
    A: onp.ToComplex2D | onp.ToComplex1D | onp.ToComplex,
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[np.float64 | Any]: ...

#
@overload  # array API
def null_space[ArrayT: XPArray](
    A: ArrayT,
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> ArrayT: ...
@overload
def null_space(
    A: _ToArrayMax2D[float, npc.floating80 | npc.floating64 | npc.integer64 | npc.integer32],
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[np.float64]: ...
@overload
def null_space(
    A: _ToArrayMax2D[op.JustComplex, npc.complexfloating160 | npc.complexfloating128],
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[np.complex128]: ...
@overload
def null_space[InexactT: npc.inexact64 | npc.inexact32](
    A: _ToArrayMax2D[InexactT, InexactT],
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[InexactT]: ...
@overload
def null_space(
    A: onp.ToComplex2D | onp.ToComplex1D | onp.ToComplex,
    rcond: onp.ToFloat | None = None,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver = "gesdd",
) -> onp.Array2D[np.float64 | Any]: ...

#
@overload  # array API
def subspace_angles[ArrayT: XPArray](A: ArrayT, B: XPArray) -> ArrayT: ...
@overload  # ?d +f64  (workaround)
def subspace_angles(  # type: ignore[overload-overlap]  # mypy NBit false positive
    A: onp.ArrayND[npc.number64 | npc.inexact80 | npc.integer32, _JustAnyShape], B: onp.ToComplexND
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d +f64  (workaround)
def subspace_angles(  # type: ignore[overload-overlap]  # mypy NBit false positive
    A: onp.ToComplexND, B: onp.ArrayND[npc.number64 | npc.inexact80 | npc.integer32, _JustAnyShape]
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d +f32  (workaround)
def subspace_angles(
    A: onp.ArrayND[npc.inexact32 | npc.number16 | npc.integer8 | np.bool, _JustAnyShape], B: onp.ToComplex64_ND
) -> onp.ArrayND[np.float32]: ...
@overload  # ?d +f32  (workaround)
def subspace_angles(
    A: onp.ToComplex64_ND, B: onp.ArrayND[npc.inexact32 | npc.number16 | npc.integer8 | np.bool, _JustAnyShape]
) -> onp.ArrayND[np.float32]: ...
@overload
def subspace_angles(  # type: ignore[overload-overlap]
    A: onp.ToArrayStrict2D[complex, npc.number64 | npc.inexact80 | npc.integer32], B: onp.ToComplexStrict2D
) -> onp.Array1D[np.float64]: ...
@overload
def subspace_angles(  # type: ignore[overload-overlap]
    A: onp.ToComplexStrict2D, B: onp.ToArrayStrict2D[complex, npc.number64 | npc.inexact80 | npc.integer32]
) -> onp.Array1D[np.float64]: ...
@overload
def subspace_angles(A: onp.ToComplex64Strict2D, B: onp.ToComplex64Strict2D) -> onp.Array1D[np.float32]: ...
@overload
def subspace_angles(  # type: ignore[overload-overlap]
    A: onp.ToArrayND[complex, npc.number64 | npc.inexact80 | npc.integer32], B: onp.ToComplexND
) -> onp.ArrayND[np.float64]: ...
@overload
def subspace_angles(  # type: ignore[overload-overlap]
    A: onp.ToComplexND, B: onp.ToArrayND[complex, npc.number64 | npc.inexact80 | npc.integer32]
) -> onp.ArrayND[np.float64]: ...
@overload
def subspace_angles(A: onp.ToComplex64_ND, B: onp.ToComplex64_ND) -> onp.ArrayND[np.float32]: ...
@overload  # keep below the N-d overloads to avoid a pyright error on numpy<2.1
def subspace_angles(A: onp.ToComplexStrict2D, B: onp.ToComplexStrict2D) -> onp.Array1D[np.float64 | np.float32]: ...
@overload
def subspace_angles(A: onp.ToComplexND, B: onp.ToComplexND) -> onp.ArrayND[np.float64 | np.float32]: ...
