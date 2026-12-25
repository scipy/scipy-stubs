from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.sparse import bsr_array, coo_array, csc_array, csc_matrix, csr_array, csr_matrix, lil_array
from scipy.sparse._base import _spbase
from scipy.sparse.linalg import (
    SuperLU,
    factorized,
    is_sptriangular,
    spbandwidth,
    spilu,
    splu,
    spsolve,
    spsolve_triangular,
    use_solver,  # pyrefly:ignore[deprecated]
)

i16_mat: csc_array[np.int16] | np.ndarray[tuple[int, int], np.dtype[np.int16]]
f32_mat: csc_array[np.float32] | np.ndarray[tuple[int, int], np.dtype[np.float32]]
f64_mat: csc_array[np.float64] | np.ndarray[tuple[int, int], np.dtype[np.float64]]
c64_mat: csc_array[np.complex64] | np.ndarray[tuple[int, int], np.dtype[np.complex64]]
c128_mat: csc_array[np.complex128] | np.ndarray[tuple[int, int], np.dtype[np.complex128]]
fc_float_mat: csc_array[np.float32] | csc_array[np.float64]
fc_complex_mat: csc_array[np.complex64] | csc_array[np.complex128]

b_b: onp.Array1D[np.bool]
b_f: onp.Array1D[np.float64]
b_f2d: onp.Array2D[np.float64]
b_f_nd: onp.ArrayND[np.float64]
b_f32: onp.Array1D[np.float32]
b_f32_2d: onp.Array2D[np.float32]
b_c: onp.Array1D[np.complex128]
b_c2d: onp.Array2D[np.complex128]
b_c_nd: onp.ArrayND[np.complex128]
b_c64: onp.Array1D[np.complex64]
b_c64_2d: onp.Array2D[np.complex64]
b_sparse: csc_array[np.float64]
b_sparse_c128: csc_array[np.complex128]
b_sparse_1d: coo_array[np.float64, tuple[int]]
b_sparse_1d_c128: coo_array[np.complex128, tuple[int]]
bsr_: bsr_array
csr_: csr_array
lil_: lil_array

b_csc: csc_array[np.bool]
i16_csc: csc_array[np.int16]
c128_csc: csc_array[np.complex128]
f64_csr: csr_array[np.float64]
f64_csc_mat: csc_matrix[np.float64]
f64_csr_mat: csr_matrix[np.float64]
c128_csc_mat: csc_matrix[np.complex128]
f64_lil: lil_array[np.float64]
f64_spbase: _spbase[np.float64, tuple[int, int]]

drop_rules: list[str]

# use_solver
assert_type(use_solver(useUmfpack=False), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(use_solver(useUmfpack=True), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(use_solver(), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# factorized
solve_f64 = factorized(f64_mat)
assert_type(solve_f64(b_f), onp.Array1D[np.float64])
assert_type(solve_f64(b_f2d), onp.Array2D[np.float64])
assert_type(solve_f64(b_f_nd), onp.ArrayND[np.float64])
assert_type(factorized(f64_mat, use_umfpack=False)(b_f), onp.Array1D[np.float64])

solve_c128 = factorized(c128_mat)
assert_type(solve_c128(b_c), onp.Array1D[np.complex128])
assert_type(solve_c128(b_c2d), onp.Array2D[np.complex128])

solve_f32 = factorized(f32_mat)
assert_type(solve_f32(b_f32), onp.Array1D[np.float32])
assert_type(solve_f32(b_f32_2d), onp.Array2D[np.float32])
assert_type(factorized(b_csc)(b_f32), onp.Array1D[np.float32])

solve_c64 = factorized(c64_mat)
assert_type(solve_c64(b_c64), onp.Array1D[np.complex64])
assert_type(solve_c64(b_c64_2d), onp.Array2D[np.complex64])

# spsolve
assert_subtype[csc_array[np.float64]](spsolve(b_sparse, bsr_))
assert_type(spsolve(b_sparse, b_sparse), csc_array[np.float64])
assert_type(spsolve(i16_csc, b_sparse), csc_array[Any])
assert_type(spsolve(c128_csc, b_sparse), csc_array[np.complex128])
assert_type(spsolve(b_sparse, b_sparse_c128), csc_array[np.complex128])
assert_type(spsolve(f64_csr, b_sparse), csc_array[np.float64])
assert_type(spsolve(f64_csc_mat, b_sparse), csc_matrix[np.float64])
assert_type(spsolve(f64_csr_mat, b_sparse), csc_matrix[np.float64])
assert_type(spsolve(c128_csc_mat, b_sparse), csc_matrix[np.complex128])
assert_type(spsolve(f64_csr_mat, b_sparse_c128), csc_matrix[Any])
assert_type(spsolve(f64_lil, b_sparse), csc_array[np.float64])
assert_type(spsolve(b_f2d, b_sparse), csc_array[np.float64])
assert_type(spsolve(f64_spbase, b_sparse), _spbase[np.float64 | Any, tuple[int, int]])
assert_type(spsolve(b_sparse, b_sparse_1d), coo_array[np.float64, tuple[int]])
assert_type(spsolve(c128_csc, b_sparse_1d), coo_array[np.complex128, tuple[int]])
assert_type(spsolve(b_sparse, b_sparse_1d_c128), coo_array[Any, tuple[int]])
assert_type(spsolve(f64_mat, b_f), onp.Array1D[np.float64])
assert_type(spsolve(f64_mat, b_f2d), onp.Array2D[np.float64])
assert_type(spsolve(f64_mat, b_f_nd), onp.ArrayND[np.float64])
assert_type(spsolve(c128_mat, b_c), onp.Array1D[np.complex128])
assert_type(spsolve(c128_mat, b_c2d), onp.Array2D[np.complex128])
assert_type(spsolve(c128_mat, b_c_nd), onp.ArrayND[np.complex128])
assert_type(spsolve(f64_mat, b_c), onp.ArrayND[np.complex128 | Any, tuple[int, *tuple[Any, ...]] | tuple[Any, ...]])
assert_type(spsolve(f32_mat, b_f32), onp.Array1D[Any])
assert_type(spsolve(f32_mat, b_f), onp.Array1D[np.float64])
assert_type(spsolve(c64_mat, b_f32), onp.Array1D[Any])
assert_type(spsolve(b_sparse, b_sparse, trans="T", rhs_block_size=2), csc_array[np.float64])

# spsolve_triangular
assert_type(spsolve_triangular(f64_mat, b_f), onp.Array1D[np.float64])
assert_type(spsolve_triangular(f64_mat, b_f2d), onp.Array2D[np.float64])
assert_type(spsolve_triangular(f64_mat, b_f_nd), onp.ArrayND[np.float64])
assert_type(spsolve_triangular(c128_mat, b_c), onp.Array1D[np.complex128])
assert_type(spsolve_triangular(c128_mat, b_c2d), onp.Array2D[np.complex128])
assert_type(spsolve_triangular(c128_mat, b_c_nd), onp.ArrayND[np.complex128])
assert_type(spsolve_triangular(f64_mat, b_c), onp.ArrayND[np.complex128 | Any, tuple[int, *tuple[Any, ...]] | tuple[Any, ...]])
assert_type(spsolve_triangular(f32_mat, b_f32), onp.Array1D[Any])
assert_type(spsolve_triangular(f32_mat, b_f), onp.Array1D[np.float64])

# splu
assert_type(splu(i16_mat), SuperLU[np.float64])
assert_type(splu(f32_mat), SuperLU[np.float32])
assert_type(splu(f64_mat), SuperLU[np.float64])
assert_type(splu(c64_mat), SuperLU[np.complex64])
assert_type(splu(c128_mat), SuperLU[np.complex128])
assert_type(splu(fc_float_mat), SuperLU[np.float32 | np.float64])
assert_type(splu(fc_complex_mat), SuperLU[np.complex64 | np.complex128])

# spilu
assert_type(spilu(i16_mat), SuperLU[np.float64])
assert_type(spilu(f32_mat), SuperLU[np.float32])
assert_type(spilu(f64_mat), SuperLU[np.float64])
assert_type(spilu(c64_mat), SuperLU[np.complex64])
assert_type(spilu(c128_mat), SuperLU[np.complex128])
assert_type(spilu(fc_float_mat), SuperLU[np.float32 | np.float64])
assert_type(spilu(fc_complex_mat), SuperLU[np.complex64 | np.complex128])
assert_type(spilu(f64_mat, drop_rule=drop_rules), SuperLU[np.float64])

# SuperLU.solve
lu_f64 = splu(f64_mat)
assert_type(lu_f64.solve(b_f), onp.Array1D[np.float64])
assert_type(lu_f64.solve(b_f2d, "T"), onp.Array2D[np.float64])
assert_type(lu_f64.solve(b_f, trans="H"), onp.Array1D[np.float64])
assert_type(lu_f64.solve(b_b), onp.Array1D[np.float64])

lu_c128 = splu(c128_mat)
assert_type(lu_c128.solve(b_f2d, "T"), onp.Array2D[np.complex128])

# is_sptriangular
assert_type(is_sptriangular(csr_), tuple[bool, bool])
assert_type(is_sptriangular(bsr_), tuple[bool, bool])  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]

# spbandwidth
assert_type(spbandwidth(csr_), tuple[int, int])
assert_type(spbandwidth(bsr_), tuple[int, int])  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
assert_type(spbandwidth(lil_), tuple[int, int])  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
