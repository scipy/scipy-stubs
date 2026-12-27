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

_i16_mat: csc_array[np.int16] | np.ndarray[tuple[int, int], np.dtype[np.int16]]
_f32_mat: csc_array[np.float32] | np.ndarray[tuple[int, int], np.dtype[np.float32]]
_f64_mat: csc_array[np.float64] | np.ndarray[tuple[int, int], np.dtype[np.float64]]
_c64_mat: csc_array[np.complex64] | np.ndarray[tuple[int, int], np.dtype[np.complex64]]
_c128_mat: csc_array[np.complex128] | np.ndarray[tuple[int, int], np.dtype[np.complex128]]
_fc_float_mat: csc_array[np.float32] | csc_array[np.float64]
_fc_complex_mat: csc_array[np.complex64] | csc_array[np.complex128]

_b_b: onp.Array1D[np.bool]
_b_f: onp.Array1D[np.float64]
_b_f2d: onp.Array2D[np.float64]
_b_f_nd: onp.ArrayND[np.float64]
_b_f32: onp.Array1D[np.float32]
_b_f32_2d: onp.Array2D[np.float32]
_b_c: onp.Array1D[np.complex128]
_b_c2d: onp.Array2D[np.complex128]
_b_c_nd: onp.ArrayND[np.complex128]
_b_c64: onp.Array1D[np.complex64]
_b_c64_2d: onp.Array2D[np.complex64]
_b_sparse: csc_array[np.float64]
_b_sparse_c128: csc_array[np.complex128]
_b_sparse_1d: coo_array[np.float64, tuple[int]]
_b_sparse_1d_c128: coo_array[np.complex128, tuple[int]]
_bsr_: bsr_array
_csr_: csr_array
_lil_: lil_array

_b_csc: csc_array[np.bool]
_i16_csc: csc_array[np.int16]
_c128_csc: csc_array[np.complex128]
_f64_csr: csr_array[np.float64]
_f64_csc_mat: csc_matrix[np.float64]
_f64_csr_mat: csr_matrix[np.float64]
_c128_csc_mat: csc_matrix[np.complex128]
_f64_lil: lil_array[np.float64]
_f64_spbase: _spbase[np.float64, tuple[int, int]]

_drop_rules: list[str]
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]

# use_solver
assert_type(use_solver(useUmfpack=False), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(use_solver(useUmfpack=True), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(use_solver(), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# factorized
_solve_f64 = factorized(_f64_mat)
assert_type(_solve_f64(_b_f), onp.Array1D[np.float64])
assert_type(_solve_f64(_b_f2d), onp.Array2D[np.float64])
assert_type(_solve_f64(_b_f_nd), onp.ArrayND[np.float64])
assert_type(factorized(_f64_mat, use_umfpack=False)(_b_f), onp.Array1D[np.float64])

_solve_c128 = factorized(_c128_mat)
assert_type(_solve_c128(_b_c), onp.Array1D[np.complex128])
assert_type(_solve_c128(_b_c2d), onp.Array2D[np.complex128])

_solve_f32 = factorized(_f32_mat)
assert_type(_solve_f32(_b_f32), onp.Array1D[np.float32])
assert_type(_solve_f32(_b_f32_2d), onp.Array2D[np.float32])
assert_type(factorized(_b_csc)(_b_f32), onp.Array1D[np.float32])

_solve_c64 = factorized(_c64_mat)
assert_type(_solve_c64(_b_c64), onp.Array1D[np.complex64])
assert_type(_solve_c64(_b_c64_2d), onp.Array2D[np.complex64])

# spsolve
assert_subtype[csc_array[np.float64]](spsolve(_b_sparse, _bsr_))
assert_type(spsolve(_b_sparse, _b_sparse), csc_array[np.float64])
assert_type(spsolve(_i16_csc, _b_sparse), csc_array[Any])
assert_type(spsolve(_c128_csc, _b_sparse), csc_array[np.complex128])
assert_type(spsolve(_b_sparse, _b_sparse_c128), csc_array[np.complex128])
assert_type(spsolve(_f64_csr, _b_sparse), csc_array[np.float64])
assert_type(spsolve(_f64_csc_mat, _b_sparse), csc_matrix[np.float64])
assert_type(spsolve(_f64_csr_mat, _b_sparse), csc_matrix[np.float64])
assert_type(spsolve(_c128_csc_mat, _b_sparse), csc_matrix[np.complex128])
assert_type(spsolve(_f64_csr_mat, _b_sparse_c128), csc_matrix[Any])
assert_type(spsolve(_f64_lil, _b_sparse), csc_array[np.float64])
assert_type(spsolve(_b_f2d, _b_sparse), csc_array[np.float64])
assert_type(spsolve(_f64_spbase, _b_sparse), _spbase[np.float64 | Any, tuple[int, int]])
assert_type(spsolve(_b_sparse, _b_sparse_1d), coo_array[np.float64, tuple[int]])
assert_type(spsolve(_c128_csc, _b_sparse_1d), coo_array[np.complex128, tuple[int]])
assert_type(spsolve(_b_sparse, _b_sparse_1d_c128), coo_array[Any, tuple[int]])
assert_type(spsolve(_f64_mat, _b_f), onp.Array1D[np.float64])
assert_type(spsolve(_f64_mat, _b_f2d), onp.Array2D[np.float64])
assert_type(spsolve(_f64_mat, _b_f_nd), onp.ArrayND[np.float64])
assert_type(spsolve(_c128_mat, _b_c), onp.Array1D[np.complex128])
assert_type(spsolve(_c128_mat, _b_c2d), onp.Array2D[np.complex128])
assert_type(spsolve(_c128_mat, _b_c_nd), onp.ArrayND[np.complex128])
assert_type(spsolve(_f64_mat, _b_c), onp.ArrayND[np.complex128 | Any, tuple[int, *tuple[Any, ...]] | tuple[Any, ...]])
assert_type(spsolve(_f32_mat, _b_f32), onp.Array1D[Any])
assert_type(spsolve(_f32_mat, _b_f), onp.Array1D[np.float64])
assert_type(spsolve(_c64_mat, _b_f32), onp.Array1D[Any])
assert_type(spsolve(_b_sparse, _b_sparse, trans="T", rhs_block_size=2), csc_array[np.float64])
assert_type(spsolve(_f64_mat, _py_f_1d), onp.Array1D[np.float64])
assert_type(spsolve(_f64_mat, _py_f_2d), onp.Array2D[np.float64])
assert_type(spsolve(_c128_mat, _py_c_1d), onp.Array1D[np.complex128])
assert_type(spsolve(_c128_mat, _py_c_2d), onp.Array2D[np.complex128])

# spsolve_triangular
assert_type(spsolve_triangular(_f64_mat, _b_f), onp.Array1D[np.float64])
assert_type(spsolve_triangular(_f64_mat, _b_f2d), onp.Array2D[np.float64])
assert_type(spsolve_triangular(_f64_mat, _b_f_nd), onp.ArrayND[np.float64])
assert_type(spsolve_triangular(_c128_mat, _b_c), onp.Array1D[np.complex128])
assert_type(spsolve_triangular(_c128_mat, _b_c2d), onp.Array2D[np.complex128])
assert_type(spsolve_triangular(_c128_mat, _b_c_nd), onp.ArrayND[np.complex128])
assert_type(spsolve_triangular(_f64_mat, _b_c), onp.ArrayND[np.complex128 | Any, tuple[int, *tuple[Any, ...]] | tuple[Any, ...]])
assert_type(spsolve_triangular(_f32_mat, _b_f32), onp.Array1D[Any])
assert_type(spsolve_triangular(_f32_mat, _b_f), onp.Array1D[np.float64])
assert_type(spsolve_triangular(_f64_mat, _py_f_1d), onp.Array1D[np.float64])
assert_type(spsolve_triangular(_f64_mat, _py_f_2d), onp.Array2D[np.float64])
assert_type(spsolve_triangular(_c128_mat, _py_c_1d), onp.Array1D[np.complex128])
assert_type(spsolve_triangular(_c128_mat, _py_c_2d), onp.Array2D[np.complex128])

# splu
assert_type(splu(_i16_mat), SuperLU[np.float64])
assert_type(splu(_f32_mat), SuperLU[np.float32])
assert_type(splu(_f64_mat), SuperLU[np.float64])
assert_type(splu(_c64_mat), SuperLU[np.complex64])
assert_type(splu(_c128_mat), SuperLU[np.complex128])
assert_type(splu(_fc_float_mat), SuperLU[np.float32 | np.float64])
assert_type(splu(_fc_complex_mat), SuperLU[np.complex64 | np.complex128])

# spilu
assert_type(spilu(_i16_mat), SuperLU[np.float64])
assert_type(spilu(_f32_mat), SuperLU[np.float32])
assert_type(spilu(_f64_mat), SuperLU[np.float64])
assert_type(spilu(_c64_mat), SuperLU[np.complex64])
assert_type(spilu(_c128_mat), SuperLU[np.complex128])
assert_type(spilu(_fc_float_mat), SuperLU[np.float32 | np.float64])
assert_type(spilu(_fc_complex_mat), SuperLU[np.complex64 | np.complex128])
assert_type(spilu(_f64_mat, drop_rule=_drop_rules), SuperLU[np.float64])

# SuperLU.solve
_lu_f64 = splu(_f64_mat)
assert_type(_lu_f64.solve(_b_f), onp.Array1D[np.float64])
assert_type(_lu_f64.solve(_b_f2d, "T"), onp.Array2D[np.float64])
assert_type(_lu_f64.solve(_b_f, trans="H"), onp.Array1D[np.float64])
assert_type(_lu_f64.solve(_b_b), onp.Array1D[np.float64])

_lu_c128 = splu(_c128_mat)
assert_type(_lu_c128.solve(_b_f2d, "T"), onp.Array2D[np.complex128])

# is_sptriangular
assert_type(is_sptriangular(_csr_), tuple[bool, bool])
assert_type(is_sptriangular(_bsr_), tuple[bool, bool])  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]

# spbandwidth
assert_type(spbandwidth(_csr_), tuple[int, int])
assert_type(spbandwidth(_bsr_), tuple[int, int])  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
assert_type(spbandwidth(_lil_), tuple[int, int])  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
