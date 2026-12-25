from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.special import (
    assoc_legendre_p,
    assoc_legendre_p_all,
    legendre_p,
    legendre_p_all,
    sph_harm_y,
    sph_harm_y_all,
    sph_legendre_p,
    sph_legendre_p_all,
)

###

type _Float1_D = onp.ArrayND[np.float64, onp.AtLeast1D[Any]]
type _Float2_D = onp.ArrayND[np.float64, onp.AtLeast2D[Any]]
type _Float3_D = onp.ArrayND[np.float64, onp.AtLeast3D[Any]]
type _Complex0D = onp.Array0D[np.complex128]
type _Complex2D = onp.Array2D[np.complex128]
type _Complex1_D = onp.ArrayND[np.complex128, onp.AtLeast1D[Any]]
type _Complex3_D = onp.ArrayND[np.complex128, onp.AtLeast3D[Any]]
type _Complex4_D = onp.ArrayND[np.complex128, tuple[int, int, int, int, *tuple[Any, ...]]]
type _Complex5_D = onp.ArrayND[np.complex128, tuple[int, int, int, int, int, *tuple[Any, ...]]]

###

_i: int
_i64: np.int64
_i64_1d: onp.Array1D[np.int64]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]

###

# legendre_p
assert_type(legendre_p(1, 1.0), onp.Array1D[np.float64])
assert_type(legendre_p(_i64, 1.0), onp.Array1D[np.float64])
assert_type(legendre_p(1, np.float32(1.0)), onp.Array1D[np.float32])
assert_type(legendre_p(1, _f64_2d), _Float2_D)
assert_type(legendre_p(1, 1.0, diff_n=True), onp.Array1D[np.float64])
assert_type(legendre_p(1, 1.0, diff_n=1), onp.Array1D[np.float64])
assert_type(legendre_p(1, 1.0, diff_n=_i64), onp.Array1D[np.float64])

# legendre_p_all
assert_type(legendre_p_all(_i64, 1.0), onp.Array2D[np.float64])
assert_type(legendre_p_all(n=_i64, z=np.float32(1.0)), onp.Array2D[np.float32])
assert_type(legendre_p_all(3, np.complex64(1j)), onp.Array2D[np.complex64])
assert_type(legendre_p_all(3, 1.0, diff_n=True), onp.Array2D[np.float64])
assert_type(legendre_p_all(3, 1.0, diff_n=2), onp.Array2D[np.float64])
assert_type(legendre_p_all(3, 1.0, diff_n=_i64), onp.Array2D[np.float64])
assert_type(legendre_p_all(_i64, _f64_1d), _Float3_D)
assert_type(legendre_p_all(3, _f64_2d), _Float3_D)

# assoc_legendre_p
assert_type(assoc_legendre_p(3, 2, 1.0), _Float1_D)
assert_type(assoc_legendre_p(n=3, m=2, z=np.float32(1.0)), onp.ArrayND[np.float32, onp.AtLeast1D[Any]])
assert_type(assoc_legendre_p(3, 2, np.complex64(1j)), onp.ArrayND[np.complex64, onp.AtLeast1D[Any]])
assert_type(assoc_legendre_p(_i64_1d, 2, 1.0), _Float1_D)
assert_type(assoc_legendre_p(3, _i64_1d, _f64_1d), _Float1_D)
assert_type(assoc_legendre_p(3, 2, _f64_2d), _Float1_D)
assert_type(assoc_legendre_p(3, 2, 1.0, branch_cut=3, norm=True, diff_n=1), _Float1_D)
assert_type(assoc_legendre_p(3, 2, _f64_1d, branch_cut=_i64_1d, diff_n=2), _Float1_D)
assert_type(assoc_legendre_p(3, 2, 1.0, diff_n=_i64), _Float1_D)

# assoc_legendre_p_all
assert_type(assoc_legendre_p_all(_i64, _i64, 1.0), onp.Array3D[np.float64])
assert_type(assoc_legendre_p_all(n=_i64, m=_i64, z=np.float32(1.0)), onp.Array3D[np.float32])
assert_type(assoc_legendre_p_all(n=_i64, m=_i64, z=_f64_1d), _Float3_D)
assert_type(assoc_legendre_p_all(3, 2, 1.0, branch_cut=3, norm=True, diff_n=1), onp.Array3D[np.float64])
assert_type(assoc_legendre_p_all(3, 2, np.float64(1.0), branch_cut=2, diff_n=2), onp.Array3D[np.float64])
assert_type(assoc_legendre_p_all(3, 2, 1.0, diff_n=_i64), onp.Array3D[np.float64])

# sph_legendre_p
assert_type(sph_legendre_p(3, 2, 1.0), onp.Array1D[np.float64])
assert_type(sph_legendre_p(_i64, _i64, 1.0), onp.Array1D[np.float64])
assert_type(sph_legendre_p(n=3, m=2, theta=np.float32(1.0)), onp.Array1D[np.float64])
assert_type(sph_legendre_p(n=3, m=2, theta=_f64_1d), _Float2_D)
assert_type(sph_legendre_p(3, 2, 1.0, diff_n=True), onp.Array1D[np.float64])
assert_type(sph_legendre_p(3, 2, 1.0, diff_n=2), onp.Array1D[np.float64])
assert_type(sph_legendre_p(3, 2, 1.0, diff_n=_i64), onp.Array1D[np.float64])

# sph_legendre_p_all
assert_type(sph_legendre_p_all(_i64, _i64, 1.0), onp.Array3D[np.float64])
assert_type(sph_legendre_p_all(n=_i64, m=_i64, theta=np.float32(1.0)), onp.Array3D[np.float32])
assert_type(sph_legendre_p_all(n=_i64, m=_i64, theta=_f64_1d), _Float3_D)
assert_type(sph_legendre_p_all(3, 2, 1.0, diff_n=True), onp.Array3D[np.float64])
assert_type(sph_legendre_p_all(3, 2, 1.0, diff_n=2), onp.Array3D[np.float64])
assert_type(sph_legendre_p_all(3, 2, 1.0, diff_n=_i64), onp.Array3D[np.float64])

# sph_harm_y
assert_type(sph_harm_y(3, 2, 1.0, 2.0), _Complex0D)
assert_type(sph_harm_y(_i64, _i64, 1.0, 2.0), _Complex0D)
assert_type(sph_harm_y(n=3, m=2, theta=np.float32(1.0), phi=np.float32(2.0)), onp.Array0D[np.complex64])
assert_type(sph_harm_y(3, 2, 1.0, _f64_1d), _Complex1_D)
assert_type(sph_harm_y(3, 2, 1.0, 2.0, diff_n=0), _Complex0D)
assert_type(sph_harm_y(3, 2, 1.0, 2.0, diff_n=_i), Any)
assert_type(sph_harm_y(3, 2, 1.0, 2.0, diff_n=_i64), Any)

# sph_harm_y_all
assert_type(sph_harm_y_all(_i64, _i64, 1.0, 2.0), _Complex2D)
assert_type(sph_harm_y_all(n=_i64, m=_i64, theta=np.float32(1.0), phi=np.float32(2.0)), onp.Array2D[np.complex64])
assert_type(sph_harm_y_all(_i64, _i64, 1.0, _f64_1d), _Complex3_D)
assert_type(sph_harm_y_all(_i64, _i64, 1.0, _f64_1d, diff_n=1), tuple[_Complex3_D, _Complex4_D])
assert_type(sph_harm_y_all(_i64, _i64, 1.0, _f64_1d, diff_n=2), tuple[_Complex3_D, _Complex4_D, _Complex5_D])
assert_type(sph_harm_y_all(3, 2, 1.0, 2.0, diff_n=0), _Complex2D)
assert_type(sph_harm_y_all(3, 2, 1.0, 2.0, diff_n=_i), Any)
assert_type(sph_harm_y_all(3, 2, 1.0, 2.0, diff_n=_i64), Any)
