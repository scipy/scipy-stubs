# type-tests for `linalg/lapack.pyi`

from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.linalg import get_lapack_funcs
from scipy.linalg.blas import _FortranFunction
from scipy.linalg.lapack import (
    cgesvdx,
    cgesvdx_lwork,
    clansb,
    cpbcon,
    ctbcon,
    dgebal,
    dgees,
    dgelsy,
    dgesv,
    dstemr,
    dtgsen_lwork,
    dtrsen_lwork,
    zgesv,
)

_py_i_2d: list[list[int]]
_py_c_2d: list[list[complex]]
_f32: np.float32
_bool_1d: onp.Array1D[np.bool]
_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_c64_2d: onp.Array2D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]

def _select(wr: float, wi: float) -> np.bool: ...

###
# get_lapack_funcs

assert_type(get_lapack_funcs("getrf"), _FortranFunction)
assert_type(get_lapack_funcs(["getrf", "getrs"]), list[_FortranFunction])

###
# cgesvdx
assert_type(cgesvdx(_c64_2d), tuple[onp.Array2D[np.complex64], onp.Array1D[np.float32], onp.Array2D[np.complex64], int, int])

###
# cgesvdx_lwork
assert_type(cgesvdx_lwork(2, 2), tuple[complex, int])

###
# clansb
assert_type(clansb(1, _c64_2d), float)

###
# cpbcon
assert_type(cpbcon(1, _c64_2d, 1.0), tuple[float, int])
assert_type(cpbcon(1, _c64_2d, _f32), tuple[float, int])

###
# ctbcon
assert_type(ctbcon(1, _c64_2d), tuple[float, int])

###
# dgebal
assert_type(dgebal(_py_i_2d), tuple[onp.Array2D[np.float64], int, int, onp.Array1D[np.float64], int])

###
# dgees
assert_type(
    dgees(_select, _f64_2d),
    tuple[
        onp.Array2D[np.float64],
        int,
        onp.Array1D[np.float64],
        onp.Array1D[np.float64],
        onp.Array2D[np.float64],
        onp.Array1D[np.float64],
        int,
    ],
)

###
# dgelsy
assert_type(
    dgelsy(_f64_2d, _f64_2d, _i64_1d, 1e-10, 100),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array1D[np.int32], int, int],
)

###
# dgesv
assert_type(dgesv(_f64_2d, _f64_1d), tuple[onp.Array2D[np.float64], onp.Array1D[np.int32], onp.Array1D[np.float64], int])
assert_type(dgesv(_f64_2d, _f64_2d), tuple[onp.Array2D[np.float64], onp.Array1D[np.int32], onp.Array2D[np.float64], int])
assert_type(dgesv(_i64_2d, _i64_2d), tuple[onp.Array2D[np.float64], onp.Array1D[np.int32], onp.Array2D[np.float64], int])

###
# dstemr
assert_type(
    dstemr(_f64_1d, _f64_1d, 0, 0.0, 1.0, 1, 2, overwrite_e=1), tuple[int, onp.Array1D[np.float64], onp.Array2D[np.float64], int]
)

###
# dtgsen_lwork
assert_type(dtgsen_lwork(_bool_1d, _f64_2d), tuple[float, int, int])

###
# dtrsen_lwork
assert_type(dtrsen_lwork(_bool_1d, _f64_2d), tuple[float, int, int])

###
# zgesv
assert_type(zgesv(_py_c_2d, _c128_1d), tuple[onp.Array2D[np.complex128], onp.Array1D[np.int32], onp.Array1D[np.complex128], int])
