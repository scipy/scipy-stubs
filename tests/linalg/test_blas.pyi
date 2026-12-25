# type-tests for `linalg/blas.pyi`

from typing import Literal as L, assert_type

import numpy as np
import optype.numpy as onp

from scipy.linalg import find_best_blas_type, get_blas_funcs
from scipy.linalg.blas import _FortranFunction, crotg, csymv, daxpy, dgemm, dtrsm, sgemm, zgemv, zsymv

_f32: np.float32
_c64: np.complex64

_py_f_1d: list[float]
_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]
_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]

###
# find_best_blas_type

assert_type(
    find_best_blas_type(),
    (
        tuple[L["s"], np.dtype[np.float32], bool]
        | tuple[L["d"], np.dtype[np.float64], bool]
        | tuple[L["c"], np.dtype[np.complex64], bool]
        | tuple[L["z"], np.dtype[np.complex128], bool]
    ),
)

###
# get_blas_funcs

assert_type(get_blas_funcs("gemm", ilp64=False), _FortranFunction)
assert_type(get_blas_funcs("gemm").__name__, str)
assert_type(get_blas_funcs(["gemm", "larf"]), list[_FortranFunction])
assert_type(get_blas_funcs(iter(["gemm"])), list[_FortranFunction] | _FortranFunction)

###
# crotg
assert_type(crotg(_c64, _f32), tuple[complex, complex])

###
# csymv
assert_type(csymv(1j, _c64_2d, _c64_1d), onp.Array1D[np.complex64])

###
# daxpy
assert_type(daxpy(_py_f_1d, _py_f_1d, a=5.0), onp.Array1D[np.float64])

###
# dgemm
assert_type(dgemm(1.0, _f64_2d, _f64_1d), onp.Array2D[np.float64])

###
# dtrsm
assert_type(dtrsm(1, _f64_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(dtrsm(1, _f64_2d, _f64_2d), onp.Array2D[np.float64])

###
# sgemm
assert_type(sgemm(1.0, _f64_2d, _f64_2d), onp.Array2D[np.float32])
assert_type(sgemm(_f32, _f64_2d, _f64_2d, beta=_f32), onp.Array2D[np.float32])

###
# zgemv
assert_type(zgemv(1j, _py_c_2d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(zgemv(1.0, _f64_2d, _f64_1d), onp.Array1D[np.complex128])

###
# zsymv
assert_type(zsymv(1j, _c128_2d, _c128_1d), onp.Array1D[np.complex128])
