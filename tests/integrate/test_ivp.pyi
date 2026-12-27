from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.integrate import BDF, DOP853, LSODA, RK23, RK45, DenseOutput, OdeSolution, OdeSolver, Radau

###

def _f_f64(t: float, y: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def _f_f64_2d(t: float, y: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def _f_c128(t: float, y: onp.ArrayND[np.complex128]) -> onp.ArrayND[np.complex128]: ...
def _f_f64_list(t: float, y: onp.ArrayND[np.float64]) -> list[float]: ...
def _jac_list(t: float, y: onp.ArrayND[np.float64]) -> list[list[float]]: ...
def _f_c128_list(t: float, y: onp.ArrayND[np.complex128]) -> list[complex]: ...

_f64_nd: onp.ArrayND[np.float64]
_c128_nd: onp.ArrayND[np.complex128]
_any_nd: onp.ArrayND[Any]
_f: float
_f80: np.float128
_py_f_1d: list[float]
_py_c_1d: list[complex]
_rk45: RK45

###
# BDF
assert_type(BDF(_f_f64, 0.0, _f64_nd, 10.0, atol=_f64_nd), BDF[np.float64])
assert_type(BDF(_f_c128, 0.0, _c128_nd, 10.0, atol=_f64_nd), BDF[np.complex128])
assert_type(BDF(_f_c128, 0.0, _c128_nd, 10.0).dense_output(), DenseOutput[np.complex128])
assert_type(BDF(_f_c128, 0.0, _c128_nd, 10.0).y, onp.Array1D[np.complex128])
assert_type(BDF(_f_f64, 0.0, _f64_nd, 10.0).atol, onp.ArrayND[np.float64])
# DOP853
assert_type(DOP853(_f_f64, 0.0, _f64_nd, 10.0, rtol=_f64_nd, atol=_f64_nd), DOP853[np.float64])
assert_type(DOP853(_f_c128, 0.0, _c128_nd, 10.0, rtol=_f64_nd, atol=_f64_nd), DOP853[np.complex128])
assert_type(DOP853(_f_f64_list, 0.0, _py_f_1d, 10.0), DOP853[np.float64])
assert_type(DOP853(_f_c128_list, 0.0, _py_c_1d, 10.0), DOP853[np.complex128])
# RK23
assert_type(RK23(_f_f64, 0.0, _f64_nd, 10.0, rtol=_f64_nd, atol=_f64_nd), RK23[np.float64])
assert_type(RK23(_f_c128, 0.0, _c128_nd, 10.0, rtol=_f64_nd, atol=_f64_nd), RK23[np.complex128])
assert_type(RK23(_f_f64_list, 0.0, _py_f_1d, 10.0), RK23[np.float64])
assert_type(RK23(_f_c128_list, 0.0, _py_c_1d, 10.0), RK23[np.complex128])
# RK45
assert_type(RK45(_f_f64, 0.0, _f64_nd, 10.0, rtol=_f64_nd, atol=_f64_nd), RK45[np.float64])
assert_type(RK45(_f_c128, 0.0, _c128_nd, 10.0, rtol=_f64_nd, atol=_f64_nd), RK45[np.complex128])
assert_type(RK45(_f_f64, 0.0, _f64_nd, 10.0).dense_output(), DenseOutput[np.float64])
assert_type(RK45(_f_c128, 0.0, _c128_nd, 10.0).dense_output(), DenseOutput[np.complex128])
assert_type(RK45(_f_c128, 0.0, _c128_nd, 10.0).y, onp.Array1D[np.complex128])
assert_type(RK45(_f_f64, 0.0, _f64_nd, 10.0).atol, onp.ArrayND[np.float64])
assert_type(_rk45.dense_output(), DenseOutput[np.float64 | Any])
assert_type(RK45(_f_f64, 0.0, _any_nd, 10.0).dense_output(), DenseOutput[np.float64 | Any])
assert_type(RK45(_f_f64_list, 0.0, _py_f_1d, 10.0), RK45[np.float64])
assert_type(RK45(_f_c128_list, 0.0, _py_c_1d, 10.0), RK45[np.complex128])
assert_subtype[OdeSolver](RK45(_f_c128, 0.0, _c128_nd, 10.0))

###
# OdeSolver
assert_type(OdeSolver(_f_f64, 0.0, _f64_nd, 10.0, False), OdeSolver[np.float64])
assert_type(OdeSolver(_f_c128, 0.0, _c128_nd, 10.0, False, support_complex=True), OdeSolver[np.complex128])
assert_type(OdeSolver(_f_f64, 0.0, _f64_nd, 10.0, False).dense_output(), DenseOutput[np.float64])
# LSODA
assert_type(LSODA(_f_f64, 0.0, _f64_nd, 10.0), LSODA)
assert_type(LSODA(_f_f64_list, 0.0, _py_f_1d, 10.0), LSODA)
assert_type(LSODA(_f_f64_list, 0.0, _py_f_1d, 10.0, jac=_jac_list), LSODA)
assert_type(LSODA(_f_f64_2d, 0.0, _f64_nd, 10.0, vectorized=True), LSODA)
# LSODA
assert_type(Radau(_f_f64, 0.0, _f64_nd, 10.0, atol=_f64_nd), Radau)
assert_type(Radau(_f_f64, 0.0, _f64_nd, 10.0).atol, onp.ArrayND[np.float64])
assert_type(Radau(_f_f64_2d, 0.0, _f64_nd, 10.0, vectorized=True), Radau)

###
# DenseOutput
assert_type(DenseOutput(0, 1), DenseOutput[np.float64 | Any])
assert_type(DenseOutput[np.float64](0, 1), DenseOutput[np.float64])
# OdeSolution
_interpolants_f64: list[DenseOutput[np.float64]]
_interpolants_c128: list[DenseOutput[np.complex128]]
assert_type(OdeSolution([0.0, 1.0], _interpolants_f64), OdeSolution[DenseOutput[np.float64]])
assert_type(OdeSolution([0.0, 1.0], _interpolants_c128), OdeSolution[DenseOutput[np.complex128]])
assert_type(OdeSolution([0.0, 1.0], _interpolants_c128)(_f), onp.Array1D[np.complex128])
assert_type(OdeSolution([0.0, 1.0], _interpolants_c128)(_f80), onp.Array1D[np.longdouble])
assert_type(OdeSolution([0.0, 1.0], _interpolants_c128)(_py_f_1d), onp.Array2D[np.complex128])
