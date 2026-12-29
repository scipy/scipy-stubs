from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.interpolate import BSpline, CubicSpline, make_interp_spline, make_lsq_spline, make_smoothing_spline
from scipy.sparse import csr_array

# based on the example from
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html

_k: int
_i64: np.int64
_t: list[int]
_c: list[int]
_spl = BSpline(_t, _c, _k)
assert_type(_spl, BSpline[np.float64])
assert_type(_spl.t, onp.Array1D[np.float64])
assert_type(_spl.c, onp.Array[tuple[int, *tuple[Any, ...]], np.float64])
assert_type(_spl.tck, tuple[onp.Array1D[np.float64], onp.Array[tuple[int, *tuple[Any, ...]], np.float64], int])
assert_type(_spl(2.5), onp.ArrayND[np.float64])
assert_type(_spl(2.5, _i64), onp.ArrayND[np.float64])
assert_type(_spl.derivative(_i64), BSpline[np.float64])
assert_type(_spl.antiderivative(_i64), BSpline[np.float64])
assert_type(BSpline.basis_element(_t), BSpline[np.float64])
assert_type(BSpline.design_matrix(2.5, _t, _k), csr_array[np.float64, tuple[int, int]])

_c_f64_c128: onp.Array1D[np.float64 | np.complex128]
assert_type(BSpline(_t, _c_f64_c128, _k), BSpline[Any])

_c_complex: list[complex]
_spl_complex = BSpline(_t, _c_complex, _k)
assert_type(_spl_complex, BSpline[np.complex128])
assert_type(_spl_complex(2.5), onp.ArrayND[np.complex128])

_spl_xp = BSpline(xp.arange(12.0), xp.ones(8), 3)
assert_type(_spl_xp, BSpline[Any, Array])
assert_type(_spl_xp.t, Array)
assert_type(_spl_xp.c, Array)
assert_type(_spl_xp.tck, tuple[Array, Array, int])
assert_type(_spl_xp(4.5), Array)
_spl_xp.c = _spl_xp.c * 2.0
assert_type(_spl_xp.derivative(), BSpline[Any, Array])
assert_type(_spl_xp.integrate(4.0, 5.0), Array)
assert_type(_spl_xp.insert_knot(4.5), BSpline[Any, Array])
assert_type(BSpline.basis_element(xp.arange(5.0)), BSpline[np.float64, Array])
assert_type(BSpline.design_matrix(xp.arange(3.0, 6.0), xp.arange(12.0), 3), csr_array[np.float64, tuple[int, int]])

###
# make_interp_spline

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_c128_1d: onp.Array1D[np.complex128]
_f64_c128_1d: onp.Array1D[np.float64 | np.complex128]
_deriv: list[tuple[int, float]]
_deriv_i64: list[tuple[np.int64, float]]

assert_type(make_interp_spline(_f64_1d, _f64_1d), BSpline[np.float64])
assert_type(make_interp_spline(_f64_1d, _c128_1d), BSpline[np.complex128])
assert_type(make_interp_spline(_f64_1d, _f64_1d, bc_type=(_deriv, "natural")), BSpline[np.float64])
assert_type(make_interp_spline(_f64_1d, _f64_1d, bc_type=(_deriv_i64, "natural")), BSpline[np.float64])
assert_type(make_interp_spline(_f64_1d, _c128_1d, bc_type=(_deriv, "natural")), BSpline[np.complex128])
assert_type(make_interp_spline(_f64_1d, _f64_c128_1d), BSpline[Any])
assert_type(make_interp_spline(xp.arange(8.0), xp.arange(8.0)), BSpline[Any, Array])

###
# BSpline.{from_power_basis,construct_fast}

assert_type(BSpline.from_power_basis(CubicSpline(_f64_1d, _f64_1d)), BSpline[np.float64])
# pyrefly: ignore [assert-type]
assert_type(BSpline.from_power_basis(CubicSpline(_f64_1d, _c128_1d)), BSpline[np.complex128])
assert_type(BSpline.construct_fast(_f64_1d, _f64_1d, 3), BSpline[np.float64])
# pyrefly: ignore [assert-type]
assert_type(BSpline.construct_fast(_f64_1d, _c128_1d, 3), BSpline[np.complex128])

class _SubBSpline(BSpline[np.float64]): ...

assert_type(_SubBSpline.from_power_basis(CubicSpline(_f64_1d, _f64_1d)), _SubBSpline)
assert_type(_SubBSpline.from_power_basis(CubicSpline(_f64_1d, _c128_1d)), BSpline[np.complex128])
assert_type(_SubBSpline.construct_fast(_f64_1d, _f64_1d, 3), _SubBSpline)
assert_type(_SubBSpline.construct_fast(_f64_1d, _c128_1d, 3), BSpline[np.complex128])

assert_type(BSpline.construct_fast(xp.arange(12.0), xp.ones(8), 3), BSpline[Any, Array])

###
# make_lsq_spline

assert_type(make_lsq_spline(_f64_1d, _f64_1d, _f64_1d), BSpline[np.float64])
assert_type(make_lsq_spline(_f64_1d, _c128_1d, _f64_1d), BSpline[np.complex128])
assert_type(make_lsq_spline(_f64_1d, _f64_2d, _f64_1d, clamp_values=(_f64_1d, None)), BSpline[np.float64])
assert_type(make_lsq_spline(_f64_1d, _c128_1d, _f64_1d, clamp_values=(0.0, 1.0)), BSpline[np.complex128])
assert_type(make_lsq_spline(_f64_1d, _f64_1d, _f64_1d, clamp_values=[0.0, None]), BSpline[np.float64])
assert_type(make_lsq_spline(_f64_1d, _f64_c128_1d, _f64_1d, bc_type="periodic"), BSpline[Any])
assert_type(make_lsq_spline(xp.arange(8.0), xp.ones(8), xp.asarray([0.0] * 4 + [7.0] * 4)), BSpline[Any, Array])

###
# make_smoothing_spline

assert_type(make_smoothing_spline(_f64_1d, _f64_1d), BSpline[np.float64])
assert_type(make_smoothing_spline(_f64_1d, _f64_2d, t=_f64_1d, axis=1), BSpline[np.float64])
assert_type(make_smoothing_spline(xp.arange(8.0), xp.arange(8.0)), BSpline[np.float64, Array])
