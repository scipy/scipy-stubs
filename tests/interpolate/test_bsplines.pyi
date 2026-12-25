from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.interpolate import BSpline, CubicSpline, make_interp_spline, make_lsq_spline, make_smoothing_spline
from scipy.sparse import csr_array

# based on the example from
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html

k: int
_i64: np.int64
t: list[int]
c: list[int]
spl = BSpline(t, c, k)
assert_type(spl, BSpline[np.float64])
assert_type(spl(2.5), onp.ArrayND[np.float64])
assert_type(spl(2.5, _i64), onp.ArrayND[np.float64])
assert_type(spl.derivative(_i64), BSpline[np.float64])
assert_type(spl.antiderivative(_i64), BSpline[np.float64])
assert_type(BSpline.basis_element(t), BSpline[np.float64])
assert_type(BSpline.design_matrix(2.5, t, k), csr_array[np.float64, tuple[int, int]])

c_complex: list[complex]
spl_complex = BSpline(t, c_complex, k)
assert_type(spl_complex, BSpline[np.complex128])
assert_type(spl_complex(2.5), onp.ArrayND[np.complex128])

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
assert_type(_SubBSpline.construct_fast(_f64_1d, _f64_1d, 3), _SubBSpline)

###
# make_lsq_spline

assert_type(make_lsq_spline(_f64_1d, _f64_1d, _f64_1d), BSpline[np.float64])
assert_type(make_lsq_spline(_f64_1d, _c128_1d, _f64_1d), BSpline[np.complex128])
assert_type(make_lsq_spline(_f64_1d, _f64_2d, _f64_1d, clamp_values=(_f64_1d, None)), BSpline[np.float64])
assert_type(make_lsq_spline(_f64_1d, _c128_1d, _f64_1d, clamp_values=(0.0, 1.0)), BSpline[np.complex128])
assert_type(make_lsq_spline(_f64_1d, _f64_1d, _f64_1d, clamp_values=[0.0, None]), BSpline[np.float64])
assert_type(make_lsq_spline(_f64_1d, _f64_c128_1d, _f64_1d, bc_type="periodic"), BSpline[Any])

###
# make_smoothing_spline

assert_type(make_smoothing_spline(_f64_1d, _f64_1d), BSpline[np.float64])
assert_type(make_smoothing_spline(_f64_1d, _f64_2d, t=_f64_1d, axis=1), BSpline[np.float64])
