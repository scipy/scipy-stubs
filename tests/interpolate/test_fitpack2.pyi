from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.interpolate import (
    BivariateSpline,
    InterpolatedUnivariateSpline,
    LSQBivariateSpline,
    LSQSphereBivariateSpline,
    LSQUnivariateSpline,
    RectBivariateSpline,
    RectSphereBivariateSpline,
    SmoothBivariateSpline,
    SmoothSphereBivariateSpline,
    UnivariateSpline,
)

_x: onp.Array1D[np.float64]
_y: onp.Array1D[np.float64]
_x2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]
_k: int
_f32: np.float32
_i64: np.int64
_bbox: onp.Array1D[np.float64]

# UnivariateSpline
_us = UnivariateSpline(_x, _y)
assert_type(_us, UnivariateSpline)
assert_type(_us(1.0), onp.Array0D[np.float64])
assert_type(_us(_x), onp.Array1D[np.float64])
assert_type(_us(_f64_nd), onp.ArrayND[np.float64])
assert_type(_us(_x, _i64), onp.Array1D[np.float64])
assert_type(_us(_py_f_1d), onp.Array1D[np.float64])
assert_type(_us(_py_f_2d), onp.Array2D[np.float64])
assert_type(_us(_py_f_3d), onp.Array3D[np.float64])
assert_type(_us.get_knots(), onp.Array1D[np.float64])
assert_type(_us.get_coeffs(), onp.Array1D[np.float64])
assert_type(_us.get_residual(), float)
assert_type(_us.roots(), onp.Array1D[np.float64])
assert_type(_us.derivatives(0.5), onp.Array1D[np.float64])
assert_type(_us.derivative(), UnivariateSpline)
assert_type(_us.derivative(_i64), UnivariateSpline)
assert_type(_us.antiderivative(), UnivariateSpline)
assert_type(_us.antiderivative(_i64), UnivariateSpline)
assert_type(_us.integral(0.0, 1.0), float)
assert_type(UnivariateSpline(_x, _y, k=_k), UnivariateSpline)
assert_type(UnivariateSpline(_x, _y, bbox=_bbox), UnivariateSpline)
assert_type(UnivariateSpline(_x, _y, s=_f32), UnivariateSpline)

# InterpolatedUnivariateSpline
_ius = InterpolatedUnivariateSpline(_x, _y)
assert_type(_ius, InterpolatedUnivariateSpline)
assert_type(_ius(_x), onp.Array1D[np.float64])
assert_type(InterpolatedUnivariateSpline(_x, _y, k=_k), InterpolatedUnivariateSpline)

# LSQUnivariateSpline
_lus = LSQUnivariateSpline(_x, _y, _x[2:-2])
assert_type(_lus, LSQUnivariateSpline)
assert_type(_lus(_x), onp.Array1D[np.float64])
assert_type(LSQUnivariateSpline(_x, _y, _x[2:-2], k=_k), LSQUnivariateSpline)

# SmoothBivariateSpline
_sbs = SmoothBivariateSpline(_x, _y, _y)
assert_type(_sbs, SmoothBivariateSpline)
assert_type(SmoothBivariateSpline(_x, _y, _y, kx=_i64, ky=_i64), SmoothBivariateSpline)
assert_type(_sbs(_x, _y), onp.Array2D[np.float64])
assert_type(_sbs(_x, _y, grid=True), onp.Array2D[np.float64])
assert_type(_sbs(_x, _y, grid=False), onp.Array1D[np.float64])
assert_type(_sbs(1.0, 0.5), onp.Array2D[np.float64])
assert_type(_sbs(1.0, 0.5, grid=False), onp.Array0D[np.float64])
assert_type(_sbs(_x, 0.5, grid=False), onp.Array1D[np.float64])
assert_type(_sbs(1.0, _y, grid=False), onp.Array1D[np.float64])
assert_type(_sbs(_x2d, _x2d, grid=False), onp.ArrayND[np.float64])
assert_type(_sbs.ev(_x, _y), onp.ArrayND[np.float64])
assert_type(_sbs.get_knots(), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(_sbs.get_coeffs(), onp.Array1D[np.float64])
assert_type(_sbs.get_residual(), float)
assert_type(_sbs.integral(0.0, 1.0, 0.0, 1.0), float)
assert_type(_sbs.tck, tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(_sbs.degrees, tuple[int, int])

# LSQBivariateSpline
_lbs = LSQBivariateSpline(_x, _y, _y, _x[2:-2], _x[2:-2])
assert_type(_lbs, LSQBivariateSpline)
assert_type(LSQBivariateSpline(_x, _y, _y, _x[2:-2], _x[2:-2], kx=_i64, ky=_i64), LSQBivariateSpline)
assert_type(_lbs(_x, _y), onp.Array2D[np.float64])
assert_type(_lbs(_x, _y, grid=True), onp.Array2D[np.float64])
assert_type(_lbs(_x, _y, grid=False), onp.Array1D[np.float64])
assert_type(_lbs.ev(_x, _y), onp.ArrayND[np.float64])
assert_type(_lbs.tck, tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]])

# RectBivariateSpline
_rbs = RectBivariateSpline(_x, _y, _x2d)
assert_type(_rbs, RectBivariateSpline)
assert_type(RectBivariateSpline(_x, _y, _x2d, s=_f32), RectBivariateSpline)
assert_type(RectBivariateSpline(_x, _y, _x2d, kx=_i64, ky=_i64, maxit=_i64), RectBivariateSpline)
assert_type(_rbs(_x, _y), onp.Array2D[np.float64])
assert_type(_rbs(_x, _y, grid=True), onp.Array2D[np.float64])
assert_type(_rbs(_x, _y, grid=False), onp.Array1D[np.float64])
assert_type(_rbs(_f64_nd, _f64_nd, grid=False), onp.ArrayND[np.float64])
assert_type(_rbs(_x, _y, dx=_i64), onp.Array2D[np.float64])
assert_type(_rbs.ev(_x, _y), onp.ArrayND[np.float64])
assert_type(_rbs.ev(_x, _y, dy=_i64), onp.ArrayND[np.float64])
assert_type(_rbs.partial_derivative(_i64, _i64)(_x, _y), onp.Array2D[np.float64])
assert_type(_rbs.tck, tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]])

# BivariateSpline

_bvs: BivariateSpline
assert_type(_bvs(_x, _y), onp.Array2D[np.float64])
assert_type(_bvs(_x, _y, grid=True), onp.Array2D[np.float64])
assert_type(_bvs(_x, _y, grid=False), onp.Array1D[np.float64])
assert_type(_bvs.ev(_x, _y), onp.ArrayND[np.float64])
assert_type(_bvs.ev(_x, 1.0), onp.ArrayND[np.float64])
assert_type(_bvs.integral(0.0, 1.0, 0.0, 1.0), float)
assert_type(_bvs.get_knots(), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(_bvs.get_coeffs(), onp.Array1D[np.float64])
assert_type(_bvs.get_residual(), float)

# SmoothSphereBivariateSpline

_ssbs = SmoothSphereBivariateSpline(_x, _y, _y)
assert_type(_ssbs, SmoothSphereBivariateSpline)
assert_type(_ssbs(_x, _y), onp.ArrayND[np.float64])
assert_type(_ssbs(1.0, 1.0), onp.ArrayND[np.float64])
assert_type(_ssbs.ev(_x, _y), onp.ArrayND[np.float64])
assert_type(_ssbs.ev(_x, 1.0), onp.ArrayND[np.float64])

# LSQSphereBivariateSpline

_lsbs = LSQSphereBivariateSpline(_x, _y, _y, _x, _x)
assert_type(_lsbs, LSQSphereBivariateSpline)
assert_type(_lsbs(_x, _y), onp.ArrayND[np.float64])
assert_type(_lsbs.ev(_x, _y), onp.ArrayND[np.float64])

# RectSphereBivariateSpline

_rsbs = RectSphereBivariateSpline(_x, _y, _x2d)
assert_type(_rsbs, RectSphereBivariateSpline)
assert_type(_rsbs(_x, _y), onp.ArrayND[np.float64])
assert_type(_rsbs(_x, _y, dtheta=_i64), onp.ArrayND[np.float64])
assert_type(_rsbs.ev(_x, _y), onp.ArrayND[np.float64])
assert_type(_rsbs.ev(_x, _y, dphi=_i64), onp.ArrayND[np.float64])
assert_type(RectSphereBivariateSpline(_x, _y, _x2d, pole_values=(None, 1.0)), RectSphereBivariateSpline)
