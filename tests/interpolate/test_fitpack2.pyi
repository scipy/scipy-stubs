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

x: onp.Array1D[np.float64]
y: onp.Array1D[np.float64]
x2d: onp.Array2D[np.float64]
_nd: onp.ArrayND[np.float64]
_k: int
_f32: np.float32
_i64: np.int64
_bbox: onp.Array1D[np.float64]

# UnivariateSpline
us = UnivariateSpline(x, y)
assert_type(us, UnivariateSpline)
assert_type(us(1.0), onp.Array0D[np.float64])
assert_type(us(x), onp.Array1D[np.float64])
assert_type(us(_nd), onp.ArrayND[np.float64])
assert_type(us(x, _i64), onp.Array1D[np.float64])
assert_type(us.get_knots(), onp.Array1D[np.float64])
assert_type(us.get_coeffs(), onp.Array1D[np.float64])
assert_type(us.get_residual(), float)
assert_type(us.roots(), onp.Array1D[np.float64])
assert_type(us.derivatives(0.5), onp.Array1D[np.float64])
assert_type(us.derivative(), UnivariateSpline)
assert_type(us.derivative(_i64), UnivariateSpline)
assert_type(us.antiderivative(), UnivariateSpline)
assert_type(us.antiderivative(_i64), UnivariateSpline)
assert_type(us.integral(0.0, 1.0), float)
assert_type(UnivariateSpline(x, y, k=_k), UnivariateSpline)
assert_type(UnivariateSpline(x, y, bbox=_bbox), UnivariateSpline)
assert_type(UnivariateSpline(x, y, s=_f32), UnivariateSpline)

# InterpolatedUnivariateSpline
ius = InterpolatedUnivariateSpline(x, y)
assert_type(ius, InterpolatedUnivariateSpline)
assert_type(ius(x), onp.Array1D[np.float64])
assert_type(InterpolatedUnivariateSpline(x, y, k=_k), InterpolatedUnivariateSpline)

# LSQUnivariateSpline
lus = LSQUnivariateSpline(x, y, x[2:-2])
assert_type(lus, LSQUnivariateSpline)
assert_type(lus(x), onp.Array1D[np.float64])
assert_type(LSQUnivariateSpline(x, y, x[2:-2], k=_k), LSQUnivariateSpline)

# SmoothBivariateSpline
sbs = SmoothBivariateSpline(x, y, y)
assert_type(sbs, SmoothBivariateSpline)
assert_type(SmoothBivariateSpline(x, y, y, kx=_i64, ky=_i64), SmoothBivariateSpline)
assert_type(sbs(x, y), onp.Array2D[np.float64])
assert_type(sbs(x, y, grid=True), onp.Array2D[np.float64])
assert_type(sbs(x, y, grid=False), onp.Array1D[np.float64])
assert_type(sbs(1.0, 0.5), onp.Array2D[np.float64])
assert_type(sbs(1.0, 0.5, grid=False), onp.Array0D[np.float64])
assert_type(sbs(x, 0.5, grid=False), onp.Array1D[np.float64])
assert_type(sbs(1.0, y, grid=False), onp.Array1D[np.float64])
assert_type(sbs(x2d, x2d, grid=False), onp.ArrayND[np.float64])
assert_type(sbs.ev(x, y), onp.ArrayND[np.float64])
assert_type(sbs.get_knots(), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(sbs.get_coeffs(), onp.Array1D[np.float64])
assert_type(sbs.get_residual(), float)
assert_type(sbs.integral(0.0, 1.0, 0.0, 1.0), float)
assert_type(sbs.tck, tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(sbs.degrees, tuple[int, int])

# LSQBivariateSpline
lbs = LSQBivariateSpline(x, y, y, x[2:-2], x[2:-2])
assert_type(lbs, LSQBivariateSpline)
assert_type(LSQBivariateSpline(x, y, y, x[2:-2], x[2:-2], kx=_i64, ky=_i64), LSQBivariateSpline)
assert_type(lbs(x, y), onp.Array2D[np.float64])
assert_type(lbs(x, y, grid=True), onp.Array2D[np.float64])
assert_type(lbs(x, y, grid=False), onp.Array1D[np.float64])
assert_type(lbs.ev(x, y), onp.ArrayND[np.float64])
assert_type(lbs.tck, tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]])

# RectBivariateSpline
rbs = RectBivariateSpline(x, y, x2d)
assert_type(rbs, RectBivariateSpline)
assert_type(RectBivariateSpline(x, y, x2d, s=_f32), RectBivariateSpline)
assert_type(RectBivariateSpline(x, y, x2d, kx=_i64, ky=_i64, maxit=_i64), RectBivariateSpline)
assert_type(rbs(x, y), onp.Array2D[np.float64])
assert_type(rbs(x, y, grid=True), onp.Array2D[np.float64])
assert_type(rbs(x, y, grid=False), onp.Array1D[np.float64])
assert_type(rbs(_nd, _nd, grid=False), onp.ArrayND[np.float64])
assert_type(rbs(x, y, dx=_i64), onp.Array2D[np.float64])
assert_type(rbs.ev(x, y), onp.ArrayND[np.float64])
assert_type(rbs.ev(x, y, dy=_i64), onp.ArrayND[np.float64])
assert_type(rbs.partial_derivative(_i64, _i64)(x, y), onp.Array2D[np.float64])
assert_type(rbs.tck, tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]])

# BivariateSpline

bvs: BivariateSpline
assert_type(bvs(x, y), onp.Array2D[np.float64])
assert_type(bvs(x, y, grid=True), onp.Array2D[np.float64])
assert_type(bvs(x, y, grid=False), onp.Array1D[np.float64])
assert_type(bvs.ev(x, y), onp.ArrayND[np.float64])
assert_type(bvs.ev(x, 1.0), onp.ArrayND[np.float64])
assert_type(bvs.integral(0.0, 1.0, 0.0, 1.0), float)
assert_type(bvs.get_knots(), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(bvs.get_coeffs(), onp.Array1D[np.float64])
assert_type(bvs.get_residual(), float)

# SmoothSphereBivariateSpline

ssbs = SmoothSphereBivariateSpline(x, y, y)
assert_type(ssbs, SmoothSphereBivariateSpline)
assert_type(ssbs(x, y), onp.ArrayND[np.float64])
assert_type(ssbs(1.0, 1.0), onp.ArrayND[np.float64])
assert_type(ssbs.ev(x, y), onp.ArrayND[np.float64])
assert_type(ssbs.ev(x, 1.0), onp.ArrayND[np.float64])

# LSQSphereBivariateSpline

lsbs = LSQSphereBivariateSpline(x, y, y, x, x)
assert_type(lsbs, LSQSphereBivariateSpline)
assert_type(lsbs(x, y), onp.ArrayND[np.float64])
assert_type(lsbs.ev(x, y), onp.ArrayND[np.float64])

# RectSphereBivariateSpline

rsbs = RectSphereBivariateSpline(x, y, x2d)
assert_type(rsbs, RectSphereBivariateSpline)
assert_type(rsbs(x, y), onp.ArrayND[np.float64])
assert_type(rsbs(x, y, dtheta=_i64), onp.ArrayND[np.float64])
assert_type(rsbs.ev(x, y), onp.ArrayND[np.float64])
assert_type(rsbs.ev(x, y, dphi=_i64), onp.ArrayND[np.float64])
assert_type(RectSphereBivariateSpline(x, y, x2d, pole_values=(None, 1.0)), RectSphereBivariateSpline)
