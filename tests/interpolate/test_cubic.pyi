# type-tests for `interpolate/_cubic.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.interpolate import Akima1DInterpolator, CubicHermiteSpline, CubicSpline, PchipInterpolator, pchip_interpolate

###

_x_1d: onp.Array1D[np.float64]
_y_1d: onp.Array1D[np.float64]
_y_1d_c: onp.Array1D[np.complex128]
_y_2d: onp.Array2D[np.float64]
_y_2d_c: onp.Array2D[np.complex128]
_y_3d: onp.Array3D[np.float64]
_y_3d_c: onp.Array3D[np.complex128]
_y_nd: onp.ArrayND[np.float64]
_y_nd_c: onp.ArrayND[np.complex128]
_y_1d_fc: onp.Array1D[np.float64 | np.complex128]
_pchip_0d_xp: PchipInterpolator[tuple[()], Array]

###
# CubicHermiteSpline

_chs_f = CubicHermiteSpline(_x_1d, _y_1d, _y_1d)
assert_type(_chs_f, CubicHermiteSpline[np.float64, tuple[()]])

_chs_c = CubicHermiteSpline(_x_1d, _y_1d_c, _y_1d_c)
assert_type(_chs_c, CubicHermiteSpline[np.complex128, tuple[()]])

_chs_2d = CubicHermiteSpline(_x_1d, _y_2d, _y_2d)
assert_type(_chs_2d, CubicHermiteSpline[np.float64, tuple[int]])

_chs_nd = CubicHermiteSpline(_x_1d, _y_nd, _y_nd)
assert_type(_chs_nd, CubicHermiteSpline[np.float64])

assert_type(CubicHermiteSpline(_x_1d, _y_2d_c, _y_2d_c), CubicHermiteSpline[np.complex128, tuple[int]])
assert_type(CubicHermiteSpline(_x_1d, _y_3d, _y_3d), CubicHermiteSpline[np.float64])
assert_type(CubicHermiteSpline(_x_1d, _y_3d_c, _y_3d_c), CubicHermiteSpline[np.complex128])
assert_type(CubicHermiteSpline(_x_1d, _y_nd_c, _y_nd_c), CubicHermiteSpline[np.complex128])
assert_type(CubicHermiteSpline(_x_1d, _y_1d_fc, _y_1d_fc), CubicHermiteSpline[Any])

assert_type(CubicHermiteSpline(xp.arange(8.0), xp.arange(8.0), xp.ones(8)), CubicHermiteSpline[Any, tuple[Any, ...], Array])

###
# PchipInterpolator

_pchip = PchipInterpolator(_x_1d, _y_1d)
assert_type(_pchip, PchipInterpolator[tuple[()]])

_pchip_2d = PchipInterpolator(_x_1d, _y_2d)
assert_type(_pchip_2d, PchipInterpolator[tuple[int]])

assert_type(PchipInterpolator(_x_1d, _y_1d, extrapolate="periodic"), PchipInterpolator[tuple[()]])
assert_type(PchipInterpolator(_x_1d, _y_3d), PchipInterpolator)
assert_type(PchipInterpolator(_x_1d, _y_nd), PchipInterpolator)

assert_type(PchipInterpolator(xp.arange(8.0), xp.arange(8.0)), PchipInterpolator[tuple[Any, ...], Array])
assert_type(_pchip_0d_xp(0.5), Array)
assert_type(_pchip_0d_xp.derivative(), PchipInterpolator[tuple[()], Array])

###
# Akima1DInterpolator

_akima = Akima1DInterpolator(_x_1d, _y_1d)
assert_type(_akima, Akima1DInterpolator[tuple[()]])

_akima_makima = Akima1DInterpolator(_x_1d, _y_1d, method="makima")
assert_type(_akima_makima, Akima1DInterpolator[tuple[()]])

assert_type(Akima1DInterpolator(_x_1d, _y_1d, extrapolate="periodic"), Akima1DInterpolator[tuple[()]])
assert_type(Akima1DInterpolator(_x_1d, _y_2d), Akima1DInterpolator[tuple[int]])
assert_type(Akima1DInterpolator(_x_1d, _y_3d), Akima1DInterpolator)
assert_type(Akima1DInterpolator(_x_1d, _y_nd), Akima1DInterpolator)

assert_type(Akima1DInterpolator(xp.arange(8.0), xp.arange(8.0)), Akima1DInterpolator[tuple[Any, ...], Array])

###
# CubicSpline

_cs_f = CubicSpline(_x_1d, _y_1d)
assert_type(_cs_f, CubicSpline[np.float64, tuple[()]])
assert_type(_cs_f(0.5), onp.Array[tuple[()], np.float64])
assert_type(_cs_f.integrate(0.0, 1.0), onp.Array[tuple[()], np.float64])
assert_type(_cs_f.solve(), onp.Array1D[np.float64])
assert_type(_cs_f.roots(), onp.Array1D[np.float64])

_cs_c = CubicSpline(_x_1d, _y_1d_c)
assert_type(_cs_c, CubicSpline[np.complex128, tuple[()]])

_cs_nat = CubicSpline(_x_1d, _y_1d, bc_type="natural")
assert_type(_cs_nat, CubicSpline[np.float64, tuple[()]])

_cs_2d = CubicSpline(_x_1d, _y_2d)
assert_type(_cs_2d, CubicSpline[np.float64, tuple[int]])
assert_type(_cs_2d(0.5), onp.Array1D[np.float64])
assert_type(_cs_2d.solve(), onp.Array1D[np.object_])
assert_type(_cs_2d.roots(), onp.Array1D[np.object_])

_cs_nd = CubicSpline(_x_1d, _y_nd)
assert_type(_cs_nd, CubicSpline[np.float64])
assert_type(_cs_nd.solve(), onp.Array1D[np.float64])

_cs_bc = CubicSpline(_x_1d, _y_1d, bc_type=((1, 0.0), (2, 0.0)))
assert_type(_cs_bc, CubicSpline[np.float64, tuple[()]])

_cs_bc_c = CubicSpline(_x_1d, _y_1d, bc_type=("natural", (1, 1j)))
assert_type(_cs_bc_c, CubicSpline[Any])

_cs_bc_c_2d = CubicSpline(_x_1d, _y_2d, bc_type=("natural", (1, [0, 1j])))
assert_type(_cs_bc_c_2d, CubicSpline[Any])

assert_type(CubicSpline(_x_1d, _y_2d_c), CubicSpline[np.complex128, tuple[int]])
assert_type(CubicSpline(_x_1d, _y_3d), CubicSpline[np.float64])
assert_type(CubicSpline(_x_1d, _y_3d_c), CubicSpline[np.complex128])
assert_type(CubicSpline(_x_1d, _y_nd_c), CubicSpline[np.complex128])

assert_type(CubicSpline(xp.arange(8.0), xp.arange(8.0)), CubicSpline[Any, tuple[Any, ...], Array])
assert_type(
    CubicSpline(xp.arange(8.0), xp.arange(8.0), bc_type=((1, xp.asarray(0.0)), "natural")),
    CubicSpline[Any, tuple[Any, ...], Array],
)

###
# pchip_interpolate

assert_type(pchip_interpolate(_x_1d, _y_1d, 0.5), onp.ArrayND[np.float64])
assert_type(pchip_interpolate(_x_1d, _y_1d, _x_1d), onp.ArrayND[np.float64])
assert_type(pchip_interpolate(_x_1d, _y_1d, _y_2d), onp.ArrayND[np.float64])
assert_type(pchip_interpolate(_x_1d, _y_1d, 0.5, der=[0, 1]), list[onp.ArrayND[np.float64]])
assert_type(pchip_interpolate(xp.arange(5.0), xp.arange(5.0), 0.5), Array)
assert_type(pchip_interpolate(xp.arange(5.0), xp.arange(5.0), 0.5, der=[0, 1]), list[Array])
