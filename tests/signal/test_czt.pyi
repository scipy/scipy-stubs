# type-tests for `signal/_czt.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.signal import CZT, ZoomFFT, czt, czt_points, zoom_fft

###

_i64: np.int64
_f32: np.float32
_c64: np.complex64
_f80: np.float128
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_f80_nd: onp.ArrayND[np.float128]

###

# CZT

_czt_transform = CZT(16)
assert_type(_czt_transform.m, int)
assert_type(_czt_transform.n, int)
assert_type(_czt_transform.points(), onp.Array1D[np.complex128 | Any])
assert_type(_czt_transform(_f64_1d), onp.Array1D[np.complex128 | Any])
assert_type(_czt_transform(_f64_2d), onp.Array2D[np.complex128 | Any])
assert_type(_czt_transform(_f64_3d), onp.Array3D[np.complex128 | Any])
assert_subtype[onp.ArrayND[np.complex128 | Any]](_czt_transform(_f64_nd))
assert_type(_czt_transform(_f80_nd), onp.ArrayND[np.clongdouble])
assert_type(CZT(16, xp=np, device="cpu", dtype=np.complex64), CZT)
assert_type(CZT(_i64, _i64, _c64, _c64), CZT)
assert_type(CZT(_i64, _i64, _f80, _f80), CZT)

# ZoomFFT

_zoom_transform = ZoomFFT(16, 0.5)
assert_type(_zoom_transform(_f64_1d), onp.Array1D[np.complex128 | Any])
assert_type(_zoom_transform(_f64_2d), onp.Array2D[np.complex128 | Any])
assert_type(_zoom_transform(_f64_3d), onp.Array3D[np.complex128 | Any])
assert_subtype[onp.ArrayND[np.complex128 | Any]](_zoom_transform(_f64_nd))
assert_type(_zoom_transform.f1, float | Any)
assert_type(_zoom_transform.f2, float | Any)
assert_type(ZoomFFT(_i64, _f32, _i64, fs=_f32), ZoomFFT)

# czt_points

assert_type(czt_points(16), onp.Array1D[np.complex128])
assert_type(czt_points(16, dtype=np.complex64), onp.Array1D[np.complex64])
assert_type(czt_points(16, xp=xp), Array)
assert_type(czt_points(_i64, _c64, _c64), onp.Array1D[np.complex128])
assert_type(czt_points(_i64, _f80, _f80), onp.Array1D[np.complex128 | Any])

# czt

assert_type(czt(_f64_1d), onp.Array1D[np.complex128])
assert_type(czt(_f64_2d), onp.Array2D[np.complex128])
assert_type(czt(_f64_3d), onp.Array3D[np.complex128])
assert_subtype[onp.ArrayND[np.complex128]](czt(_f64_nd))
assert_type(czt(_f80_nd), onp.ArrayND[np.clongdouble])
assert_type(czt(_f64_1d, _i64, _c64, _c64), onp.Array1D[np.complex128])
assert_type(czt(_f64_1d, _i64, _f80, _f80), onp.ArrayND[np.complex128 | Any])
assert_type(czt(xp.ones(3)), Array)

# zoom_fft

assert_type(zoom_fft(_f64_1d, 0.5), onp.Array1D[np.complex128])
assert_type(zoom_fft(_f64_2d, 0.5), onp.Array2D[np.complex128])
assert_type(zoom_fft(_f64_3d, 0.5), onp.Array3D[np.complex128])
assert_subtype[onp.ArrayND[np.complex128]](zoom_fft(_f64_nd, 0.5))
assert_type(zoom_fft(_f80_nd, 0.5), onp.ArrayND[np.clongdouble])
assert_type(zoom_fft(_f64_1d, _f32, _i64, fs=_f32), onp.Array1D[np.complex128])
assert_type(zoom_fft(xp.ones(3), 0.5), Array)
