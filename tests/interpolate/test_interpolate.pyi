# type-tests for `interpolate/_interpolate.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.interpolate import BPoly, BSpline, CubicSpline, NdPPoly, PPoly, interp1d, lagrange  # pyrefly:ignore[deprecated]

###

_i64_1d: onp.Array1D[np.int64]
_f32_1d: onp.Array1D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f80_1d: onp.Array1D[np.float128]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_4d: onp.Array[tuple[int, int, int, int], np.float64]
_f64_nd: onp.ArrayND[np.float64]
_c64_1d: onp.Array1D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_c128_3d: onp.Array3D[np.complex128]
_c128_4d: onp.Array[tuple[int, int, int, int], np.complex128]
_c128_nd: onp.ArrayND[np.complex128]
_f64_c128_2d: onp.Array2D[np.float64 | np.complex128]
_bspline: BSpline[np.float64]
_bpoly: BPoly[np.float64]
_bpoly_c: BPoly[np.complex128, tuple[()]]

###
# PPoly

_ppoly_0d = PPoly(_f64_2d, _f64_1d)
assert_type(_ppoly_0d, PPoly[np.float64, tuple[()]])
assert_type(_ppoly_0d(0.5), onp.Array[tuple[()], np.float64])
assert_type(_ppoly_0d(_f64_1d), onp.ArrayND[np.float64])
assert_type(_ppoly_0d.integrate(0.0, 1.0), onp.Array[tuple[()], np.float64])
assert_type(_ppoly_0d.solve(), onp.Array1D[np.float64])
assert_type(_ppoly_0d.roots(), onp.Array1D[np.float64])

_ppoly_1d = PPoly(_f64_3d, _f64_1d)
assert_type(_ppoly_1d, PPoly[np.float64, tuple[int]])
assert_type(_ppoly_1d(0.5), onp.Array1D[np.float64])
assert_type(_ppoly_1d.integrate(0.0, 1.0), onp.Array1D[np.float64])
assert_type(_ppoly_1d.solve(), onp.Array1D[np.object_])
assert_type(_ppoly_1d.roots(), onp.Array1D[np.object_])

_ppoly_nd = PPoly(_f64_nd, _f64_1d)
assert_type(_ppoly_nd, PPoly[np.float64])
assert_type(_ppoly_nd.solve(), onp.Array1D[np.float64])

_ppoly_c = PPoly(_c128_2d, _f64_1d)
assert_type(_ppoly_c, PPoly[np.complex128, tuple[()]])
assert_type(_ppoly_c(0.5), onp.Array[tuple[()], np.complex128])
assert_type(_ppoly_c.integrate(0.0, 1.0), onp.Array[tuple[()], np.complex128])
# solve and roots raise a `ValueError` for complex-valued coefficients
# pyrefly: ignore [no-matching-overload]
_ppoly_c.solve()  # type: ignore[misc]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
# pyrefly: ignore [no-matching-overload]
_ppoly_c.roots()  # type: ignore[misc]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]

assert_type(PPoly(_c128_3d, _f64_1d), PPoly[np.complex128, tuple[int]])
assert_type(PPoly(_f64_4d, _f64_1d), PPoly[np.float64])
assert_type(PPoly(_c128_4d, _f64_1d), PPoly[np.complex128])
assert_type(PPoly(_c128_nd, _f64_1d), PPoly[np.complex128])
assert_type(PPoly(_f64_c128_2d, _f64_1d), PPoly[Any])

assert_type(PPoly.from_spline(_bspline), PPoly[np.float64])
assert_subtype[PPoly[np.float64 | np.complex128]](PPoly.from_bernstein_basis(_bpoly_c))
assert_type(CubicSpline.from_bernstein_basis(_bpoly), CubicSpline[np.float64])

class _SubPPoly(PPoly[np.float64]): ...

assert_type(_SubPPoly.from_bernstein_basis(_bpoly_c), PPoly[np.complex128, tuple[()]])

###
# BPoly

assert_type(BPoly(_f64_2d, _f64_1d), BPoly[np.float64, tuple[()]])
assert_type(BPoly(_c128_2d, _f64_1d), BPoly[np.complex128, tuple[()]])
assert_type(BPoly(_f64_3d, _f64_1d), BPoly[np.float64, tuple[int]])
assert_type(BPoly(_c128_3d, _f64_1d), BPoly[np.complex128, tuple[int]])
assert_type(BPoly(_f64_4d, _f64_1d), BPoly[np.float64])
assert_type(BPoly(_c128_4d, _f64_1d), BPoly[np.complex128])
assert_type(BPoly(_f64_nd, _f64_1d), BPoly[np.float64])
assert_type(BPoly(_c128_nd, _f64_1d), BPoly[np.complex128])
assert_type(BPoly(_f64_c128_2d, _f64_1d), BPoly[Any])

assert_type(_bpoly(0.5), onp.ArrayND[np.float64])
assert_type(_bpoly.derivative(), BPoly[np.float64])
assert_type(_bpoly.antiderivative(), BPoly[np.float64])
assert_type(_bpoly.integrate(0.0, 1.0), onp.ArrayND[np.float64])
assert_type(BPoly.from_derivatives(_f64_1d, _f64_nd), BPoly[np.float64])
assert_type(BPoly.from_derivatives(_f64_1d, _c128_nd), BPoly[np.complex128])
assert_type(BPoly.from_derivatives(_f64_1d, _f64_c128_2d), BPoly[Any])
assert_subtype[BPoly[np.float64 | np.complex128]](BPoly.from_power_basis(_ppoly_c))

class _SubBPoly(BPoly[np.float64]): ...

assert_type(_SubBPoly.from_power_basis(_ppoly_c), BPoly[np.complex128, tuple[()]])

###
# NdPPoly

_ndppoly: NdPPoly[np.float64]
assert_type(NdPPoly(_f64_2d, (_f64_1d,)), NdPPoly[np.float64])
assert_type(NdPPoly(_c128_2d, (_f64_1d,)), NdPPoly[np.complex128])
assert_type(NdPPoly(_f64_c128_2d, (_f64_1d,)), NdPPoly[Any])
assert_type(NdPPoly.construct_fast(_f64_2d, (_f64_1d,)), NdPPoly[np.float64])
assert_subtype[NdPPoly[np.float64 | np.complex128]](NdPPoly.construct_fast(_c128_2d, (_f64_1d,)))
assert_type(_ndppoly(0.5), onp.ArrayND[np.float64])
assert_type(_ndppoly(0.5, nu=[1]), onp.ArrayND[np.float64])
assert_type(_ndppoly.derivative((1,)), NdPPoly[np.float64])
assert_type(_ndppoly.derivative([1]), NdPPoly[np.float64])
assert_type(_ndppoly.antiderivative((1,)), NdPPoly[np.float64])
assert_type(_ndppoly.antiderivative([1]), NdPPoly[np.float64])
assert_type(_ndppoly.integrate_1d(0.0, 1.0, 0), NdPPoly[np.float64] | Any)
assert_type(_ndppoly.integrate(((0.0, 1.0),)), onp.ArrayND[np.float64])
assert_type(_ndppoly.integrate([(0.0, 1.0)]), onp.ArrayND[np.float64])

class _SubNdPPoly(NdPPoly[np.float64]): ...

assert_type(_SubNdPPoly.construct_fast(_c128_2d, (_f64_1d,)), NdPPoly[np.complex128])

###
# interp1d

_interp1d_f: interp1d
assert_type(interp1d(_f64_1d, _i64_1d), interp1d[np.float64])
assert_type(interp1d(_f64_1d, _f32_1d), interp1d[np.float64])
assert_type(interp1d(_f32_1d, _f32_1d), interp1d[Any])
assert_type(interp1d(_f32_1d, _c64_1d), interp1d[Any])
assert_type(interp1d(_f32_1d, _f32_1d, "cubic"), interp1d[np.float64])
assert_type(interp1d(_f64_1d, _f32_1d, "nearest")(0.5), onp.ArrayND[np.float32])
assert_type(interp1d(_f64_1d, _f64_1d), interp1d[np.float64])
assert_type(interp1d(_f64_1d, _f80_1d), interp1d[np.float128])
assert_type(interp1d(_f64_1d, _c64_1d), interp1d[np.complex128])
assert_type(interp1d(_f64_1d, _c128_1d), interp1d[np.complex128])
assert_type(interp1d(_f64_1d, _f64_1d)(0.5), onp.ArrayND[np.float64])
assert_type(interp1d(_f64_1d, _c128_1d)(0.5), onp.ArrayND[np.complex128])
assert_type(_interp1d_f(0.5), onp.ArrayND[Any])
assert_type(interp1d(_f64_1d, _c128_1d, bounds_error=False, fill_value=(1j, 2j)), interp1d[np.complex128])
_interp1d_f.fill_value = 1j

###
# lagrange

assert_type(lagrange(_f64_1d, _f64_1d), np.poly1d)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
