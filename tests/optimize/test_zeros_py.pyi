from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.optimize import RootResults, bisect, brenth, brentq, newton, ridder, root_scalar, toms748

###

type _RR = RootResults[float | np.float64]

###

def _f(x: float) -> float: ...
def _fc(x: complex) -> complex: ...
def _fc0(x: complex) -> onp.Array0D[np.complex128]: ...
def _gc(x: onp.Array1D[np.complex128]) -> onp.Array1D[np.complex128]: ...
def _g(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _g2(x: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def _gf(x: onp.Array1D[npc.floating]) -> onp.Array1D[npc.floating]: ...
def _f0(x: float) -> onp.Array0D[np.float64]: ...
def _fn(x: float) -> onp.ArrayND[np.float64]: ...
def _fa(x: float, a: float) -> float: ...
def _k(x: float) -> tuple[float, float, float]: ...
def _k0(x: float) -> tuple[onp.Array0D[np.float64], onp.Array0D[np.float64], onp.Array0D[np.float64]]: ...

_f64_0d: onp.Array0D[np.float64]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f32_1d: onp.Array1D[np.float32]
_i64_2d: onp.Array2D[np.int64]
_c128_1d: onp.Array1D[np.complex128]

###

# bisect
assert_type(bisect(_f, 0.0, 1.0), float)
assert_type(bisect(_fa, 0.0, 1.0, args=0.5), float)
assert_type(bisect(_f, 0.0, _f64_0d), float)
assert_type(bisect(_f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# ridder
assert_type(ridder(_f, 0.0, 1.0), float)
assert_type(ridder(_fa, 0.0, 1.0, args=0.5), float)
assert_type(ridder(_f, 0.0, _f64_0d), float)
assert_type(ridder(_f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# brentq
assert_type(brentq(_f, 0.0, 1.0), float)
assert_type(brentq(_fa, 0.0, 1.0, args=0.5), float)
assert_type(brentq(_f, 0.0, _f64_0d), float)
assert_type(brentq(_f0, 0.0, 1.0), float)
assert_type(brentq(_fn, 0.0, 1.0), float)
assert_type(brentq(_f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# brenth
assert_type(brenth(_f, 0.0, 1.0), float)
assert_type(brenth(_fa, 0.0, 1.0, args=0.5), float)
assert_type(brenth(_f, 0.0, _f64_0d), float)
assert_type(brenth(_f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# toms748
assert_type(toms748(_f, 0.0, 1.0), float)
assert_type(toms748(_fa, 0.0, 1.0, args=(0.5,)), float)
assert_type(toms748(_fa, 0.0, 1.0, args=0.5), float)
assert_type(toms748(_f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# newton
assert_type(newton(_f, 0.5), np.float64 | Any)
assert_type(newton(_f, 0.5, full_output=True), tuple[np.float64 | Any, RootResults[np.float64 | Any]])
assert_type(newton(_fc, 0.5 + 1j), np.complex128 | Any)
assert_type(newton(_fc, 0.5 + 1j, full_output=True), tuple[np.complex128 | Any, RootResults[np.complex128 | Any]])
assert_type(newton(_g, _f64_1d), onp.Array1D[np.float64])
assert_type(newton(_g, _f64_1d, full_output=True).root, onp.Array1D[np.float64])
assert_type(newton(_g2, _f64_2d), onp.Array2D[np.float64])
assert_type(newton(_g2, _f64_2d, full_output=True).converged, onp.Array2D[np.bool])
assert_type(newton(_g, [1.0, 2.0]), onp.Array1D[np.float64])
assert_type(newton(_g, (1.0, 2.0)), onp.Array1D[np.float64])
assert_type(newton(_g, [1, 2]), onp.Array1D[np.float64])
assert_type(newton(_g, [1.0, 2.0], full_output=True).zero_der, onp.Array1D[np.bool])
assert_type(newton(lambda x: x, _f64_1d, fprime=lambda x: x, fprime2=lambda x: x), onp.Array1D[np.float64])
assert_type(newton(_fa, 0.5, args=[1.0]), np.float64 | Any)
assert_type(newton(_g, _f32_1d), onp.Array1D[np.float64])
assert_type(newton(_g2, _i64_2d, full_output=True).root, onp.Array2D[np.float64])
assert_type(newton(_gf, _f64_1d), onp.Array1D[np.float64])
assert_type(newton(_gc, _c128_1d), onp.Array1D[np.complex128])
assert_type(newton(_gc, _c128_1d, full_output=True)[0], onp.Array1D[np.complex128])
assert_type(newton(_fc0, 0.5 + 1j), np.complex128 | Any)

# root_scalar
assert_type(root_scalar(_f, bracket=(0.0, 1.0)), RootResults[float])
assert_type(root_scalar(_f, bracket=[0, 1]), RootResults[float])
assert_type(root_scalar(_fn, bracket=[0, 1]), RootResults[float])
assert_type(root_scalar(_f, bracket=_f64_1d), RootResults[float])
assert_type(root_scalar(_f, bracket=[0.0, _f64_0d]), RootResults[float])
assert_type(root_scalar(_f, (), "brentq", [0.0, 1.0]), RootResults[float])
assert_type(root_scalar(_fa, bracket=[0, 1], args=0.5), RootResults[float])
assert_type(root_scalar(_f, bracket=[0, 1], x0=0.5), RootResults[float])
assert_type(root_scalar(_f, bracket=[0, 1], fprime=_f, x0=0.5), RootResults[float])
assert_type(root_scalar(_f, method="secant", x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_f, method="secant", x0=_f64_0d), RootResults[np.float64 | Any])
assert_type(root_scalar(_f, method="newton", fprime=_f, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_k, method="newton", fprime=True, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_f, method="halley", fprime=_f, fprime2=_f, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_k, method="halley", fprime=True, fprime2=_f, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_k, method="halley", fprime=True, fprime2=True, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_k, method="halley", fprime2=True, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_fc, x0=0.5 + 1j), RootResults[np.complex128 | Any])
assert_type(root_scalar(_fc, method="newton", fprime=_fc, x0=0.5 + 1j), RootResults[np.complex128 | Any])
assert_type(root_scalar(_k0, method="newton", fprime=True, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(_k0, method="halley", fprime=True, fprime2=True, x0=0.5), RootResults[np.float64 | Any])
