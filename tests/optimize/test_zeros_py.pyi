from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.optimize import RootResults, bisect, brenth, brentq, newton, ridder, root_scalar, toms748

###

type _RR = RootResults[float | np.float64]

###

def f(x: float) -> float: ...
def fc(x: complex) -> complex: ...
def gc(x: onp.Array1D[np.complex128]) -> onp.Array1D[np.complex128]: ...
def g(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def g2(x: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def gf(x: onp.Array1D[npc.floating]) -> onp.Array1D[npc.floating]: ...
def f0(x: float) -> onp.Array0D[np.float64]: ...
def fn(x: float) -> onp.ArrayND[np.float64]: ...
def fa(x: float, a: float) -> float: ...
def k(x: float) -> tuple[float, float, float]: ...

arr_0d: onp.Array0D[np.float64]
arr_1d: onp.Array1D[np.float64]
arr_2d: onp.Array2D[np.float64]
arr_f32_1d: onp.Array1D[np.float32]
arr_i64_2d: onp.Array2D[np.int64]
arr_c128_1d: onp.Array1D[np.complex128]

###

# bisect
assert_type(bisect(f, 0.0, 1.0), float)
assert_type(bisect(fa, 0.0, 1.0, args=0.5), float)
assert_type(bisect(f, 0.0, arr_0d), float)
assert_type(bisect(f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# ridder
assert_type(ridder(f, 0.0, 1.0), float)
assert_type(ridder(fa, 0.0, 1.0, args=0.5), float)
assert_type(ridder(f, 0.0, arr_0d), float)
assert_type(ridder(f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# brentq
assert_type(brentq(f, 0.0, 1.0), float)
assert_type(brentq(fa, 0.0, 1.0, args=0.5), float)
assert_type(brentq(f, 0.0, arr_0d), float)
assert_type(brentq(f0, 0.0, 1.0), float)
assert_type(brentq(fn, 0.0, 1.0), float)
assert_type(brentq(f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# brenth
assert_type(brenth(f, 0.0, 1.0), float)
assert_type(brenth(fa, 0.0, 1.0, args=0.5), float)
assert_type(brenth(f, 0.0, arr_0d), float)
assert_type(brenth(f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# toms748
assert_type(toms748(f, 0.0, 1.0), float)
assert_type(toms748(fa, 0.0, 1.0, args=(0.5,)), float)
assert_type(toms748(fa, 0.0, 1.0, args=0.5), float)
assert_type(toms748(f, 0.0, 1.0, full_output=True), tuple[float, _RR])

# newton
assert_type(newton(f, 0.5), np.float64 | Any)
assert_type(newton(f, 0.5, full_output=True), tuple[np.float64 | Any, RootResults[np.float64 | Any]])
assert_type(newton(fc, 0.5 + 1j), np.complex128 | Any)
assert_type(newton(fc, 0.5 + 1j, full_output=True), tuple[np.complex128 | Any, RootResults[np.complex128 | Any]])
assert_type(newton(g, arr_1d), onp.Array1D[np.float64])
assert_type(newton(g, arr_1d, full_output=True), tuple[onp.Array1D[np.float64], onp.Array1D[np.bool], onp.Array1D[np.bool]])
assert_type(newton(g2, arr_2d), onp.Array2D[np.float64])
assert_type(newton(g2, arr_2d, full_output=True), tuple[onp.Array2D[np.float64], onp.Array2D[np.bool], onp.Array2D[np.bool]])
assert_type(newton(g, [1.0, 2.0]), onp.Array1D[np.float64])
assert_type(newton(g, (1.0, 2.0)), onp.Array1D[np.float64])
assert_type(newton(g, [1, 2]), onp.Array1D[np.float64])
assert_type(newton(g, [1.0, 2.0], full_output=True), tuple[onp.Array1D[np.float64], onp.Array1D[np.bool], onp.Array1D[np.bool]])
assert_type(newton(lambda x: x, arr_1d, fprime=lambda x: x, fprime2=lambda x: x), onp.Array1D[np.float64])
assert_type(newton(fa, 0.5, args=[1.0]), np.float64 | Any)
assert_type(newton(g, arr_f32_1d), onp.Array1D[np.float64])
assert_type(newton(g2, arr_i64_2d, full_output=True), tuple[onp.Array2D[np.float64], onp.Array2D[np.bool], onp.Array2D[np.bool]])
assert_type(newton(gf, arr_1d), onp.Array1D[np.float64])
assert_type(newton(gc, arr_c128_1d), onp.Array1D[np.complex128])
assert_type(newton(gc, arr_c128_1d, full_output=True)[0], onp.Array1D[np.complex128])

# root_scalar
assert_type(root_scalar(f, bracket=(0.0, 1.0)), RootResults[float])
assert_type(root_scalar(f, bracket=[0, 1]), RootResults[float])
assert_type(root_scalar(fn, bracket=[0, 1]), RootResults[float])
assert_type(root_scalar(f, bracket=arr_1d), RootResults[float])
assert_type(root_scalar(f, bracket=[0.0, arr_0d]), RootResults[float])
assert_type(root_scalar(f, (), "brentq", [0.0, 1.0]), RootResults[float])
assert_type(root_scalar(fa, bracket=[0, 1], args=0.5), RootResults[float])
assert_type(root_scalar(f, bracket=[0, 1], x0=0.5), RootResults[float])
assert_type(root_scalar(f, bracket=[0, 1], fprime=f, x0=0.5), RootResults[float])
assert_type(root_scalar(f, method="secant", x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(f, method="secant", x0=arr_0d), RootResults[np.float64 | Any])
assert_type(root_scalar(f, method="newton", fprime=f, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(k, method="newton", fprime=True, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(f, method="halley", fprime=f, fprime2=f, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(k, method="halley", fprime=True, fprime2=f, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(k, method="halley", fprime=True, fprime2=True, x0=0.5), RootResults[np.float64 | Any])
assert_type(root_scalar(k, method="halley", fprime2=True, x0=0.5), RootResults[np.float64 | Any])
