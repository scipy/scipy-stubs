from collections.abc import Callable, Iterable
from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import (
    OptimizeResult,
    approx_fprime,
    bracket,
    brent,
    brute,
    check_grad,
    fmin,
    fmin_bfgs,
    fmin_cg,
    fmin_ncg,
    fmin_powell,
    fminbound,
    golden,
    line_search,
    minimize,
    rosen,
    rosen_der,
    rosen_hess,
    rosen_hess_prod,
    show_options,
)
from scipy.sparse import csr_array
from scipy.sparse.linalg import LinearOperator

type _Float = float | np.float64
type _Float1D = onp.Array1D[np.float64]
type _Float2D = onp.Array2D[np.float64]
type _Float3D = onp.Array3D[np.float64]
type _FloatND = onp.ArrayND[np.float64]
type _AllVecs = list[onp.Array1D[np.intp] | _Float1D]
type _WarnFlag = Literal[0, 1, 2, 3, 4]
type _BracketInfo = tuple[_Float, _Float, _Float, _Float, _Float, _Float, int]

_x0: list[float]
_i64: np.int64
_i8_1d: onp.Array1D[np.int8]
_f64_0d: onp.Array0D[np.float64]
_f64_1d: _Float1D
_f64_2d: _Float2D
_f64_3d: onp.Array3D[np.float64]
_f64_nd: _FloatND
_f32_1d: onp.Array1D[np.float32]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]
_f32_2d: onp.Array2D[np.float32]
_c64_1d: onp.Array1D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64, tuple[int, ...]]

def _f(x: _Float1D, /) -> float: ...
def _f_args(x: _Float1D, a: float, /) -> float: ...
def _f_vec(x: _Float1D, /) -> _Float1D: ...
def _f_size1(x: _Float1D, /) -> onp.Array1D[np.float64]: ...
def _f_nd(x: _Float1D, /) -> _FloatND: ...
def _f_or_nd(x: _Float1D, /) -> float | _FloatND: ...
def _f_f32(x: _Float1D, /) -> np.float32: ...
def _f0d(x: float, /) -> float: ...
def _f0d_arr(x: float, /) -> onp.Array0D[np.float64]: ...
def _f0d_or_nd(x: float, /) -> float | _FloatND: ...
def _fprime(x: _Float1D, /) -> _Float1D: ...
def _grad(x: _Float1D, /) -> list[float]: ...
def _hess(x: _Float1D, /) -> list[list[float]]: ...
def _hess_sparse(x: _Float1D, /) -> csr_array[np.float64]: ...
def _hess_linop(x: _Float1D, /) -> LinearOperator[np.float64]: ...
def _extra(alpha: float, x: _Float1D, f: float, g: _Float1D, /) -> np.bool: ...
def _callback(x: _Float1D, /) -> bool: ...

###
# OptimizeResult

assert_type(OptimizeResult(x=_f64_1d, fun=0.0, success=True), OptimizeResult)

_optimize_result: OptimizeResult
_optimize_result.custom = 1

###
# rosen

assert_type(rosen([1.0, 2.0, 3.0]), np.float64)
assert_type(rosen(_i8_1d), np.float64)
assert_type(rosen(_f32_1d), np.float32)
assert_type(rosen(_c64_1d), np.complex64)
assert_type(rosen(_f32_2d), onp.Array1D[np.float32])
assert_type(rosen(_f64_nd), Any)
assert_type(rosen(_c64_nd), onp.ArrayND[np.complex64] | np.complex64)
assert_type(rosen((_f64_2d, _f64_2d)), onp.ArrayND[np.float64] | Any)
assert_type(rosen(_f64_3d), onp.Array2D[np.float64])
assert_type(rosen(_py_f_2d), onp.Array1D[np.float64])
assert_type(rosen(_py_f_3d), onp.Array2D[np.float64])
assert_type(minimize(rosen, _x0, jac=rosen_der).fun, np.float64)

###
# rosen_der

# (the weird shape-type avoids a pyright overload overlap error on `numpy<2.1`)
assert_type(rosen_der([1.0, 2.0, 3.0]), onp.ArrayND[np.float64, tuple[Any, ...] | tuple[int]])
assert_type(rosen_der(_i8_1d), onp.Array1D[np.float64])
assert_type(rosen_der(_f32_1d), onp.Array1D[np.float32])
assert_type(rosen_der(_c64_1d), onp.Array1D[np.complex64])
assert_type(rosen_der(_f32_2d), onp.Array2D[np.float32])

###
# rosen_hess

assert_type(rosen_hess([1.0, 2.0, 3.0]), onp.Array2D[np.float64])
assert_type(rosen_hess(_i8_1d), onp.Array2D[np.float64])
assert_type(rosen_hess(_f32_1d), onp.Array2D[np.float32])
assert_type(rosen_hess(_c64_1d), onp.Array2D[np.complex64])

###
# rosen_hess_prod

assert_type(rosen_hess_prod([1.0, 2.0, 3.0], [1.0, 0.0, 0.0]), onp.Array1D[np.float64])
assert_type(rosen_hess_prod(_i8_1d, _i8_1d), onp.Array1D[np.float64])
assert_type(rosen_hess_prod(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(rosen_hess_prod(_c64_1d, _c64_1d), onp.Array1D[np.complex64])

###
# approx_fprime

assert_type(approx_fprime([1.0, 2.0], _f, _x0), _Float1D)
assert_type(approx_fprime([1.0, 2.0], _f_vec, 1e-8), _Float2D)
assert_type(approx_fprime([1.0, 2.0], _f_f32), _Float1D)
assert_type(approx_fprime([1.0, 2.0], _grad), _Float2D)
assert_type(approx_fprime([1.0, 2.0], _f_nd), _FloatND)
assert_type(approx_fprime([1.0, 2.0], _f_or_nd), _FloatND)

###
# check_grad

assert_type(check_grad(_f, _grad, [1.0, 2.0]), _Float)
assert_type(check_grad(_f_vec, _hess, _x0), _Float)
assert_type(check_grad(_f, _f, [1.0]), _Float)
assert_type(check_grad(_f, _grad, [1.0, 2.0], seed=0), _Float)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# bracket

assert_type(bracket(_f0d), _BracketInfo)
assert_type(bracket(_f0d, xa=0.0, xb=1.0), _BracketInfo)
assert_type(bracket(_f0d, args=()), _BracketInfo)
assert_type(bracket(_f0d_or_nd), _BracketInfo)

###
# brent

assert_type(brent(_f0d), _Float)
assert_type(brent(_f0d, (), None, 1.48e-08, True), tuple[_Float, _Float, int, int])
assert_type(brent(_f0d, full_output=True), tuple[_Float, _Float, int, int])
assert_type(brent(_f0d, brack=[0, 2]), _Float)
assert_type(brent(_f0d, brack=[0, 1, 2]), _Float)
assert_type(brent(_f0d, brack=_f64_1d), _Float)
assert_type(brent(_f0d_arr), _Float)
assert_type(brent(_f0d, maxiter=_i64), _Float)
assert_type(brent(_f0d_or_nd, (), None, 1.48e-08, True), tuple[_Float, _Float, int, int])
assert_type(brent(_f0d_or_nd, full_output=True), tuple[_Float, _Float, int, int])

###
# golden

assert_type(golden(_f0d), _Float)
assert_type(golden(_f0d, (), None, 1e-5, True), tuple[_Float, _Float, int])
assert_type(golden(_f0d, full_output=True), tuple[_Float, _Float, int])
assert_type(golden(_f0d, brack=[0, 2]), _Float)
assert_type(golden(_f0d, brack=_f64_1d), _Float)
assert_type(golden(_f0d_arr), _Float)
assert_type(golden(_f0d_or_nd, (), None, 1e-5, True), tuple[_Float, _Float, int])
assert_type(golden(_f0d_or_nd, full_output=True), tuple[_Float, _Float, int])

###
# fminbound

assert_type(fminbound(_f0d, 0.0, 1.0), _Float)
assert_type(fminbound(_f0d, 0.0, _f64_0d), _Float)
assert_type(fminbound(_f0d, 0.0, 1.0, full_output=True), tuple[_Float, _Float, _WarnFlag, int])
assert_type(fminbound(_f0d_arr, 0.0, 1.0), _Float)
assert_type(fminbound(_f0d_or_nd, 0.0, 1.0, full_output=True), tuple[_Float, _Float, _WarnFlag, int])

###
# brute

_py_f2_1: tuple[tuple[float, float]]
_py_f2_2: tuple[tuple[float, float], tuple[float, float]]
_py_f2_3: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
_py_f2_n: list[tuple[float, float]]

def _finish(func: Callable[..., float], x0: _Float1D, args: tuple[object, ...] = ()) -> tuple[_Float1D, float, int]: ...
def _finish_0d(func: Callable[..., float], x0: float, args: tuple[object, ...] = ()) -> tuple[_Float1D, float, int]: ...
def _mapper(func: Callable[[_Float1D], float], iterable: Iterable[_Float1D]) -> list[float]: ...

assert_type(brute(_f, _py_f2_1), _Float1D)
assert_type(brute(_f, _py_f2_2), _Float1D)
assert_type(brute(_f_size1, _py_f2_1), _Float1D)
assert_type(brute(_f_args, _py_f2_1, args=1.5), _Float1D)
assert_type(brute(_f, _py_f2_1, finish=None), np.float64)
assert_type(brute(_f, _py_f2_1, full_output=True, finish=None), tuple[np.float64, np.float64, _Float1D, _Float1D])
assert_type(brute(_f, _py_f2_2, full_output=True), tuple[_Float1D, np.float64, _Float3D, onp.Array2D[np.float64 | Any]])
assert_type(brute(_f, _py_f2_1, full_output=True), tuple[_Float1D, np.float64, _Float1D, _Float1D])
assert_type(brute(_f, _py_f2_3, full_output=True), tuple[_Float1D, np.float64, _FloatND, onp.ArrayND[np.float64 | Any]])
assert_type(brute(_f, _py_f2_n), _Float1D)
assert_type(brute(_f, _py_f2_n, finish=None), _Float1D | Any)
assert_type(brute(_f, _f64_2d), _Float1D)
assert_type(brute(_f, _f64_2d, Ns=_i64), _Float1D)
assert_type(brute(_f, _f64_2d, finish=None), _Float1D | Any)
assert_type(brute(_f, _py_f2_n, finish=minimize), _Float1D)
assert_type(brute(_f, _py_f2_n, finish=_finish), _Float1D)
assert_type(brute(_f, _py_f2_n, full_output=True), tuple[_Float1D | Any, np.float64, _FloatND, onp.ArrayND[np.float64 | Any]])
assert_type(brute(_f, _f64_2d, full_output=True), tuple[_Float1D | Any, np.float64, _FloatND, onp.ArrayND[np.float64 | Any]])
assert_type(brute(_f, _py_f2_2, finish=None), onp.Array1D[np.float64])
assert_type(brute(_f, _py_f2_1, finish=_finish_0d), _Float1D)
assert_type(brute(_f, _py_f2_2, workers=_mapper), _Float1D)

###
# fmin

assert_type(fmin(_f, _x0), _Float1D)
assert_type(fmin(lambda x: x[0], _x0), _Float1D)
assert_type(fmin(_f_size1, _x0), _Float1D)
assert_type(fmin(_f, _x0, callback=_callback), _Float1D)
assert_type(fmin(_f, _x0, maxiter=_i64, maxfun=_i64), _Float1D)
assert_type(fmin(_f, _x0, retall=True), tuple[_Float1D, _AllVecs])
assert_type(fmin(_f, _x0, full_output=True), tuple[_Float1D, np.float64, int, int, _WarnFlag])
assert_type(fmin(_f, _x0, full_output=True, retall=True), tuple[_Float1D, np.float64, int, int, _WarnFlag, _AllVecs])

###
# fmin_bfgs

assert_type(fmin_bfgs(_f, _x0, _grad), _Float1D)
assert_type(fmin_bfgs(_f, _x0, _f), _Float1D)
assert_type(fmin_bfgs(_f, _x0, retall=True), tuple[_Float1D, _AllVecs])
assert_type(fmin_bfgs(_f, _x0, full_output=True), tuple[_Float1D, _Float, _Float1D, _Float2D, int, int, _WarnFlag])
assert_type(
    fmin_bfgs(_f, _x0, full_output=True, retall=True), tuple[_Float1D, _Float, _Float1D, _Float2D, int, int, _WarnFlag, _AllVecs]
)

###
# fmin_cg

assert_type(fmin_cg(_f, _x0, _grad, epsilon=_x0), _Float1D)
assert_type(fmin_cg(_f, _x0, _f), _Float1D)
assert_type(fmin_cg(_f, _x0, retall=True), tuple[_Float1D, _AllVecs])
assert_type(fmin_cg(_f, _x0, full_output=True), tuple[_Float1D, _Float, int, int, _WarnFlag])
assert_type(fmin_cg(_f, _x0, full_output=True, retall=True), tuple[_Float1D, _Float, int, int, _WarnFlag, _AllVecs])

###
# fmin_ncg

assert_type(fmin_ncg(_f, _x0, _grad, fhess=_hess, epsilon=_x0), _Float1D)
assert_type(fmin_ncg(_f, _x0, _f), _Float1D)
assert_type(fmin_ncg(_f, _x0, _grad, fhess=_hess_sparse), _Float1D)
assert_type(fmin_ncg(_f, _x0, _grad, fhess=_hess_linop), _Float1D)
assert_type(fmin_ncg(_f, _x0, _fprime, retall=True), tuple[_Float1D, _AllVecs])
assert_type(fmin_ncg(_f, _x0, _fprime, full_output=True), tuple[_Float1D, _Float, int, int, int, _WarnFlag])
assert_type(
    fmin_ncg(_f, _x0, _fprime, full_output=True, retall=True), tuple[_Float1D, _Float, int, int, int, _WarnFlag, _AllVecs]
)
assert_type(fmin_ncg(_f, _x0, _fprime, fhess_p=rosen_hess_prod), _Float1D)
assert_type(fmin_ncg(_f, _x0, _fprime, fhess_p=lambda x, p: x * p), _Float1D)

###
# fmin_powell

assert_type(fmin_powell(_f, _x0), _Float1D)
assert_type(fmin_powell(_f, _x0, retall=True), tuple[_Float1D, _AllVecs])
assert_type(fmin_powell(_f, _x0, full_output=True), tuple[_Float1D, _Float, _Float2D, int, int, _WarnFlag])
assert_type(fmin_powell(_f, _x0, full_output=True, retall=True), tuple[_Float1D, _Float, _Float2D, int, int, _WarnFlag, _AllVecs])

###
# show_options

assert_type(show_options(), None)
assert_type(show_options(None, None, False), str)
assert_type(show_options(disp=False), str)
assert_type(show_options("root_scalar", "brentq"), None)

###
# line_search

assert_type(
    line_search(_f, _fprime, _f64_1d, _f64_1d, _f64_1d), tuple[_Float | None, int, int, _Float | None, _Float, _Float1D | None]
)
assert_type(line_search(_f, _fprime, _f64_1d, _f64_1d)[5], _Float1D | None)
assert_type(line_search(lambda x: x[0], lambda x: x, _f64_1d, _f64_1d)[5], _Float1D | None)
assert_type(line_search(_f, _fprime, _f64_1d, _f64_1d, extra_condition=_extra)[5], _Float1D | None)
assert_type(line_search(_f_or_nd, _fprime, _f64_1d, _f64_1d)[5], _Float1D | None)
