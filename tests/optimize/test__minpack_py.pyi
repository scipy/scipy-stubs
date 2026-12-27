from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.optimize import curve_fit, fixed_point, fsolve, leastsq
from scipy.optimize._minpack_py import _InfoDictCurveFit, _InfoDictLSQ, _InfoDictSolve

###

type _Float1D = onp.Array1D[np.float64]
type _Float2D = onp.Array2D[np.float64]
type _IERFlag = Literal[1, 2, 3, 4, 5, 6, 7, 8]
type _IERFlagSolve = Literal[0, 1, 2, 3, 4, 5]

_xdata_dict: dict[str, _Float1D]
_lb_ub: list[list[float]]
_p0: float
_maxfev: np.int64
_tol: np.float32
_ex: ThreadPoolExecutor

###

def _func(x: _Float1D, /) -> list[float]: ...
def _func_0d(x: _Float1D, /) -> float: ...
def _model(x: _Float1D, a: float, b: float) -> list[float]: ...
def _model_a(x: _Float1D, a: float) -> list[float]: ...

###
# fsolve

assert_type(fsolve(_func_0d, 1.0), _Float1D)
assert_type(fsolve(lambda x: x**2, 1.0), _Float1D)
assert_type(fsolve(_model_a, [1.0, 2.0], args=1.5), _Float1D)
assert_type(fsolve(_func, [1.0, 2.0], xtol=_tol, maxfev=_maxfev), _Float1D)
assert_type(fsolve(_func, [1.0, 2.0], (), None, True), tuple[_Float1D, _InfoDictSolve, _IERFlagSolve, str])
assert_type(fsolve(_func, [1.0, 2.0], full_output=True), tuple[_Float1D, _InfoDictSolve, _IERFlagSolve, str])

_info: _InfoDictSolve
assert_type(_info["nfev"], int)
assert_type(_info["fjac"], _Float2D)
assert_type(_info.get("njev"), int | None)
assert_type(_info["fvec"], _Float1D | Any)

###
# leastsq

assert_type(leastsq(_func_0d, 1.0), tuple[_Float1D, _IERFlag])
assert_type(leastsq(_func, [1.0, 2.0], (), None, True), tuple[_Float1D, _Float2D | None, _InfoDictLSQ, str, Literal[0, _IERFlag]])
assert_type(
    leastsq(_func, [1.0, 2.0], full_output=True), tuple[_Float1D, _Float2D | None, _InfoDictLSQ, str, Literal[0, _IERFlag]]
)
assert_type(leastsq(_model_a, [1.0, 2.0], args=1.5), tuple[_Float1D, _IERFlag])
assert_type(leastsq(_func, [1.0, 2.0], ftol=_tol, maxfev=_maxfev), tuple[_Float1D, _IERFlag])
assert_type(leastsq(_func, [1.0, 2.0], full_output=True)[2].get("njev"), int | None)

###
# curve_fit, 1-d xdata

assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0]), tuple[_Float1D, _Float2D])
assert_type(
    curve_fit(_model, [1.0, 2.0], [3.0, 4.0], full_output=True), tuple[_Float1D, _Float2D, _InfoDictCurveFit, str, _IERFlag]
)

assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0], full_output=True)[2]["fjac"], _Float2D | Any)

def _model_2d(x: _Float2D, a: float, b: float) -> list[float]: ...

assert_type(curve_fit(_model_2d, [[1.0, 2.0], [3.0, 4.0]], [3.0, 4.0]), tuple[_Float1D, _Float2D])
assert_type(
    curve_fit(_model_2d, [[1.0, 2.0], [3.0, 4.0]], [3.0, 4.0], full_output=True),
    tuple[_Float1D, _Float2D, _InfoDictCurveFit, str, _IERFlag],
)

def _model_dict(x: dict[str, _Float1D], a: float, b: float) -> _Float1D: ...

assert_type(curve_fit(_model_dict, _xdata_dict, [3.0, 4.0]), tuple[_Float1D, _Float2D])
assert_type(
    curve_fit(_model_dict, _xdata_dict, [3.0, 4.0], full_output=True), tuple[_Float1D, _Float2D, _InfoDictCurveFit, str, _IERFlag]
)

def _callback(x: _Float1D, /) -> None: ...
def _rho(z: _Float1D, /) -> _Float2D: ...

assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0], method="trf", loss=_rho), tuple[_Float1D, _Float2D])
assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0], diff_step=1e-6), tuple[_Float1D, _Float2D])
assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0], ftol=_tol, maxfev=_maxfev), tuple[_Float1D, _Float2D])
assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0], method="trf", workers=_ex.map), tuple[_Float1D, _Float2D])
assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0], method="trf", callback=_callback), tuple[_Float1D, _Float2D])
assert_type(curve_fit(_model, [1.0, 2.0], [3.0, 4.0], bounds=_lb_ub), tuple[_Float1D, _Float2D])
assert_type(curve_fit(_model_a, [1.0, 2.0], [3.0, 4.0], _p0), tuple[_Float1D, _Float2D])
assert_type(curve_fit(_model_a, [1.0, 2.0], 0), tuple[_Float1D, _Float2D])

###
# fixed_point

def _fp(x: float, /) -> float: ...
def _fp_f64(x: np.float64, /) -> np.float64: ...
def _fp_c(x: complex, /) -> complex: ...
def _fp_0d_nd(x: float, /) -> float | onp.ArrayND[np.float64]: ...
def _fp_c_0d_nd(x: complex, /) -> complex | onp.ArrayND[np.complex128]: ...
def _fp1d(x: _Float1D, /) -> _Float1D: ...
def _fp1d_c(x: onp.Array1D[np.complex128], /) -> onp.Array1D[np.complex128]: ...
def _fp2d(x: _Float2D, /) -> _Float2D: ...
def _fp2d_c(x: onp.Array2D[np.complex128], /) -> onp.Array2D[np.complex128]: ...
def _fp3d_c(x: onp.Array3D[np.complex128], /) -> onp.Array3D[np.complex128]: ...
def _fp1d_seq(x: _Float1D, /) -> list[float]: ...
def _fp_nd[ArrayT: onp.ArrayND[np.float64]](x: ArrayT, /) -> ArrayT: ...

_x0_2d: _Float2D
_x0_2d_c: onp.Array2D[np.complex128]
_x0_3d: onp.Array3D[np.float64]
_x0_3d_c: onp.Array3D[np.complex128]

# https://github.com/scipy/scipy-stubs/issues/1797
assert_type(fixed_point(_fp, 0.5), onp.Array0D[np.float64])
assert_type(fixed_point(_fp, 0.5, method="del2"), onp.Array0D[np.float64])
assert_type(fixed_point(_fp, 0.5, xtol=_tol, maxiter=_maxfev), onp.Array0D[np.float64])
assert_type(fixed_point(_fp, 0.5, method="iteration"), float)
assert_type(fixed_point(_fp_f64, 0.5, method="iteration"), np.float64)
assert_type(fixed_point(_fp_c, 0.5 + 0j), onp.Array0D[np.complex128])
assert_type(fixed_point(_fp_c, 0.5 + 0j, method="del2"), onp.Array0D[np.complex128])
assert_type(fixed_point(_fp_c, 0.5 + 0j, method="iteration"), complex)
assert_type(fixed_point(_fp_0d_nd, 0.5), onp.Array0D[np.float64])
assert_type(fixed_point(_fp_0d_nd, 0.5, method="iteration"), float | onp.ArrayND[np.float64])
assert_type(fixed_point(_fp_c_0d_nd, 0.5 + 0j), onp.Array0D[np.complex128])
assert_type(fixed_point(_fp_c_0d_nd, 0.5 + 0j, method="iteration"), complex | onp.ArrayND[np.complex128])

assert_type(fixed_point(_fp1d, [0.5, 1.0]), _Float1D)
assert_type(fixed_point(_fp1d_c, [0.5 + 0j, 1.0 + 0j]), onp.Array1D[np.complex128])
assert_type(fixed_point(_fp2d, [[0.5, 1.0], [1.5, 2.0]]), _Float2D)
assert_type(fixed_point(_fp_nd, _x0_2d), _Float2D)
assert_type(fixed_point(_fp_nd, _x0_3d), onp.Array3D[np.float64])
assert_type(fixed_point(_fp2d_c, _x0_2d_c), onp.Array2D[np.complex128])
assert_type(fixed_point(_fp3d_c, _x0_3d_c), onp.Array3D[np.complex128])
fixed_point(_fp1d_seq, [0.5, 1.0])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]
assert_type(fixed_point(xp.cos, xp.asarray(0.5)), Array)
