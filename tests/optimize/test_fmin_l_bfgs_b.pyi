from collections.abc import Callable
from typing import Literal, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.optimize import Bounds, fmin_l_bfgs_b

_f64_1d: np.ndarray[tuple[int], np.dtype[np.float64]]
_f64_nd: npt.NDArray[np.float64]
_py_f_2d: list[list[float]]
_bounds: Bounds
_f_any: Callable[..., float]
_g_any: Callable[..., npt.NDArray[np.float64]]

def _f2(theta: npt.NDArray[np.float64], arg1: npt.NDArray[np.float64], arg2: int) -> float: ...
def _g2(theta: npt.NDArray[np.float64], arg1: npt.NDArray[np.float64], arg2: int) -> onp.Array1D[npc.floating]: ...
def _f1(theta: npt.NDArray[np.float64], a: float) -> float: ...
def _g1(theta: npt.NDArray[np.float64], a: float) -> list[float]: ...
def _fg1(theta: npt.NDArray[np.float64], a: float) -> tuple[float, list[float]]: ...
def _f0(theta: npt.NDArray[np.float64]) -> float: ...
def _f0_opt(theta: npt.NDArray[np.float64], a: float = 1.0) -> float: ...
def _f0_nd(theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def _g0(theta: npt.NDArray[np.float64]) -> list[float]: ...
def _fg0(theta: npt.NDArray[np.float64]) -> tuple[float, list[float]]: ...
def _fg0_float(theta: npt.NDArray[np.float64]) -> tuple[float, float]: ...
def _fg0_nd(theta: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

###

_res_f2_fprime = fmin_l_bfgs_b(_f2, _f64_1d, _g2, (_f64_1d, True))
assert_type(_res_f2_fprime[0], np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(_res_f2_fprime[1], float)
assert_type(_res_f2_fprime[2]["grad"], np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(_res_f2_fprime[2]["task"], str)
assert_type(_res_f2_fprime[2]["funcalls"], int)
assert_type(_res_f2_fprime[2]["nit"], int)
assert_type(_res_f2_fprime[2]["warnflag"], Literal[0, 1, 2])

_res_f2_approx = fmin_l_bfgs_b(_f2, _f64_1d, args=(_f64_1d, True), approx_grad=True)
assert_type(_res_f2_approx[0], np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(_res_f2_approx[1], float)

_res_f1_list = fmin_l_bfgs_b(_f1, _f64_1d, args=[2.0], approx_grad=True)
assert_type(_res_f1_list[0], np.ndarray[tuple[int], np.dtype[np.float64]])
fmin_l_bfgs_b(_f1, _f64_1d, _g1, [2.0])
fmin_l_bfgs_b(_fg1, _f64_1d, args=[2.0])

fmin_l_bfgs_b(_fg0, _f64_1d)
fmin_l_bfgs_b(_fg0_nd, _f64_1d)
# pyrefly: ignore [no-matching-overload]
fmin_l_bfgs_b(_fg0, _f64_1d, fprime=_g0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
fmin_l_bfgs_b(_fg0, _f64_1d, (1,))  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [bad-argument-type]
fmin_l_bfgs_b(_f0, _f64_1d)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
fmin_l_bfgs_b(_f0, _f64_1d, fprime=_g0)
fmin_l_bfgs_b(_f0, _f64_1d, approx_grad=1)
fmin_l_bfgs_b(_f0_nd, _f64_1d, fprime=_g0)
fmin_l_bfgs_b(_f0_nd, _f64_1d, approx_grad=True)
fmin_l_bfgs_b(_f0, _f64_1d, approx_grad=True, bounds=_py_f_2d)
fmin_l_bfgs_b(_f0, _f64_1d, approx_grad=True, bounds=_f64_nd)
fmin_l_bfgs_b(_f0, _f64_1d, approx_grad=True, bounds=_bounds)
fmin_l_bfgs_b(_f0, _f64_1d, approx_grad=True, bounds=zip(_f64_1d, _f64_1d, strict=True))
assert_type(fmin_l_bfgs_b(_f_any, _f64_1d, _g_any)[0], onp.Array1D[np.float64])
assert_type(fmin_l_bfgs_b(_f0_opt, _f64_1d, _g0)[0], onp.Array1D[np.float64])
assert_type(fmin_l_bfgs_b(_f0, 0.5, _f0)[0], onp.Array1D[np.float64])
assert_type(fmin_l_bfgs_b(_fg0_float, 0.5)[0], onp.Array1D[np.float64])
