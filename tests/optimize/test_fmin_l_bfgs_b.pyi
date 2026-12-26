from typing import Literal, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.optimize import Bounds, fmin_l_bfgs_b

i64_1d: np.ndarray[tuple[int], np.dtype[np.int64]]
f64_1d: np.ndarray[tuple[int], np.dtype[np.float64]]
_f64_nd: npt.NDArray[np.float64]
_f_2d: list[list[float]]
_bounds: Bounds

def f2(theta: npt.NDArray[np.float64], arg1: npt.NDArray[np.float64], arg2: int) -> float: ...
def g2(theta: npt.NDArray[np.float64], arg1: npt.NDArray[np.float64], arg2: int) -> onp.Array1D[npc.floating]: ...
def f1(theta: npt.NDArray[np.float64], a: float) -> float: ...
def g1(theta: npt.NDArray[np.float64], a: float) -> list[float]: ...
def fg1(theta: npt.NDArray[np.float64], a: float) -> tuple[float, list[float]]: ...
def f0(theta: npt.NDArray[np.float64]) -> float: ...
def f0_nd(theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def g0(theta: npt.NDArray[np.float64]) -> list[float]: ...
def fg0(theta: npt.NDArray[np.float64]) -> tuple[float, list[float]]: ...
def fg0_nd(theta: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

###

res_f2_fprime = fmin_l_bfgs_b(f2, f64_1d, g2, (f64_1d, True))
assert_type(res_f2_fprime[0], np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(res_f2_fprime[1], float)
assert_type(res_f2_fprime[2]["grad"], np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(res_f2_fprime[2]["task"], str)
assert_type(res_f2_fprime[2]["funcalls"], int)
assert_type(res_f2_fprime[2]["nit"], int)
assert_type(res_f2_fprime[2]["warnflag"], Literal[0, 1, 2])

res_f2_approx = fmin_l_bfgs_b(f2, f64_1d, args=(f64_1d, True), approx_grad=True)
assert_type(res_f2_approx[0], np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(res_f2_approx[1], float)

res_f1_list = fmin_l_bfgs_b(f1, f64_1d, args=[2.0], approx_grad=True)
assert_type(res_f1_list[0], np.ndarray[tuple[int], np.dtype[np.float64]])
fmin_l_bfgs_b(f1, f64_1d, g1, [2.0])
fmin_l_bfgs_b(fg1, f64_1d, args=[2.0])

fmin_l_bfgs_b(fg0, f64_1d)
fmin_l_bfgs_b(fg0_nd, f64_1d)
# pyrefly: ignore [no-matching-overload]
fmin_l_bfgs_b(fg0, f64_1d, fprime=g0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
fmin_l_bfgs_b(fg0, f64_1d, (1,))  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]
# pyrefly: ignore [no-matching-overload]
fmin_l_bfgs_b(f0, f64_1d)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
fmin_l_bfgs_b(f0, f64_1d, fprime=g0)
fmin_l_bfgs_b(f0, f64_1d, approx_grad=1)
fmin_l_bfgs_b(f0_nd, f64_1d, fprime=g0)
fmin_l_bfgs_b(f0_nd, f64_1d, approx_grad=True)
fmin_l_bfgs_b(f0, f64_1d, approx_grad=True, bounds=_f_2d)
fmin_l_bfgs_b(f0, f64_1d, approx_grad=True, bounds=_f64_nd)
fmin_l_bfgs_b(f0, f64_1d, approx_grad=True, bounds=_bounds)
fmin_l_bfgs_b(f0, f64_1d, approx_grad=True, bounds=zip(f64_1d, f64_1d, strict=True))
