from typing import Any, Literal, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from scipy.integrate import solve_bvp
from scipy.interpolate import PPoly

###
# first example from the `solve_bvp` docstring

x: onp.Array1D[np.float64] = ...
y: onp.Array2D[np.float64] = ...

def fun0(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def bc0(ya: npt.NDArray[np.float64], yb: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

res0 = solve_bvp(fun0, bc0, x, y)
assert_type(res0.sol, PPoly[np.float64, tuple[int]])
assert_type(res0.sol(0.5), onp.Array1D[np.float64])
assert_type(res0.x, onp.Array1D[np.float64])
assert_type(res0.y, onp.Array2D[np.float64])
assert_type(res0.yp, onp.Array2D[np.float64])
assert_type(res0.status, Literal[0, 1, 2, 3])

# second example from the `solve_bvp` docstring

def fun1(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def bc1(ya: npt.NDArray[np.float64], yb: npt.NDArray[np.float64], p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

res1 = solve_bvp(fun1, bc1, x, y, p=[6])
assert_type(res1.sol, PPoly[np.float64, tuple[int]])
assert_type(res1.p, onp.Array1D[np.float64] | Any)
assert_type(res1.x, onp.Array1D[np.float64])
assert_type(res1.y, onp.Array2D[np.float64])
assert_type(res1.yp, onp.Array2D[np.float64])

# `fun_jac` and `bc_jac`

_z: onp.Array2D[np.complex128] = ...

def _fun_c128(x: npt.NDArray[np.float64], y: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]: ...
def _bc_c128(ya: npt.NDArray[np.complex128], yb: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]: ...
def _fun_jac0(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> list[list[list[float]]]: ...
def _bc_jac0(ya: npt.NDArray[np.float64], yb: npt.NDArray[np.float64]) -> tuple[list[list[float]], onp.Array2D[np.int64]]: ...
def _fun_jac_c128(x: npt.NDArray[np.float64], y: npt.NDArray[np.complex128]) -> npt.NDArray[np.float64]: ...
def _bc_jac_c128(
    ya: npt.NDArray[np.complex128], yb: npt.NDArray[np.complex128]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]: ...
def _fun_jac1(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], p: npt.NDArray[np.float64]
) -> tuple[list[list[list[float]]], list[list[list[float]]]]: ...

assert_type(solve_bvp(fun0, bc0, x, y, fun_jac=_fun_jac0, bc_jac=_bc_jac0).y, onp.Array2D[np.float64])
assert_type(solve_bvp(fun1, bc1, x, y, p=[6], fun_jac=_fun_jac1).y, onp.Array2D[np.float64])
assert_type(solve_bvp(_fun_c128, _bc_c128, x, _z, fun_jac=_fun_jac_c128, bc_jac=_bc_jac_c128).y, onp.Array2D[np.complex128])

# complex `p` and `S`

_c128_1d: onp.Array1D[np.complex128] = ...

def _fun_p_c128(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.complex128], p: npt.NDArray[np.complex128]
) -> npt.NDArray[np.complex128]: ...
def _bc_p_c128(
    ya: npt.NDArray[np.complex128], yb: npt.NDArray[np.complex128], p: npt.NDArray[np.complex128]
) -> npt.NDArray[np.complex128]: ...
def _fun_jac_p_c128(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.complex128], p: npt.NDArray[np.complex128]
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]: ...

assert_type(solve_bvp(_fun_c128, _bc_c128, x, _z).sol, PPoly[np.complex128, tuple[int]])
assert_type(solve_bvp(_fun_c128, _bc_c128, x, _z, S=_z).y, onp.Array2D[np.complex128])
assert_type(solve_bvp(_fun_p_c128, _bc_p_c128, x, _z, _c128_1d).p, onp.Array1D[np.complex128] | Any)
assert_type(solve_bvp(_fun_p_c128, _bc_p_c128, x, _z, [1j], fun_jac=_fun_jac_p_c128).p, onp.Array1D[np.complex128] | Any)

# array-like `bc` results

def _bc0_list(ya: npt.NDArray[np.float64], yb: npt.NDArray[np.float64]) -> list[np.float64]: ...
def _bc1_list(ya: npt.NDArray[np.float64], yb: npt.NDArray[np.float64], p: npt.NDArray[np.float64]) -> list[np.float64]: ...

assert_type(solve_bvp(fun0, _bc0_list, x, y).y, onp.Array2D[np.float64])
assert_type(solve_bvp(fun1, _bc1_list, x, y, p=[6]).y, onp.Array2D[np.float64])

# array-like `fun` results

def _fun0_list(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> list[npt.NDArray[np.float64]]: ...
def _fun1_list(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], p: npt.NDArray[np.float64]) -> list[list[np.float64]]: ...
def _fun_c128_list(x: npt.NDArray[np.float64], y: npt.NDArray[np.complex128]) -> list[npt.NDArray[np.complex128]]: ...

assert_type(solve_bvp(_fun0_list, bc0, x, y).y, onp.Array2D[np.float64])
assert_type(solve_bvp(_fun1_list, bc1, x, y, p=[6]).y, onp.Array2D[np.float64])
assert_type(solve_bvp(_fun_c128_list, _bc_c128, x, _z).y, onp.Array2D[np.complex128])
