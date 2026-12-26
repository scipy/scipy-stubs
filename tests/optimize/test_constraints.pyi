from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint

_ints_1d: list[int]
_ints_2d: list[list[int]]

_floats_1d: list[float]
_floats_2d: list[list[float]]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

###
# Bounds

assert_type(Bounds(0, 1), Bounds[tuple[int], np.int_])
assert_type(Bounds(_ints_1d, _ints_1d), Bounds[tuple[int], np.int_])
assert_type(Bounds(_ints_2d, _ints_2d), Bounds[tuple[Any, ...], np.int_])

assert_type(Bounds(0.0, 1.0), Bounds[tuple[int], np.float64])
assert_type(Bounds(_floats_1d, _floats_1d), Bounds[tuple[int], np.float64])
assert_type(Bounds([0.5, 1.5], [3.5, 4.5]), Bounds[tuple[int], np.float64])
assert_type(Bounds(_floats_2d, _floats_2d), Bounds[tuple[Any, ...], np.float64])
assert_type(Bounds([[0, 1]], [[3, 4.5]]), Bounds[tuple[Any, ...], np.float64])

assert_type(Bounds(_f32_1d, _f32_1d), Bounds[tuple[int], np.float32])
assert_type(Bounds(_f32_1d, _f32_2d), Bounds[tuple[int, int], np.float32])
assert_type(Bounds(_f32_1d, _f32_nd), Bounds[tuple[Any, ...], np.float32])

assert_type(Bounds(_f32_2d, _f32_1d), Bounds[tuple[int, int], np.float32])
assert_type(Bounds(_f32_2d, _f32_2d), Bounds[tuple[int, int], np.float32])
assert_type(Bounds(_f32_2d, _f32_nd), Bounds[tuple[Any, ...], np.float32])

assert_type(Bounds(_f32_nd, _f32_1d), Bounds[tuple[Any, ...], np.float32])
assert_type(Bounds(_f32_nd, _f32_2d), Bounds[tuple[Any, ...], np.float32])
assert_type(Bounds(_f32_nd, _f32_nd), Bounds[tuple[Any, ...], np.float32])

assert_type(Bounds(_f32_1d, _f32_1d).residual(_floats_1d), tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.float64 | Any]])
assert_type(Bounds(_f32_1d, _f32_1d).residual(_f32_1d), tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.float64 | Any]])
assert_type(Bounds(_floats_1d, _floats_1d).residual(_floats_1d), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]])

###
# LinearConstraint

assert_type(LinearConstraint([[1.0, 2.0]], 0.0, 1.0), LinearConstraint)
assert_type(LinearConstraint([[1.0, 2.0]]), LinearConstraint)
assert_subtype[tuple[int, ...]](LinearConstraint(_floats_2d).A.shape)
assert_type(LinearConstraint(_ints_1d, 1, 1), LinearConstraint)

###
# NonlinearConstraint

def _con(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _con_0d(x: onp.Array1D[np.float64]) -> float: ...
def _con_0d_jac(x: onp.Array1D[np.float64]) -> list[float]: ...
def _con_0d_hess(x: onp.Array1D[np.float64], v: onp.Array1D[np.float64]) -> float: ...
def _con_hess(x: onp.Array1D[np.float64], v: onp.Array1D[np.float64]) -> onp.Array2D[np.float64]: ...

_f64_1d: onp.Array1D[np.float64]
_bools_1d: list[bool]

assert_type(NonlinearConstraint(_con, 0.0, 1.5), NonlinearConstraint[float, bool])
assert_type(NonlinearConstraint(_con, 0.0, 1.5).lb, float)
assert_type(NonlinearConstraint(_con, 0.0, 1.5).ub, float)
assert_type(NonlinearConstraint(_con, 0.0, 1.5).keep_feasible, bool)
assert_type(NonlinearConstraint(_con, _f64_1d, _f64_1d).lb, onp.Array1D[np.float64])
assert_type(NonlinearConstraint(_con, 0.0, 1.0, keep_feasible=_bools_1d).keep_feasible, list[bool])
assert_type(NonlinearConstraint(_con, 0.0, _f64_1d).lb, float | onp.Array1D[np.float64])
assert_type(NonlinearConstraint(_con, _f64_1d, 1.0).ub, onp.Array1D[np.float64] | float)
assert_type(NonlinearConstraint(_con, 0.0, _f64_1d, keep_feasible=_bools_1d).keep_feasible, list[bool])
assert_type(NonlinearConstraint(_con_0d, 0.0, 1.5), NonlinearConstraint[float, bool])
assert_type(NonlinearConstraint(_con_0d, 0.0, 1.0, keep_feasible=_bools_1d), NonlinearConstraint[float, list[bool]])
assert_type(NonlinearConstraint(_con_0d, 0.0, 1.5, jac=_con_0d), NonlinearConstraint[float, bool])
assert_type(NonlinearConstraint(_con_0d, 0.0, 1.5, jac=_con_0d_jac), NonlinearConstraint[float, bool])
assert_type(NonlinearConstraint(_con_0d, 0.0, 1.5, hess=_con_0d_hess), NonlinearConstraint[float, bool])
assert_type(NonlinearConstraint(_con, 0.0, 1.5, hess=_con_hess), NonlinearConstraint[float, bool])
assert_type(NonlinearConstraint(_con, 0.0, 1.0, hess=_con_hess, keep_feasible=_bools_1d), NonlinearConstraint[float, list[bool]])

_nlc = NonlinearConstraint(_con, 0.0, 1.5)
_nlc.fun = _con_0d
