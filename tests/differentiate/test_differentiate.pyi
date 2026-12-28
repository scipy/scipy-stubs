from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.differentiate import derivative, hessian, jacobian
from scipy.differentiate._differentiate import _DerivativeResult0D, _DerivativeResultND, _HessianResult, _JacobianResult

###

_i32_0d: np.int32
_f32_0d: np.float32
_f32_1d: onp.Array1D[np.float32]
_f64_0d: np.float64

_i64_1d: onp.Array1D[np.int64]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_f32_nd: onp.ArrayND[np.float32]

_py_f_1d: list[float]
_f32_1d_list: list[np.float32]
_tolerances: dict[str, float]

def _f_f32_0d(x: np.float32) -> np.float32: ...
def _f_f32_1d(x: onp.Array1D[np.float32]) -> onp.Array1D[np.float32]: ...
def _f_f32_nd(x: onp.ArrayND[np.float32]) -> onp.ArrayND[np.float32]: ...
def _f_f32_nd_0d(x: onp.ArrayND[np.float32]) -> np.float32: ...
def _f_f64_0d(x: np.float64) -> np.float64: ...
def _f_f64_1d(x: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...
def _f_f64_nd(x: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def _f_f64_nd_0d(x: onp.ArrayND[np.float64]) -> np.float64: ...
def _f_f64_nd_nd(x: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def _f_f64_0d_or_1d(x: float | onp.Array1D[np.float64]) -> float | onp.Array1D[np.float64]: ...
def _f_f64_0d_or_nd(x: float | onp.ArrayND[np.float64]) -> float | onp.ArrayND[np.float64]: ...
def _f_f64_0d_arg(x: np.float64, a: float) -> np.float64: ...
def _f_f64_1d_arg(x: onp.Array1D[np.float64], a: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]: ...

###
# derivative

assert_type(derivative(_f_f64_0d, 1.0), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f64_0d, _f64_0d), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f64_0d, _i32_0d), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f32_0d, _f32_0d), _DerivativeResult0D[np.float32])

assert_type(derivative(_f_f64_1d, _f64_1d), _DerivativeResultND[np.float64, tuple[int]])
assert_type(derivative(_f_f64_nd, 1.0, initial_step=_f64_2d), _DerivativeResultND[np.float64, tuple[Any, ...]] | Any)
assert_type(
    derivative(_f_f64_1d, _f64_1d, initial_step=_f64_1d, step_direction=_i64_1d), _DerivativeResultND[np.float64, tuple[int]]
)
assert_type(derivative(_f_f64_0d, 1.0, step_direction=-1.0), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f64_1d, _f64_1d, step_direction=_f64_1d), _DerivativeResultND[np.float64, tuple[int]])

# the dtype follows `x`, not `f`
assert_type(derivative(np.exp, _f64_1d), _DerivativeResultND[np.float64, tuple[int]])
assert_type(derivative(np.exp, _i64_1d), _DerivativeResultND[np.float64, tuple[int]])
assert_type(derivative(np.exp, _py_f_1d), _DerivativeResultND[np.float64, tuple[int]])
assert_type(derivative(np.exp, _f32_1d_list), _DerivativeResultND[np.float32, tuple[Any, ...]])
assert_type(jacobian(np.exp, _f32_1d_list), _JacobianResult[np.float32, tuple[int, *tuple[Any, ...]]])
assert_type(jacobian(np.exp, _f64_1d), _JacobianResult[np.float64, tuple[int, *tuple[Any, ...]]])

assert_type(derivative(_f_f64_0d_arg, 1.0, args=(2.0,)), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f64_0d_arg, 1.0, args=2.0), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f64_1d_arg, _f64_1d, args=2.0), _DerivativeResultND[np.float64, tuple[int]])
assert_subtype[_DerivativeResult0D[np.float64]](derivative(lambda x: x**2, 1.0))
assert_type(derivative(_f_f64_0d, 1.0, tolerances={"atol": 0.1}), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f64_0d, 1.0, tolerances=_tolerances), _DerivativeResult0D[np.float64])
assert_type(
    derivative(
        _f_f64_0d,
        1.0,
        args=(),
        tolerances={"atol": 0.1},
        maxiter=20,
        order=4,
        initial_step=0.1,
        step_factor=1.5,
        step_direction=1,
        preserve_shape=False,
        callback=None,
    ),
    _DerivativeResult0D[np.float64],
)
assert_type(derivative(_f_f32_1d, _f32_1d), _DerivativeResultND[np.float32, tuple[int]])

_res_der_0d = derivative(_f_f64_0d, 1.0)
assert_type(_res_der_0d.success, np.bool)
assert_type(_res_der_0d.status, np.int32)
assert_type(_res_der_0d.nfev, np.int32)
assert_type(_res_der_0d.nit, np.int32)
assert_type(_res_der_0d.x, np.float64)
assert_type(_res_der_0d.df, np.float64)
assert_type(_res_der_0d.error, np.float64)

_res_der_nd = derivative(_f_f64_1d, _f64_1d)
assert_type(_res_der_nd.success, onp.Array1D[np.bool])
assert_type(_res_der_nd.status, onp.Array1D[np.int32])
assert_type(_res_der_nd.nfev, onp.Array1D[np.int32])
assert_type(_res_der_nd.nit, onp.Array1D[np.int32])
assert_type(_res_der_nd.x, onp.Array1D[np.float64])
assert_type(_res_der_nd.df, onp.Array1D[np.float64])
assert_type(_res_der_nd.error, onp.Array1D[np.float64])
assert_type(derivative(xp.exp, xp.ones(3)).df, Array)
assert_type(derivative(_f_f64_0d_or_nd, 1.0), _DerivativeResult0D[np.float64])
assert_type(derivative(_f_f64_0d_or_1d, _f64_1d), _DerivativeResultND[np.float64, tuple[int]])
assert_type(derivative(_f_f32_nd, _f32_0d), _DerivativeResult0D[np.float32])

###
# jacobian

assert_type(jacobian(_f_f64_nd_0d, _f64_1d), _JacobianResult[np.float64, tuple[int, *tuple[Any, ...]]])
assert_type(jacobian(_f_f64_nd_nd, _f64_1d), _JacobianResult[np.float64, tuple[int, *tuple[Any, ...]]])
assert_type(
    jacobian(
        _f_f64_nd_0d, _f64_1d, tolerances={"atol": 0.1}, maxiter=15, order=6, initial_step=0.1, step_factor=1.8, step_direction=0
    ),
    _JacobianResult[np.float64, tuple[int, *tuple[Any, ...]]],
)
assert_type(
    jacobian(_f_f64_nd_nd, _f64_2d, initial_step=_f64_1d, step_direction=_i64_1d),
    _JacobianResult[np.float64, tuple[int, *tuple[Any, ...]]],
)
assert_type(jacobian(_f_f64_nd_nd, _f64_1d, step_direction=_f64_1d), _JacobianResult[np.float64, tuple[int, *tuple[Any, ...]]])
assert_type(jacobian(_f_f64_nd_0d, _f64_1d, tolerances=_tolerances), _JacobianResult[np.float64, tuple[int, *tuple[Any, ...]]])

_res_jac = jacobian(_f_f64_nd_0d, _f64_1d)
assert_type(_res_jac.status, onp.ArrayND[np.int32, tuple[int, *tuple[Any, ...]]])
assert_type(_res_jac.df, onp.ArrayND[np.float64, tuple[int, *tuple[Any, ...]]])
assert_type(_res_jac.error, onp.ArrayND[np.float64, tuple[int, *tuple[Any, ...]]])
assert_type(_res_jac.nit, onp.ArrayND[np.int32, tuple[int, *tuple[Any, ...]]])
assert_type(_res_jac.nfev, onp.ArrayND[np.int32, tuple[int, *tuple[Any, ...]]])
assert_type(_res_jac.success, onp.ArrayND[np.bool, tuple[int, *tuple[Any, ...]]])
assert_type(jacobian(xp.exp, xp.ones(3)).df, Array)

###
# hessian

assert_type(hessian(_f_f64_nd_0d, _f64_1d), _HessianResult[np.float64, tuple[int, int]])
assert_type(
    hessian(_f_f64_nd_0d, _f64_1d, tolerances={"atol": 0.1}, maxiter=25, order=10, initial_step=0.05, step_factor=2.5),
    _HessianResult[np.float64, tuple[int, int]],
)
assert_type(hessian(_f_f64_nd_0d, _f64_2d, initial_step=_f64_1d), _HessianResult[np.float64, tuple[int, int, *tuple[Any, ...]]])
assert_type(hessian(_f_f64_nd_0d, _f64_1d, tolerances=_tolerances), _HessianResult[np.float64, tuple[int, int]])
assert_type(hessian(_f_f64_nd_0d, _py_f_1d), _HessianResult[np.float64, tuple[int, int]])
assert_type(hessian(_f_f32_nd_0d, _f32_1d), _HessianResult[np.float32, tuple[int, int]])
assert_type(hessian(_f_f32_nd_0d, _f32_1d_list), _HessianResult[np.float32, tuple[int, int]])
assert_type(hessian(_f_f64_nd_0d, _f64_nd), _HessianResult[np.float64, tuple[int, int, *tuple[Any, ...]]])
assert_type(hessian(_f_f32_nd_0d, _f32_nd), _HessianResult[np.float32, tuple[int, int, *tuple[Any, ...]]])

_res_hes = hessian(_f_f64_nd_0d, _f64_1d)
assert_type(_res_hes.status, onp.Array2D[np.int32])
assert_type(_res_hes.error, onp.Array2D[np.float64])
assert_type(_res_hes.nfev, onp.Array2D[np.int64])
assert_type(_res_hes.success, onp.Array2D[np.bool])
assert_type(_res_hes.ddf, onp.Array2D[np.float64])
assert_type(hessian(lambda x: xp.sum(x**2, axis=0), xp.ones(3)).ddf, Array)
