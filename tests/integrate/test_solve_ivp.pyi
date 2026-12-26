from collections.abc import Callable
from typing import Any, assert_type, type_check_only

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from scipy.integrate import DenseOutput, OdeSolution, OdeSolver, solve_ivp
from scipy.sparse import csc_array

type _VecF64 = onp.Array1D[np.float64]
type _MatF64 = onp.Array2D[np.float64]
type _ArrF64 = onp.ArrayND[np.float64]
type _VecC128 = onp.Array1D[np.complex128]
type _MatC128 = onp.Array2D[np.complex128]
type _ArrC128 = onp.ArrayND[np.complex128]

_list_float: list[float] = ...
_list_complex: list[complex] = ...
_params: tuple[float, ...] = ...

_vec_f64: _VecF64 = ...
_arr_f64: _ArrF64 = ...

_vec_c128: _VecC128 = ...
_arr_c128: _ArrC128 = ...

_i64_2d: onp.Array2D[np.int64] = ...
_i64_csc: csc_array[np.int64] = ...

@type_check_only
def _lv_vec(t: float, z: _MatF64, a: float, b: float, c: float, d: float) -> _MatF64: ...
@type_check_only
def _lv_event(t: float, z: npt.NDArray[np.float64], a: float, b: float, c: float, d: float) -> float: ...
@type_check_only
def _lv_jac(t: float, z: npt.NDArray[np.float64], a: float, b: float, c: float, d: float) -> _MatF64: ...
@type_check_only
def _rot(t: float, y: _ArrC128, omega: float) -> _ArrC128: ...
@type_check_only
def _rot_vec(t: float, y: _MatC128, omega: float) -> _MatC128: ...
@type_check_only
def _rot_event(t: float, y: _ArrC128, omega: float) -> float: ...

@type_check_only
class _Euler(OdeSolver[np.float64]):
    def __init__(
        self, fun: Callable[..., Any], t0: float, y0: list[float], t_bound: float, vectorized: bool = False, num_t_steps: int = 15
    ) -> None: ...

# NOTE: these examples are based on the `solve_ivp` docstring, and use common (suboptimal) type annotation patterns.
###

@type_check_only
def _exponential_decay(t: float, y: _ArrF64) -> _ArrF64: ...
@type_check_only
def _decay_jac(t: float, y: _ArrF64) -> float: ...
@type_check_only
def _decay_vec(t: np.float64, y: _MatF64) -> _MatF64: ...
@type_check_only
def _decay_rate(t: float, y: _VecF64, a: float) -> _VecF64: ...
@type_check_only
def _decay_yt(y: _VecF64, t: float, a: float) -> _VecF64: ...

assert_type(solve_ivp(_exponential_decay, _list_float, _list_float).t, _VecF64)
assert_type(solve_ivp(_exponential_decay, _list_float, _list_float).y, _MatF64)
assert_type(solve_ivp(_exponential_decay, _list_float, _list_float, args=()).y, _MatF64)
assert_type(solve_ivp(_exponential_decay, _vec_f64, _list_float).y, _MatF64)
assert_type(solve_ivp(_decay_vec, _list_float, _list_float, vectorized=True).y, _MatF64)
assert_type(solve_ivp(_exponential_decay, _list_float, _list_float, method=_Euler, num_t_steps=16).y, _MatF64)
assert_type(solve_ivp(_decay_rate, _list_float, _list_float, events=lambda _t, y, a: y[0] - a, args=(1.0,)).y, _MatF64)
solve_ivp(_decay_yt, _list_float, _list_float, args=(1.0,))  # type: ignore[arg-type, type-var]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###

@type_check_only
def _upward_cannon(t: np.float64, y: _VecF64) -> list[float]: ...
@type_check_only
def _hit_ground(t: np.float64, y: _VecF64) -> np.float64: ...

assert_type(solve_ivp(_upward_cannon, _list_float, _list_float).y, _MatF64)
assert_type(solve_ivp(_upward_cannon, _list_float, _list_float, events=_hit_ground).y, _MatF64)
assert_type(solve_ivp(_upward_cannon, _list_float, _list_float, events=_hit_ground, args=()).y, _MatF64)
assert_type(solve_ivp(_upward_cannon, _list_float, _list_float, events=_hit_ground, dense_output=True).y, _MatF64)

###

@type_check_only
def _lotkavolterra(t: float, z: npt.NDArray[np.float64], a: float, b: float, c: float, d: float) -> _VecF64: ...

assert_type(solve_ivp(_lotkavolterra, _list_float, _list_float, args=(1.5, 1, 3, 1)).y, _MatF64)
assert_type(solve_ivp(_lotkavolterra, _list_float, _list_float, args=(1.5, 1, 3, 1), dense_output=True).y, _MatF64)

assert_type(solve_ivp(_lotkavolterra, _list_float, _list_float, args=_params).y, _MatF64)
assert_type(solve_ivp(_lotkavolterra, _list_float, _list_float, args=_list_float).y, _MatF64)

assert_type(solve_ivp(_lotkavolterra, _list_float, _list_float, events=_lv_event, args=(1.5, 1, 3, 1)).y, _MatF64)
assert_type(solve_ivp(_lotkavolterra, _list_float, _list_float, events=_lv_event, args=_params).y, _MatF64)
assert_type(solve_ivp(_lv_vec, _list_float, _list_float, events=_lv_event, vectorized=True, args=(1.5, 1, 3, 1)).y, _MatF64)
assert_type(solve_ivp(_lotkavolterra, _list_float, _list_float, method="Radau", jac=_lv_jac, args=(1.5, 1, 3, 1)).y, _MatF64)
assert_type(solve_ivp(_exponential_decay, _list_float, _list_float, method="BDF", jac=_i64_2d).y, _MatF64)
assert_type(solve_ivp(_exponential_decay, _list_float, _list_float, method="LSODA", jac=_decay_jac).y, _MatF64)
assert_type(solve_ivp(_exponential_decay, _list_float, _list_float, method="BDF", jac=_i64_csc).y, _MatF64)
assert_type(solve_ivp(_exponential_decay, _list_float, _list_float, method="BDF", jac_sparsity=_i64_csc).y, _MatF64)

###

@type_check_only
def _deriv_vec(t: float, y: onp.ArrayND[np.float64 | np.complex128]) -> onp.ArrayND[np.float64 | np.complex128]: ...
@type_check_only
def _deriv_mat(t: float, y: _MatC128) -> _MatC128: ...

assert_type(solve_ivp(_deriv_vec, _list_float, _list_complex).y, _MatC128)
assert_type(solve_ivp(_deriv_vec, _list_float, _vec_c128).y, _MatC128)
assert_type(solve_ivp(_deriv_vec, _list_float, _arr_c128).y, _MatC128)

assert_type(solve_ivp(_deriv_vec, _list_float, _arr_c128, t_eval=_list_float).y, _MatC128)
assert_type(solve_ivp(_deriv_vec, _list_float, _list_complex, t_eval=_vec_f64).y, _MatC128)
assert_type(solve_ivp(_deriv_vec, _list_float, _vec_c128, t_eval=_arr_f64).y, _MatC128)

assert_type(solve_ivp(_rot, _list_float, _list_complex, events=_rot_event, args=(1.0,)).y, _MatC128)
assert_type(solve_ivp(_rot, _list_float, _list_complex, events=_rot_event, args=_params).y, _MatC128)
assert_type(solve_ivp(_deriv_mat, _list_float, _list_complex, vectorized=True).y, _MatC128)
assert_type(solve_ivp(_rot_vec, _list_float, _list_complex, events=_rot_event, vectorized=True, args=(1.0,)).y, _MatC128)
assert_type(
    solve_ivp(_deriv_vec, _list_float, _list_complex, dense_output=True).sol, OdeSolution[DenseOutput[np.complex128]] | Any
)
