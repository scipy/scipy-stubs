from typing import Any, assert_type, type_check_only

import numpy as np
import numpy.typing as npt

from scipy.integrate import odeint

# based on the example from the `odeint` docstring
@type_check_only
def pend_0(y: npt.NDArray[np.floating[Any]], t: float) -> list[float]: ...
@type_check_only
def pend_ty_0(t: float, y: npt.NDArray[np.floating[Any]]) -> list[float]: ...
@type_check_only
def pend(y: npt.NDArray[np.floating[Any]], t: float, b: float, c: float) -> list[float]: ...
@type_check_only
def pend_ty(t: float, y: npt.NDArray[np.floating[Any]], b: float, c: float) -> list[float]: ...
@type_check_only
def _f_0d(y: npt.NDArray[np.float64], t: float) -> float: ...
@type_check_only
def _jac_1d(y: npt.NDArray[np.float64], t: float) -> list[float]: ...

y0: list[float] = ...
b: float = ...
c: float = ...
t: npt.NDArray[np.float64] = ...
_f32: np.float32 = ...
_params: tuple[float, ...] = ...

type _VecF64 = np.ndarray[tuple[int], np.dtype[np.float64]]
type _MatF64 = np.ndarray[tuple[int, int], np.dtype[np.float64]]

###

assert_type(odeint(pend_0, y0, t), _MatF64)
assert_type(odeint(pend_0, y0, t, rtol=1e-6, atol=1e-8), _MatF64)
assert_type(odeint(pend_0, y0, t, rtol=[1e-6, 1e-7], atol=t), _MatF64)
assert_type(odeint(pend_0, y0, t, full_output=True)[0], _MatF64)
assert_type(odeint(pend_0, y0, t, full_output=True)[1]["hu"], _VecF64)
assert_type(odeint(pend_0, y0, t, full_output=True)[1]["message"], str)

assert_type(odeint(pend_ty_0, y0, t, tfirst=True), _MatF64)
assert_type(odeint(pend_ty_0, y0, t, full_output=True, tfirst=True)[0], _MatF64)
assert_type(odeint(pend_ty_0, y0, t, full_output=True, tfirst=True)[1]["hu"], _VecF64)
assert_type(odeint(pend_ty_0, y0, t, full_output=True, tfirst=True)[1]["message"], str)

assert_type(odeint(pend, y0, t, args=(b, c)), _MatF64)
assert_type(odeint(pend, y0, t, full_output=True, args=(b, c))[0], _MatF64)
assert_type(odeint(pend, y0, t, full_output=True, args=(b, c))[1]["hu"], _VecF64)
assert_type(odeint(pend, y0, t, full_output=True, args=(b, c))[1]["message"], str)

assert_type(odeint(pend_ty, y0, t, args=(b, c), tfirst=True), _MatF64)
assert_type(odeint(pend_ty, y0, t, full_output=True, args=(b, c), tfirst=True)[0], _MatF64)
assert_type(odeint(pend_ty, y0, t, full_output=True, args=(b, c), tfirst=True)[1]["hu"], _VecF64)
assert_type(odeint(pend_ty, y0, t, full_output=True, args=(b, c), tfirst=True)[1]["message"], str)

assert_type(odeint(pend, y0, t, args=_params), _MatF64)
assert_type(odeint(pend_ty, y0, t, args=_params, tfirst=True), _MatF64)

odeint(pend_ty, y0, t, args=(b, c))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]

assert_type(odeint(_f_0d, 1.0, t, Dfun=_f_0d), _MatF64)
assert_type(odeint(_f_0d, 1.0, t, Dfun=_jac_1d), _MatF64)
assert_type(odeint(_f_0d, _f32, t), _MatF64)
