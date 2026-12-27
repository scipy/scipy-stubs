from typing import assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from scipy.integrate import complex_ode, ode

_f64_1d: onp.Array1D[np.float64]

def _f_f64(t: float, y: onp.Array1D[np.float64]) -> list[float]: ...
def _f_f32(t: float, y: onp.Array1D[np.float64]) -> np.float32: ...
def _f_c64(t: float, y: onp.Array1D[np.complex128]) -> np.complex64: ...
def _solout(t: float, y: onp.Array1D[np.float64]) -> int: ...

###
# ode (based on the docstring example)

_y0: list[complex]
_t0: int
_t: float
_f32: np.float32

def _f(t: float, y: npt.NDArray[np.complex128], arg1: float) -> list[np.complex128]: ...
def _jac(t: float, y: npt.NDArray[np.complex128], arg1: float) -> list[list[np.complex128 | int]]: ...

_r1 = ode(_f, _jac).set_integrator("zvode", method="bdf", atol=_f64_1d)
assert_type(_r1, ode[np.complex128, float])
_r1.set_initial_value(_y0, _t0).set_f_params(2.0).set_jac_params(2.0)
assert_type(_r1.t, float)
assert_type(_r1.integrate(_t), onp.Array1D[np.complex128])
assert_type(_r1.set_initial_value(_y0, _f32).integrate(_f32), onp.Array1D[np.complex128])
assert_type(ode(_f_f64).set_integrator("lsoda", rtol=_f64_1d, atol=_f64_1d), ode[np.float64, *tuple[()]])
ode(_f_f64).set_integrator("dopri5").set_solout(_solout)
assert_type(ode(_f_f32, _f_f32), ode[np.float64, *tuple[()]])

# complex_ode

_r2 = complex_ode(_f, _jac).set_integrator("vode", method="bdf", rtol=_f64_1d)
assert_type(_r2, complex_ode[float])
_r2.set_initial_value(_y0, _t0).set_f_params(2.0).set_jac_params(2.0)
assert_type(_r2.t, float)
assert_type(_r2.integrate(_t), onp.Array1D[np.complex128])
assert_type(_r2.set_initial_value(_y0, _f32).integrate(_f32), onp.Array1D[np.complex128])
assert_type(complex_ode(_f_c64), complex_ode[*tuple[()]])
