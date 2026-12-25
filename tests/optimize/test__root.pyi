from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import root
from scipy.sparse import csr_array
from scipy.sparse.linalg import LinearOperator, minres

###

def _fn_f_1_1(x: onp.Array1D[np.float64]) -> list[float]: ...
def _fn_f_n_1(x: onp.ArrayND[np.float64]) -> list[float]: ...
def _fn_f_n_1_args(x: onp.ArrayND[np.float64], a: float) -> list[float]: ...
def _fn_c_n_1(x: onp.ArrayND[np.complex128]) -> list[complex]: ...
def _fn_f_n_2(x: onp.ArrayND[np.float64]) -> list[list[float]]: ...
def _fn_f_2_2(x: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def _fn_f_1_12(x: onp.Array1D[np.float64]) -> tuple[list[float], list[list[float]]]: ...
def _fn_f_2_23(x: onp.Array2D[np.float64]) -> tuple[list[list[float]], list[list[list[float]]]]: ...
def _fn_f_n_12(x: onp.ArrayND[np.float64]) -> tuple[list[float], list[list[float]]]: ...
def _fn_c_n_12(x: onp.ArrayND[np.complex128]) -> tuple[list[complex], list[list[complex]]]: ...
def _eta(k: int, x: onp.ArrayND[np.float64], f: onp.ArrayND[np.float64]) -> float: ...
def _callback(xk: onp.Array1D[np.float64]) -> None: ...
def _callback_f(x: onp.Array1D[np.float64], f: onp.Array1D[np.float64]) -> None: ...

###
# root

_x0_f: list[float]
_x0_c: list[complex]
_x0_2d: onp.Array2D[np.float64]
_options: dict[str, float]
_tol: np.float32
_M_or_none: LinearOperator[np.float64] | None
_M_sparse: csr_array[np.float64, tuple[int, int]]

# hybr

assert_type(root(_fn_f_n_1, _x0_f).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f).fun, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f).success, bool)
assert_type(root(_fn_f_n_1, _x0_f).message, str)
assert_type(root(_fn_f_n_1, _x0_f).nfev, int)
assert_type(root(_fn_f_n_1, _x0_f).status, int)
assert_type(root(_fn_f_n_1, _x0_f).nit, int)
assert_type(root(_fn_f_n_1, _x0_f).fjac, onp.Array2D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f).qtf, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f).r, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f).cov_x, onp.Array2D[np.float64] | None)
assert_type(root(_fn_f_n_1, _x0_f).ipvt, onp.Array1D[np.int32])
assert_type(root(_fn_f_n_1, _x0_f, options=_options).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1_args, _x0_f, args=1.5).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, tol=_tol).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_1_12, _x0_f, jac=True).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_1_12, _x0_f, jac=True, options=_options).x, onp.Array1D[np.float64])

assert_type(root(_fn_f_1_1, _x0_f, method="hybr").x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="hybr").x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="hybr", jac=_fn_f_n_2).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_1_12, _x0_f, method="hybr", jac=True).x, onp.Array1D[np.float64])

# lm

assert_type(root(_fn_f_1_1, _x0_f, method="lm").x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="lm").x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="lm", jac=_fn_f_n_2).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_1_12, _x0_f, method="lm", jac=True).x, onp.Array1D[np.float64])

# df-sane

assert_type(root(_fn_f_1_1, _x0_f, method="df-sane").x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="DF-SANE").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="df-sane", options={"eta_strategy": _eta}).x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="df-sane", options=_options).x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_2_2, _x0_2d, method="df-sane", callback=_callback_f).x, onp.Array2D[np.float64])
assert_type(root(_fn_c_n_1, _x0_c, method="df-sane").x, onp.ArrayND[np.complex128])
assert_type(root(_fn_c_n_1, _x0_c, method="df-sane", callback=_callback_f).x, onp.ArrayND[np.complex128])

# nonlin

assert_type(root(_fn_f_n_1, _x0_f, method="broyden1").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="broyden1", options={"jac_options": {"alpha": None}}).x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="broyden1", options=_options).x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_2_2, _x0_2d, method="broyden1", callback=_callback_f).x, onp.Array2D[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="broyden2").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="anderson").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="linearmixing").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="diagbroyden").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="excitingmixing").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="krylov").x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="krylov", options={"jac_options": {"inner_M": _M_sparse}}).x, onp.ArrayND[np.float64])
assert_type(
    root(_fn_f_n_1, _x0_f, method="krylov", options={"jac_options": {"inner_callback": _callback}}).x, onp.ArrayND[np.float64]
)
assert_type(root(_fn_f_n_1, _x0_f, method="krylov", options={"jac_options": {"inner_M": _M_or_none}}).x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_1, _x0_f, method="krylov", options={"jac_options": {"method": minres}}).x, onp.ArrayND[np.float64])

assert_type(root(_fn_f_n_1, _x0_f, method="krylov").fun, onp.Array1D[np.float64])

assert_type(root(_fn_c_n_1, _x0_c, method="broyden1").x, onp.ArrayND[np.complex128])
assert_type(root(_fn_c_n_1, _x0_c, method="broyden2").x, onp.ArrayND[np.complex128])
assert_type(root(_fn_c_n_1, _x0_c, method="anderson").x, onp.ArrayND[np.complex128])
assert_type(root(_fn_c_n_1, _x0_c, method="linearmixing").x, onp.ArrayND[np.complex128])
assert_type(root(_fn_c_n_1, _x0_c, method="diagbroyden").x, onp.ArrayND[np.complex128])
assert_type(root(_fn_c_n_1, _x0_c, method="excitingmixing").x, onp.ArrayND[np.complex128])
assert_type(root(_fn_c_n_1, _x0_c, method="krylov").x, onp.ArrayND[np.complex128])

assert_type(root(_fn_f_1_12, _x0_f, method="broyden1", jac=True).x, onp.Array1D[np.float64])
assert_type(root(_fn_f_n_12, _x0_f, method="broyden1", jac=True).x, onp.ArrayND[np.float64])
assert_type(root(_fn_f_n_12, _x0_f, method="broyden1", jac=True, options=_options).x, onp.ArrayND[np.float64])
assert_type(root(_fn_c_n_12, _x0_c, method="broyden1", jac=True).x, onp.ArrayND[np.complex128])

assert_type(root(lambda x: x, _x0_f).x, onp.Array1D[np.float64])
