from collections.abc import Callable
from typing import Literal, assert_type

import numpy as np
import optype.numpy as onp

from scipy.integrate import dblquad, nquad, quad, tplquad
from scipy.integrate._quadpack_py import _QuadComplexFullOutput, _QuadExplain, _QuadOutputNC
from scipy.integrate._typing import QuadInfoDict, QuadOpts

_TRUE: Literal[True] = True

###
# quad

# ufunc
assert_type(quad(np.exp, 0, 1), tuple[float, float])

# (float) -> float
_f0_float_float: Callable[[float], float]
assert_type(quad(_f0_float_float, 0, 1), tuple[float, float])

# (float) -> np.float64
_f0_float_f8: Callable[[float], np.float64]
assert_type(quad(_f0_float_f8, 0, 1), tuple[float, float])

# (np.float64) -> float
_f0_f8_float: Callable[[np.float64], float]
assert_type(quad(_f0_f8_float, 0, 1), tuple[float, float])

# (float, str) -> float
_f1_float_str: Callable[[float, str], float]
assert_type(quad(_f1_float_str, 0, 1, args=("",)), tuple[float, float])

# (float, float) -> float, scalar args
_f1_float_float: Callable[[float, float], float]
assert_type(quad(_f1_float_float, 0, 1, 0.4), tuple[float, float])

# (float, str, str) -> float
_f2_float_float: Callable[[float, str, str], float]
assert_type(quad(_f2_float_float, 0, 1, args=("", "")), tuple[float, float])

# (float) -> float, full output
# NOTE: this test fails (only) in mypy due to some mypy bug
assert_type(
    quad(_f0_float_float, 0, 1, full_output=_TRUE),
    tuple[float, float, QuadInfoDict]
    | tuple[float, float, QuadInfoDict, str]
    | tuple[float, float, QuadInfoDict, str, _QuadExplain],
)

# (float) -> ndarray
_f0_float_f8nd: Callable[[float], onp.ArrayND[np.float64]]
assert_type(quad(_f0_float_f8nd, 0, 1), tuple[float, float])
assert_type(
    quad(_f0_float_f8nd, 0, 1, full_output=_TRUE),
    tuple[float, float, QuadInfoDict]
    | tuple[float, float, QuadInfoDict, str]
    | tuple[float, float, QuadInfoDict, str, _QuadExplain],
)
assert_type(
    quad(_f0_float_f8nd, 0, 1, (), _TRUE),
    tuple[float, float, QuadInfoDict]
    | tuple[float, float, QuadInfoDict, str]
    | tuple[float, float, QuadInfoDict, str, _QuadExplain],
)

# (float, str) -> ndarray
_f1_float_f8nd: Callable[[float, str], onp.ArrayND[np.float64]]
assert_type(quad(_f1_float_f8nd, 0, 1, args=("",)), tuple[float, float])
assert_type(
    quad(_f1_float_f8nd, 0, 1, args=("",), full_output=_TRUE),
    tuple[float, float, QuadInfoDict]
    | tuple[float, float, QuadInfoDict, str]
    | tuple[float, float, QuadInfoDict, str, _QuadExplain],
)

# (float) -> complex
# NOTE: this test fails (only) in mypy due to some mypy bug
_z0_float_complex: Callable[[float], complex]
assert_type(quad(_z0_float_complex, 0, 1, complex_func=_TRUE), tuple[complex, complex])

# (float, float) -> complex, scalar args
_z1_float_complex: Callable[[float, float], complex]
assert_type(quad(_z1_float_complex, 0, 1, args=0.4, complex_func=_TRUE), tuple[complex, complex])

# (float) -> complex ndarray
_z0_float_c16nd: Callable[[float], onp.ArrayND[np.complex128]]
assert_type(quad(_z0_float_c16nd, 0, 1, complex_func=_TRUE), tuple[complex, complex])

# (float, str) -> complex ndarray
_z1_float_c16nd: Callable[[float, str], onp.ArrayND[np.complex128]]
assert_type(quad(_z1_float_c16nd, 0, 1, args=("",), complex_func=_TRUE), tuple[complex, complex])
assert_type(quad(_z0_float_complex, 0, 1, full_output=True, complex_func=True), tuple[complex, complex, _QuadComplexFullOutput])
assert_type(quad(_z1_float_complex, 0, 1, (1.0,), True, complex_func=True), tuple[complex, complex, _QuadComplexFullOutput])

# (float) -> np.int64
_f0_float_i64: Callable[[float], np.int64]
assert_type(quad(_f0_float_i64, 0, 1), tuple[float, float])
assert_type(quad(_f0_float_i64, 0, 1, complex_func=_TRUE), tuple[complex, complex])

###
# dblquad

def _f2_0(x: float, y: float) -> float: ...
def _f2_1(x: float, y: float, arg1: int) -> float: ...
def _f2_nd_0(x: float, y: float) -> onp.ArrayND[np.float64]: ...
def _f2_nd_1(x: float, y: float, arg1: int) -> onp.ArrayND[np.float64]: ...
def _f2_i64(x: float, y: float) -> np.int64: ...
def _g_nd(x: float) -> onp.ArrayND[np.float64]: ...

_args: list[int]
_i64: np.int64

assert_type(dblquad(_f2_0, 0, 1, 0, 1), tuple[float, float])
assert_type(dblquad(_f2_1, 0, 1, 0, 1, args=(1,)), tuple[float, float])
assert_type(dblquad(_f2_1, 0, 1, 0, 1, args=_args), tuple[float, float])
assert_type(dblquad(_f2_nd_0, 0, 1, 0, 1), tuple[float, float])
assert_type(dblquad(_f2_nd_1, 0, 1, 0, 1, args=(1,)), tuple[float, float])
assert_type(dblquad(_f2_0, 0, 1, 0, _g_nd), tuple[float, float])
assert_type(dblquad(_f2_0, 0, 1, 0, _i64), tuple[float, float])
assert_type(dblquad(_f2_i64, 0, 1, 0, _f0_float_i64), tuple[float, float])

###
# tplquad

def _f3_0(x: float, y: float, z: float) -> float: ...
def _f3_1(x: float, y: float, z: float, arg1: int) -> float: ...
def _f3_bool(x: float, y: float, z: float) -> np.bool: ...
def _f3_nd_0(x: float, y: float, z: float) -> onp.ArrayND[np.float64]: ...
def _f3_nd_1(x: float, y: float, z: float, arg1: int) -> onp.ArrayND[np.float64]: ...

assert_type(tplquad(_f3_0, 0, 1, 0, 1, 0, 1), tuple[float, float])
assert_type(tplquad(_f3_1, 0, 1, 0, 1, 0, 1, args=(1,)), tuple[float, float])
assert_type(tplquad(_f3_nd_0, 0, 1, 0, 1, 0, 1), tuple[float, float])
assert_type(tplquad(_f3_nd_1, 0, 1, 0, 1, 0, 1, args=(1,)), tuple[float, float])
assert_type(tplquad(_f3_0, 0, 1, 0, 1, 0, _f2_nd_0), tuple[float, float])
assert_type(tplquad(_f3_bool, 0, 1, 0, 1, 0, _f2_i64), tuple[float, float])

###
# nquad

assert_type(nquad(_f2_0, [(0, 1), (0, 1)]), tuple[float, float])
assert_type(nquad(_f2_0, [(0, _i64), (0, 1)]), tuple[float, float])
assert_type(nquad(_f2_1, [(0, 1), (0, 1)], args=(2,)), tuple[float, float])
assert_type(nquad(_f3_0, [(0, 1), (0, 1), (0, 1)]), tuple[float, float])
assert_type(nquad(_f3_1, [(0, 1), (0, 1), (0, 1)], args=(2,)), tuple[float, float])

assert_type(nquad(_f2_0, [(0, 1), (0, 1)], full_output=True), tuple[float, float, _QuadOutputNC])
assert_type(nquad(_f2_1, [(0, 1), (0, 1)], args=(2,), full_output=True), tuple[float, float, _QuadOutputNC])
assert_type(nquad(_f3_0, [(0, 1), (0, 1), (0, 1)], full_output=True), tuple[float, float, _QuadOutputNC])
assert_type(nquad(_f3_1, [(0, 1), (0, 1), (0, 1)], args=(2,), full_output=True), tuple[float, float, _QuadOutputNC])

def _range_1(x: float) -> tuple[float, float]: ...
def _opts_1(x: float) -> QuadOpts: ...
def _opts_dict(*args: float) -> dict[str, float]: ...

_opts: dict[str, float]

assert_type(nquad(_f2_0, [_range_1, (0, 1)]), tuple[float, float])
assert_type(nquad(_f2_0, [_range_1, (0, 1)], None, [_opts_1, _opts_1], True), tuple[float, float, _QuadOutputNC])
assert_type(nquad(_f2_0, [_range_1, (0, 1)], opts=[_opts_1, _opts_1], full_output=True), tuple[float, float, _QuadOutputNC])
assert_type(nquad(_f2_0, [(0, 1), (0, 1)], opts=_opts), tuple[float, float])
assert_type(nquad(_f2_0, [(0, 1), (0, 1)], opts=[_opts_dict, _opts]), tuple[float, float])
assert_type(nquad(_f2_nd_0, [(0, 1), (0, 1)]), tuple[float, float])
assert_type(nquad(_f2_nd_0, [(0, 1), (0, 1)], None, None, True), tuple[float, float, _QuadOutputNC])
assert_type(nquad(_f2_nd_0, [(0, 1), (0, 1)], full_output=True), tuple[float, float, _QuadOutputNC])
assert_type(nquad(_f2_i64, [(0, 1), (0, 1)]), tuple[float, float])
nquad(_f2_0, [(0, 1), (0, 1)], opts=_opts_dict)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
