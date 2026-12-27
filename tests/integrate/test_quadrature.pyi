# tests for `scipy.integrate._quadrature`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.integrate import cumulative_simpson, cumulative_trapezoid, fixed_quad, newton_cotes, qmc_quad, romb, simpson, trapezoid

###

_f_0d: float
_f64_0d: np.float64
_i64_0d: np.int64
_f32_0d: np.float32
_f64_arr_0d: onp.Array0D[np.float64]

_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]

_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]
_py_c_3d: list[list[list[complex]]]

_i8_1d: onp.Array1D[np.int8]
_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_i64_3d: onp.Array3D[np.int64]
_i64_nd: onp.ArrayND[np.int64]
_i64_2d_list: list[onp.Array2D[np.int64]]

_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_f80_1d: onp.Array1D[npc.floating80]
_f80_2d: onp.Array2D[npc.floating80]
_f80_3d: onp.Array3D[npc.floating80]

_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c64_3d: onp.Array3D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64]

_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_c128_nd: onp.ArrayND[np.complex128]

###
# trapezoid

assert_type(trapezoid(_py_f_1d), np.float64)
assert_type(trapezoid(_py_f_2d), onp.Array1D[np.float64])

assert_type(trapezoid(_py_c_1d), np.complex128)
assert_type(trapezoid(_py_c_2d), onp.Array1D[np.complex128])

assert_type(trapezoid(_i64_1d), np.float64)
assert_type(trapezoid(_i64_2d), onp.Array1D[np.float64])
assert_type(trapezoid(_i64_nd), Any)

assert_type(trapezoid(_f32_1d), np.float32)
assert_type(trapezoid(_f32_2d), onp.Array1D[np.float32])
assert_type(trapezoid(_f32_nd), Any)

assert_type(trapezoid(_f64_1d), np.float64)
assert_type(trapezoid(_f64_2d), onp.Array1D[np.float64])
assert_type(trapezoid(_f64_nd), Any)

assert_type(trapezoid(_c64_1d), np.complex64)
assert_type(trapezoid(_c64_2d), onp.Array1D[np.complex64])
assert_type(trapezoid(_c64_nd), Any)

assert_type(trapezoid(_c128_1d), np.complex128)
assert_type(trapezoid(_c128_2d), onp.Array1D[np.complex128])
assert_type(trapezoid(_c128_nd), Any)

assert_type(trapezoid(_f32_1d, dx=_f32_0d), np.float32)
assert_type(trapezoid(_f64_2d, dx=_i64_0d), onp.Array1D[np.float64])
assert_type(trapezoid(_f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(trapezoid(_i64_3d), onp.ArrayND[np.float64] | Any)
assert_type(trapezoid(_py_c_3d), onp.ArrayND[np.complex128] | Any)
assert_type(trapezoid(xp.arange(5.0), xp.arange(5.0)), Array)

###
# simpson

assert_type(simpson(_py_f_1d), np.float64)
assert_type(simpson(_py_f_2d), onp.Array1D[np.float64])

assert_type(simpson(_py_c_1d), np.complex128)
assert_type(simpson(_py_c_2d), onp.Array1D[np.complex128])

assert_type(simpson(_i64_1d), np.float64)
assert_type(simpson(_i64_2d), onp.Array1D[np.float64])
assert_type(simpson(_i64_nd), Any)

assert_type(simpson(_f32_1d), np.float32)
assert_type(simpson(_f32_1d, _f32_1d), np.float32)
assert_type(simpson(_f32_1d, _f64_1d), np.float64)
assert_type(simpson(_f32_1d, _i64_1d), np.float64)
assert_type(simpson(_f32_2d), onp.Array1D[np.float32])
assert_type(simpson(_f32_2d, _f64_1d), onp.Array1D[np.float64])
assert_type(simpson(_f32_nd), Any)

assert_type(simpson(_f64_1d), np.float64)
assert_type(simpson(_f64_1d, _f32_1d), np.float64)
assert_type(simpson(_f64_2d), onp.Array1D[np.float64])
assert_type(simpson(_f64_nd), Any)

assert_type(simpson(_c64_1d), np.complex64)
assert_type(simpson(_c64_1d, _f64_1d), np.complex128)
assert_type(simpson(_c64_2d), onp.Array1D[np.complex64])
assert_type(simpson(_c64_2d, _f64_1d), onp.Array1D[np.complex128])
assert_type(simpson(_c64_nd), Any)

assert_type(simpson(_c128_1d), np.complex128)
assert_type(simpson(_c128_2d), onp.Array1D[np.complex128])
assert_type(simpson(_c128_nd), Any)

assert_type(simpson(_i8_1d, dx=_i64_0d), np.float64)
assert_type(simpson(_i8_1d, dx=_f32_0d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(simpson(_f16_1d, dx=_f_0d), np.float16)
assert_type(simpson(_f16_1d, dx=_f32_0d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(simpson(_f32_1d, dx=_f_0d), np.float32)
assert_type(simpson(_f32_1d, dx=_f32_0d), np.float32)
assert_type(simpson(_f32_1d, dx=_f64_0d), onp.ArrayND[np.float64 | Any] | Any)
assert_type(simpson(_f64_1d, dx=_f32_0d), np.float64)
assert_type(simpson(_c64_2d, dx=_i64_0d), onp.ArrayND[np.complex128 | Any] | Any)
assert_type(simpson(_f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(simpson(_f32_3d), onp.ArrayND[np.float32] | Any)
assert_type(simpson(_f32_3d, _f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(simpson(_c64_3d, _f64_3d), onp.ArrayND[np.complex128] | Any)
assert_type(simpson(_i64_3d), onp.ArrayND[np.float64] | Any)
assert_type(simpson(_py_c_3d), onp.ArrayND[np.complex128] | Any)
assert_type(simpson(xp.arange(5.0)), Array)

###
# romb

assert_type(romb(_py_f_1d), np.float64)
assert_type(romb(_py_f_2d), onp.Array1D[np.float64])
assert_type(romb(_py_f_1d, show=True), np.float64)
assert_type(romb(_f64_1d, show=True), np.float64)

assert_type(romb(_py_c_1d), np.complex128)
assert_type(romb(_py_c_2d), onp.Array1D[np.complex128])

assert_type(romb(_i64_1d), np.float64)
assert_type(romb(_i64_2d), onp.Array1D[np.float64])
assert_type(romb(_i64_nd), Any)

assert_type(romb(_f32_1d), np.float64)
assert_type(romb(_f32_2d), onp.Array1D[np.float64])
assert_type(romb(_f32_nd), Any)

assert_type(romb(_f64_1d), np.float64)
assert_type(romb(_f64_2d), onp.Array1D[np.float64])
assert_type(romb(_f64_nd), Any)

assert_type(romb(_c64_1d), np.complex128)
assert_type(romb(_c64_2d), onp.Array1D[np.complex128])
assert_type(romb(_c64_nd), Any)

assert_type(romb(_c128_1d), np.complex128)
assert_type(romb(_c128_2d), onp.Array1D[np.complex128])
assert_type(romb(_c128_nd), Any)

assert_type(romb(_f64_1d, dx=_f32_0d), np.float64)
assert_type(romb(_f80_1d), npc.floating80)
assert_type(romb(_f80_2d), onp.Array1D[npc.floating80])
assert_type(romb(_f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(romb(_py_c_3d), onp.ArrayND[np.complex128] | Any)
assert_type(romb(_f80_3d), onp.ArrayND[npc.floating80] | Any)
assert_type(romb(xp.arange(5.0)), Array)

###
# cumulative_trapezoid

assert_type(cumulative_trapezoid(_py_f_1d), onp.Array1D[np.float64])
assert_type(cumulative_trapezoid(_py_f_2d), onp.Array2D[np.float64])

assert_type(cumulative_trapezoid(_py_c_1d), onp.Array1D[np.complex128])
assert_type(cumulative_trapezoid(_py_c_2d), onp.Array2D[np.complex128])

assert_type(cumulative_trapezoid(_i64_1d), onp.Array1D[np.float64])
assert_type(cumulative_trapezoid(_i64_2d), onp.Array2D[np.float64])
assert_type(cumulative_trapezoid(_i64_nd), onp.ArrayND[np.float64])
assert_type(cumulative_trapezoid(_i64_2d_list), onp.ArrayND[np.float64])

assert_type(cumulative_trapezoid(_f32_1d), onp.Array1D[np.float32])
assert_type(cumulative_trapezoid(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(cumulative_trapezoid(_f32_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(cumulative_trapezoid(_f32_1d, _f80_1d), onp.ArrayND[Any, tuple[int] | tuple[Any, ...]])
assert_type(cumulative_trapezoid(_f32_2d), onp.Array2D[np.float32])
assert_type(cumulative_trapezoid(_f32_nd), onp.ArrayND[np.float32])  # pyrefly:ignore[assert-type]

assert_type(cumulative_trapezoid(_f64_1d), onp.Array1D[np.float64])
assert_type(cumulative_trapezoid(_f64_2d), onp.Array2D[np.float64])
assert_type(cumulative_trapezoid(_f64_nd), onp.ArrayND[np.float64])  # pyrefly:ignore[assert-type]

assert_type(cumulative_trapezoid(_c64_1d), onp.Array1D[np.complex64])
assert_type(cumulative_trapezoid(_c64_1d, _f64_1d), onp.Array1D[np.complex128])
assert_type(cumulative_trapezoid(_c64_2d), onp.Array2D[np.complex64])
assert_type(cumulative_trapezoid(_c64_nd), onp.ArrayND[np.complex64])  # pyrefly:ignore[assert-type]

assert_type(cumulative_trapezoid(_c128_1d), onp.Array1D[np.complex128])
assert_type(cumulative_trapezoid(_c128_2d), onp.Array2D[np.complex128])
assert_type(cumulative_trapezoid(_c128_nd), onp.ArrayND[np.complex128])

assert_type(cumulative_trapezoid(_f16_1d, dx=_f32_0d), onp.ArrayND[Any, tuple[int] | tuple[Any, ...]])
assert_type(cumulative_trapezoid(_f32_1d, dx=_f_0d), onp.Array1D[np.float32])
assert_type(cumulative_trapezoid(_f32_1d, dx=_f32_0d), onp.Array1D[np.float32])
assert_type(cumulative_trapezoid(_f32_1d, dx=_f64_0d), onp.ArrayND[Any, tuple[int] | tuple[Any, ...]])
assert_type(cumulative_trapezoid(_f32_1d, _f64_1d, dx=_i64_0d), onp.Array1D[np.float64])
assert_type(cumulative_trapezoid(_f64_1d, dx=_i64_0d), onp.Array1D[np.float64])

assert_type(cumulative_trapezoid(_f64_2d, initial=_f_0d), onp.Array2D[np.float64])
assert_type(cumulative_trapezoid(_py_c_3d), onp.ArrayND[np.complex128])
assert_type(cumulative_trapezoid(xp.arange(5.0), initial=0), Array)

###
# cumulative_simpson

assert_type(cumulative_simpson(_py_f_1d), onp.Array1D[np.float64])
assert_type(cumulative_simpson(_py_f_2d), onp.Array2D[np.float64])

assert_type(cumulative_simpson(_py_c_1d), onp.Array1D[np.complex128])
assert_type(cumulative_simpson(_py_c_2d), onp.Array2D[np.complex128])

assert_type(cumulative_simpson(_i64_1d), onp.Array1D[np.float64])
assert_type(cumulative_simpson(_i64_2d), onp.Array2D[np.float64])
assert_type(cumulative_simpson(_i64_nd), onp.ArrayND[np.float64])  # pyrefly:ignore[assert-type]

assert_type(cumulative_simpson(_f32_1d), onp.Array1D[np.float64])
assert_type(cumulative_simpson(_f32_2d), onp.Array2D[np.float64])
assert_type(cumulative_simpson(_f32_nd), onp.ArrayND[np.float64])  # pyrefly:ignore[assert-type]

assert_type(cumulative_simpson(_f32_1d, x=_f32_1d), onp.Array1D[np.float32])
assert_type(cumulative_simpson(_f32_2d, x=_f32_2d), onp.Array2D[np.float32])
assert_type(cumulative_simpson(_f32_nd, x=_f32_nd), onp.ArrayND[np.float32])  # pyrefly:ignore[assert-type]

assert_type(cumulative_simpson(_f64_1d), onp.Array1D[np.float64])
assert_type(cumulative_simpson(_f64_2d), onp.Array2D[np.float64])
assert_type(cumulative_simpson(_f64_nd), onp.ArrayND[np.float64])  # pyrefly:ignore[assert-type]

assert_type(cumulative_simpson(_c64_1d), onp.Array1D[np.complex128])
assert_type(cumulative_simpson(_c64_2d), onp.Array2D[np.complex128])
assert_type(cumulative_simpson(_c64_nd), onp.ArrayND[np.complex128])  # pyrefly:ignore[assert-type]

assert_type(cumulative_simpson(_c64_1d, x=_f32_1d), onp.Array1D[np.complex64])
assert_type(cumulative_simpson(_c64_2d, x=_f32_2d), onp.Array2D[np.complex64])
assert_type(cumulative_simpson(_c64_nd, x=_f32_nd), onp.ArrayND[np.complex64])  # pyrefly:ignore[assert-type]

assert_type(cumulative_simpson(_c128_1d), onp.Array1D[np.complex128])
assert_type(cumulative_simpson(_c128_2d), onp.Array2D[np.complex128])
assert_type(cumulative_simpson(_c128_nd), onp.ArrayND[np.complex128])

assert_type(cumulative_simpson(_py_f_2d, dx=_py_f_2d), onp.Array2D[np.float64])
assert_type(cumulative_simpson(_f32_2d, dx=_py_f_2d), onp.Array2D[np.float64])
assert_type(cumulative_simpson(_f64_2d, dx=_f64_2d), onp.Array2D[np.float64])
assert_type(cumulative_simpson(_c64_2d, dx=_f64_2d), onp.Array2D[np.complex128])

assert_type(cumulative_simpson(_f64_1d, initial=_f32_0d), onp.Array1D[np.float64])
assert_type(cumulative_simpson(_py_f_3d), onp.ArrayND[np.float64])
assert_type(cumulative_simpson(_py_c_3d), onp.ArrayND[np.complex128])
assert_type(cumulative_simpson(xp.arange(5.0), initial=xp.asarray(0.0)), Array)

###
# fixed_quad

def _f_py_0(x: npt.NDArray[np.float64]) -> float: ...
def _f_f16_1(x: npt.NDArray[np.float64]) -> onp.Array1D[np.float16]: ...
def _f_f32_1(x: npt.NDArray[np.float64]) -> onp.Array1D[np.float32]: ...
def _f_f64_1(x: npt.NDArray[np.float64]) -> onp.Array1D[np.float64]: ...
def _f_f80_1(x: npt.NDArray[np.float64]) -> onp.Array1D[npc.floating80]: ...
def _f_c64_1(x: npt.NDArray[np.float64]) -> onp.Array1D[np.complex64]: ...
def _f_c128_1(x: npt.NDArray[np.float64]) -> onp.Array1D[np.complex128]: ...
def _f_c160_1(x: npt.NDArray[np.float64]) -> onp.Array1D[npc.complexfloating160]: ...
def _f_m64_1(x: npt.NDArray[np.float64]) -> onp.Array1D[np.timedelta64]: ...
def _f_f16_2(x: npt.NDArray[np.float64]) -> onp.Array2D[np.float16]: ...
def _f_f32_2(x: npt.NDArray[np.float64]) -> onp.Array2D[np.float32]: ...
def _f_f64_2(x: npt.NDArray[np.float64]) -> onp.Array2D[np.float64]: ...
def _f_f80_2(x: npt.NDArray[np.float64]) -> onp.Array2D[npc.floating80]: ...
def _f_c64_2(x: npt.NDArray[np.float64]) -> onp.Array2D[np.complex64]: ...
def _f_c128_2(x: npt.NDArray[np.float64]) -> onp.Array2D[np.complex128]: ...
def _f_c160_2(x: npt.NDArray[np.float64]) -> onp.Array2D[npc.complexfloating160]: ...
def _f_m64_2(x: npt.NDArray[np.float64]) -> onp.Array2D[np.timedelta64]: ...
def _f_f64_3(x: npt.NDArray[np.float64]) -> onp.Array3D[np.float64]: ...
def _f_f80_3(x: npt.NDArray[np.float64]) -> onp.Array3D[npc.floating80]: ...
def _f_c128_3(x: npt.NDArray[np.float64]) -> onp.Array3D[np.complex128]: ...
def _f_b1_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.bool]: ...
def _f_f16_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.float16]: ...
def _f_f32_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.float32]: ...
def _f_f64_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.float64]: ...
def _f_f80_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[npc.floating80]: ...
def _f_c64_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.complex64]: ...
def _f_c128_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.complex128]: ...
def _f_c160_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[npc.complexfloating160]: ...
def _f_m64_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.timedelta64]: ...
def _f_obj_n(x: npt.NDArray[np.float64]) -> onp.ArrayND[np.object_]: ...
def _f_f64_0n(x: npt.NDArray[np.float64]) -> np.float64 | npt.NDArray[np.float64]: ...
def _f_py_0n(x: npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]: ...
def _f_py_c_0n(x: npt.NDArray[np.float64]) -> complex | npt.NDArray[np.complex128]: ...

# https://github.com/facebook/pyrefly/issues/3974
assert_type(fixed_quad(_f_f16_1, 0.0, 1.0), tuple[np.float64, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f32_1, 0.0, 1.0), tuple[np.float64, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f64_1, 0.0, 1.0), tuple[np.float64, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c64_1, 0.0, 1.0), tuple[np.complex128, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f80_1, 0.0, 1.0), tuple[npc.floating80, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c128_1, 0.0, 1.0), tuple[np.complex128, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c160_1, 0.0, 1.0), tuple[npc.complexfloating160, None])  # pyrefly:ignore[assert-type]
assert_subtype[tuple[np.timedelta64, None]](fixed_quad(_f_m64_1, 0.0, 1.0))  # pyrefly:ignore[bad-argument-type]
assert_type(fixed_quad(_f_f16_2, 0.0, 1.0), tuple[onp.Array1D[np.float64], None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f32_2, 0.0, 1.0), tuple[onp.Array1D[np.float64], None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f64_2, 0.0, 1.0), tuple[onp.Array1D[np.float64], None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c64_2, 0.0, 1.0), tuple[onp.Array1D[np.complex128], None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f80_2, 0.0, 1.0), tuple[onp.Array1D[npc.floating80], None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c128_2, 0.0, 1.0), tuple[onp.Array1D[np.complex128], None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c160_2, 0.0, 1.0), tuple[onp.Array1D[npc.complexfloating160], None])  # pyrefly:ignore[assert-type]
assert_subtype[tuple[onp.Array1D[np.timedelta64], None]](fixed_quad(_f_m64_2, 0.0, 1.0))
assert_type(fixed_quad(_f_f16_n, 0.0, 1.0), tuple[np.float64 | Any, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f32_n, 0.0, 1.0), tuple[np.float64 | Any, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f64_n, 0.0, 1.0), tuple[np.float64 | Any, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c64_n, 0.0, 1.0), tuple[np.complex128 | Any, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f80_n, 0.0, 1.0), tuple[npc.floating80 | Any, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c128_n, 0.0, 1.0), tuple[np.complex128 | Any, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_c160_n, 0.0, 1.0), tuple[npc.complexfloating160 | Any, None])  # pyrefly:ignore[assert-type]
assert_subtype[tuple[np.timedelta64, None]](fixed_quad(_f_m64_n, 0.0, 1.0))
assert_type(fixed_quad(_f_obj_n, 0.0, 1.0), tuple[Any, None])
assert_subtype[tuple[np.float64, None]](fixed_quad(lambda x: x, 0.0, 1.0))
assert_type(fixed_quad(_f_f64_1, 0, _i64_0d), tuple[np.float64, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f64_1, _f64_arr_0d, _f64_arr_0d), tuple[np.float64, None])  # pyrefly:ignore[assert-type]
assert_type(fixed_quad(_f_f64_3, 0, 1), tuple[onp.ArrayND[np.float64] | Any, None])
assert_type(fixed_quad(_f_c128_3, 0, 1), tuple[onp.ArrayND[np.complex128] | Any, None])
assert_type(fixed_quad(_f_f80_3, 0, 1), tuple[onp.ArrayND[npc.floating80] | Any, None])
assert_type(fixed_quad(_f_py_0n, 0, 1), tuple[onp.ArrayND[np.float64] | Any, None])
assert_type(fixed_quad(_f_py_c_0n, 0, 1), tuple[onp.ArrayND[np.complex128] | Any, None])
assert_type(fixed_quad(xp.sin, xp.asarray(0.0), 1.0), tuple[Array, None])
assert_type(fixed_quad(xp.sin, 0.0, xp.asarray(1.0)), tuple[Array, None])

###
# qmc_quad

_r = qmc_quad(lambda x: x, 0, 1)
_r = qmc_quad(lambda x: x, [0, -1], [1, 1])
assert_type(_r.integral, np.float64)
assert_type(_r.standard_error, np.float64)
assert_type(qmc_quad(_f_f64_0n, 0, 1).integral, np.float64)
assert_type(qmc_quad(_f_b1_n, 0, 1).integral, np.float64)
assert_type(qmc_quad(_f_py_0, 0, 1).integral, np.float64)
assert_type(qmc_quad(lambda x: xp.sum(x, axis=0), xp.zeros(2), xp.ones(2)).integral, Array)
assert_type(qmc_quad(lambda x: xp.sum(x, axis=0), 0, xp.ones(2)).integral, Array)

###
# newton-cotes

assert_type(newton_cotes(5), tuple[onp.Array1D[np.float64], float])
assert_type(newton_cotes(rn=5), tuple[onp.Array1D[np.float64], float])
assert_type(newton_cotes(5, 1), tuple[onp.Array1D[np.float64], float])
assert_type(newton_cotes(5, equal=1), tuple[onp.Array1D[np.float64], float])
assert_type(newton_cotes(rn=5, equal=1), tuple[onp.Array1D[np.float64], float])
assert_type(newton_cotes(_i64_0d), tuple[onp.Array1D[np.float64], float])
assert_type(newton_cotes(_f64_1d), tuple[onp.Array1D[np.float64], float])
