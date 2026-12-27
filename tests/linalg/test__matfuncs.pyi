# type-tests for `linalg/_matfuncs.pyi`

from collections.abc import Callable
from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import (
    coshm,
    cosm,
    expm,
    fractional_matrix_power,
    funm,
    khatri_rao,
    logm,
    signm,
    sinhm,
    sinm,
    sqrtm,
    tanhm,
    tanm,
)

###

_py_c_0d: complex
_py_i_2d: list[list[int]]
_py_i_3d: list[list[list[int]]]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]
_py_c_2d: list[list[complex]]
_py_c_3d: list[list[list[complex]]]

_bool_2d: onp.Array2D[np.bool_]
_i8_2d: onp.Array2D[np.int8]

_i32_2d: onp.Array2D[np.int32]
_u64_2d: onp.Array2D[np.uint64]
_i32_nd: onp.ArrayND[np.int32]

_f16_2d: onp.Array2D[np.float16]

_f32_2d: onp.Array2D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_f80_2d: onp.Array2D[np.float128]

_c64_2d: onp.Array2D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64]

_c128_2d: onp.Array2D[np.complex128]
_c128_3d: onp.Array3D[np.complex128]
_c128_nd: onp.ArrayND[np.complex128]

_c160_nd: onp.ArrayND[np.complex256]

_func_c64: Callable[[onp.Array1D[np.complex64]], onp.ToComplexND]
_func_c128: Callable[[onp.Array1D[np.complex128]], onp.ToComplexND]

###
# expm / cosm / sinm / tanm / coshm / sinhm / tanhm
# (same overload structure, except that the hyperbolic ones reject `bool` input)

assert_type(expm(_py_f_2d), onp.Array2D[np.float64])
assert_type(expm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(expm(_bool_2d), onp.Array2D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(expm(_f16_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(expm(_i32_2d), onp.Array2D[np.float64])
assert_type(expm(_f32_2d), onp.Array2D[np.float32])
assert_type(expm(_f64_2d), onp.Array2D[np.float64])
assert_type(expm(_c64_2d), onp.Array2D[np.complex64])
assert_type(expm(_c128_2d), onp.Array2D[np.complex128])
assert_type(expm(_py_f_3d), onp.Array3D[np.float64])
assert_type(expm(_f64_3d), onp.Array3D[np.float64])
assert_type(expm(_c128_3d), onp.Array3D[np.complex128])
assert_type(expm(_i32_nd), onp.ArrayND[np.float64])
assert_type(expm(_f32_nd), onp.ArrayND[np.float32])
assert_type(expm(_f64_nd), onp.ArrayND[np.float64])
assert_type(expm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(expm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(expm(_py_c_0d), onp.ArrayND[Any, tuple[int, int] | tuple[Any, ...]])
assert_type(expm(_py_c_3d), onp.Array3D[np.complex128])

assert_type(cosm(_py_f_2d), onp.Array2D[np.float64])
assert_type(cosm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(cosm(_bool_2d), onp.Array2D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(cosm(_f16_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(cosm(_i32_2d), onp.Array2D[np.float64])
assert_type(cosm(_f32_2d), onp.Array2D[np.float32])
assert_type(cosm(_f64_2d), onp.Array2D[np.float64])
assert_type(cosm(_c64_2d), onp.Array2D[np.complex64])
assert_type(cosm(_c128_2d), onp.Array2D[np.complex128])
assert_type(cosm(_py_f_3d), onp.Array3D[np.float64])
assert_type(cosm(_f64_3d), onp.Array3D[np.float64])
assert_type(cosm(_c128_3d), onp.Array3D[np.complex128])
assert_type(cosm(_i32_nd), onp.ArrayND[np.float64])
assert_type(cosm(_f32_nd), onp.ArrayND[np.float32])
assert_type(cosm(_f64_nd), onp.ArrayND[np.float64])
assert_type(cosm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(cosm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(cosm(_py_c_3d), onp.Array3D[np.complex128])

assert_type(sinm(_py_f_2d), onp.Array2D[np.float64])
assert_type(sinm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(sinm(_bool_2d), onp.Array2D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sinm(_f16_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sinm(_i32_2d), onp.Array2D[np.float64])
assert_type(sinm(_f32_2d), onp.Array2D[np.float32])
assert_type(sinm(_f64_2d), onp.Array2D[np.float64])
assert_type(sinm(_c64_2d), onp.Array2D[np.complex64])
assert_type(sinm(_c128_2d), onp.Array2D[np.complex128])
assert_type(sinm(_py_f_3d), onp.Array3D[np.float64])
assert_type(sinm(_f64_3d), onp.Array3D[np.float64])
assert_type(sinm(_c128_3d), onp.Array3D[np.complex128])
assert_type(sinm(_i32_nd), onp.ArrayND[np.float64])
assert_type(sinm(_f32_nd), onp.ArrayND[np.float32])
assert_type(sinm(_f64_nd), onp.ArrayND[np.float64])
assert_type(sinm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(sinm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(sinm(_py_c_3d), onp.Array3D[np.complex128])

assert_type(tanm(_py_f_2d), onp.Array2D[np.float64])
assert_type(tanm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(tanm(_bool_2d), onp.Array2D[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(tanm(_f16_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(tanm(_i32_2d), onp.Array2D[np.float64])
assert_type(tanm(_f32_2d), onp.Array2D[np.float32])
assert_type(tanm(_f64_2d), onp.Array2D[np.float64])
assert_type(tanm(_c64_2d), onp.Array2D[np.complex64])
assert_type(tanm(_c128_2d), onp.Array2D[np.complex128])
assert_type(tanm(_py_f_3d), onp.Array3D[np.float64])
assert_type(tanm(_f64_3d), onp.Array3D[np.float64])
assert_type(tanm(_c128_3d), onp.Array3D[np.complex128])
assert_type(tanm(_i32_nd), onp.ArrayND[np.float64])
assert_type(tanm(_f32_nd), onp.ArrayND[np.float32])
assert_type(tanm(_f64_nd), onp.ArrayND[np.float64])
assert_type(tanm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(tanm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(tanm(_py_c_3d), onp.Array3D[np.complex128])

assert_type(coshm(_py_f_2d), onp.Array2D[np.float64])
assert_type(coshm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(coshm(_f16_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(coshm(_i32_2d), onp.Array2D[np.float64])
assert_type(coshm(_f32_2d), onp.Array2D[np.float32])
assert_type(coshm(_f64_2d), onp.Array2D[np.float64])
assert_type(coshm(_c64_2d), onp.Array2D[np.complex64])
assert_type(coshm(_c128_2d), onp.Array2D[np.complex128])
assert_type(coshm(_py_f_3d), onp.Array3D[np.float64])
assert_type(coshm(_f64_3d), onp.Array3D[np.float64])
assert_type(coshm(_c128_3d), onp.Array3D[np.complex128])
assert_type(coshm(_i32_nd), onp.ArrayND[np.float64])
assert_type(coshm(_f32_nd), onp.ArrayND[np.float32])
assert_type(coshm(_f64_nd), onp.ArrayND[np.float64])
assert_type(coshm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(coshm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(coshm(_py_c_3d), onp.Array3D[np.complex128])

assert_type(sinhm(_py_f_2d), onp.Array2D[np.float64])
assert_type(sinhm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(sinhm(_f16_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sinhm(_i32_2d), onp.Array2D[np.float64])
assert_type(sinhm(_f32_2d), onp.Array2D[np.float32])
assert_type(sinhm(_f64_2d), onp.Array2D[np.float64])
assert_type(sinhm(_c64_2d), onp.Array2D[np.complex64])
assert_type(sinhm(_c128_2d), onp.Array2D[np.complex128])
assert_type(sinhm(_py_f_3d), onp.Array3D[np.float64])
assert_type(sinhm(_f64_3d), onp.Array3D[np.float64])
assert_type(sinhm(_c128_3d), onp.Array3D[np.complex128])
assert_type(sinhm(_i32_nd), onp.ArrayND[np.float64])
assert_type(sinhm(_f32_nd), onp.ArrayND[np.float32])
assert_type(sinhm(_f64_nd), onp.ArrayND[np.float64])
assert_type(sinhm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(sinhm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(sinhm(_py_c_3d), onp.Array3D[np.complex128])

assert_type(tanhm(_py_f_2d), onp.Array2D[np.float64])
assert_type(tanhm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(tanhm(_f16_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(tanhm(_i32_2d), onp.Array2D[np.float64])
assert_type(tanhm(_f32_2d), onp.Array2D[np.float32])
assert_type(tanhm(_f64_2d), onp.Array2D[np.float64])
assert_type(tanhm(_c64_2d), onp.Array2D[np.complex64])
assert_type(tanhm(_c128_2d), onp.Array2D[np.complex128])
assert_type(tanhm(_py_f_3d), onp.Array3D[np.float64])
assert_type(tanhm(_f64_3d), onp.Array3D[np.float64])
assert_type(tanhm(_c128_3d), onp.Array3D[np.complex128])
assert_type(tanhm(_i32_nd), onp.ArrayND[np.float64])
assert_type(tanhm(_f32_nd), onp.ArrayND[np.float32])
assert_type(tanhm(_f64_nd), onp.ArrayND[np.float64])
assert_type(tanhm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(tanhm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(tanhm(_py_c_3d), onp.Array3D[np.complex128])
assert_type(expm(xp.eye(3)), Array)
assert_type(cosm(xp.eye(3)), Array)
assert_type(sinm(xp.eye(3)), Array)
assert_type(tanm(xp.eye(3)), Array)
assert_type(coshm(xp.eye(3)), Array)
assert_type(sinhm(xp.eye(3)), Array)
assert_type(tanhm(xp.eye(3)), Array)

###
# sqrtm

assert_type(sqrtm(_py_f_2d), onp.Array2D[np.float64 | np.complex128])
assert_type(sqrtm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(sqrtm(_bool_2d), onp.Array2D[np.float64 | np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sqrtm(_i32_2d), onp.Array2D[np.float64 | np.complex128])
assert_type(sqrtm(_f32_2d), onp.Array2D[np.float32 | np.complex64])
assert_type(sqrtm(_f64_2d), onp.Array2D[np.float64 | np.complex128])
assert_type(sqrtm(_c64_2d), onp.Array2D[np.complex64])
assert_type(sqrtm(_c128_2d), onp.Array2D[np.complex128])

assert_type(sqrtm(_py_f_3d), onp.Array3D[np.float64 | np.complex128])
assert_type(sqrtm(_py_c_3d), onp.Array3D[np.complex128])
assert_type(sqrtm(_f64_3d), onp.Array3D[np.float64 | np.complex128])
assert_type(sqrtm(_c128_3d), onp.Array3D[np.complex128])

assert_type(sqrtm(_i32_nd), onp.ArrayND[np.float64 | np.complex128])
assert_type(sqrtm(_f32_nd), onp.ArrayND[np.float32 | np.complex64])
assert_type(sqrtm(_f64_nd), onp.ArrayND[np.float64 | np.complex128])
assert_type(sqrtm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(sqrtm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(sqrtm(_c160_nd), onp.ArrayND[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sqrtm(_py_c_0d), onp.ArrayND[Any, tuple[int, int] | tuple[Any, ...]])
assert_type(sqrtm(xp.eye(3)), Array)

###
# logm

assert_type(logm(_py_f_2d), onp.Array2D[np.float64 | np.complex128])
assert_type(logm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(logm(_bool_2d), onp.Array2D[np.float64 | np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(logm(_i32_2d), onp.Array2D[np.float64 | np.complex128])
assert_type(logm(_f32_2d), onp.Array2D[np.float32 | Any])
assert_type(logm(_f64_2d), onp.Array2D[np.float64 | np.complex128])
assert_type(logm(_c64_2d), onp.Array2D[np.complex128])
assert_type(logm(_c128_2d), onp.Array2D[np.complex128])

assert_type(logm(_py_f_3d), onp.Array3D[np.float64 | np.complex128])
assert_type(logm(_py_c_3d), onp.Array3D[np.complex128])
assert_type(logm(_f64_3d), onp.Array3D[np.float64 | np.complex128])
assert_type(logm(_c128_3d), onp.Array3D[np.complex128])

assert_type(logm(_i32_nd), onp.ArrayND[np.float64 | np.complex128])
assert_type(logm(_f32_nd), onp.ArrayND[np.float32 | Any])
assert_type(logm(_f64_nd), onp.ArrayND[np.float64 | np.complex128])
assert_type(logm(_c64_nd), onp.ArrayND[np.complex128])
assert_type(logm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(logm(_c160_nd), onp.ArrayND[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(logm(xp.eye(3)), Array)

###
# signm

assert_type(signm(_py_f_2d), onp.Array2D[np.float64])
assert_type(signm(_py_c_2d), onp.Array2D[np.complex128])
assert_type(signm(_bool_2d), onp.Array2D[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(signm(_i32_2d), onp.Array2D[np.float64])
assert_type(signm(_f32_2d), onp.Array2D[np.float32])
assert_type(signm(_f64_2d), onp.Array2D[np.float64])
assert_type(signm(_c64_2d), onp.Array2D[np.complex64])
assert_type(signm(_c128_2d), onp.Array2D[np.complex128])

assert_type(signm(_py_f_3d), onp.Array3D[np.float64])
assert_type(signm(_py_c_3d), onp.Array3D[np.complex128])
assert_type(signm(_f64_3d), onp.Array3D[np.float64])
assert_type(signm(_c128_3d), onp.Array3D[np.complex128])

assert_type(signm(_i32_nd), onp.ArrayND[np.float64])
assert_type(signm(_f32_nd), onp.ArrayND[np.float32])
assert_type(signm(_f64_nd), onp.ArrayND[np.float64])
assert_type(signm(_c64_nd), onp.ArrayND[np.complex64])
assert_type(signm(_c128_nd), onp.ArrayND[np.complex128])
assert_type(signm(_c160_nd), onp.ArrayND[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(signm(xp.eye(3)), Array)

###
# funm
# NOTE: `assert_subtype` because mypy infers `Any` when multiple overloads match with `Any`-typed arguments

assert_subtype[onp.Array2D[np.float64 | np.complex128]](funm(_py_f_2d, _func_c128))
assert_subtype[onp.Array2D[np.complex128]](funm(_py_c_2d, _func_c128))
assert_type(funm(_bool_2d, _func_c64), onp.Array2D[npc.inexact64 | npc.inexact32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[onp.Array2D[np.float64 | np.complex128]](funm(_i32_2d, _func_c128))
assert_subtype[onp.Array2D[np.float32 | np.complex64]](funm(_f32_2d, _func_c64))
assert_subtype[onp.Array2D[np.float64 | np.complex128]](funm(_f64_2d, _func_c128))
assert_subtype[onp.Array2D[np.complex64]](funm(_c64_2d, _func_c64))
assert_subtype[onp.Array2D[np.complex128]](funm(_c128_2d, _func_c128))
assert_type(funm(_f16_2d, _func_c64), onp.Array2D[npc.inexact64 | npc.inexact32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(funm(_f80_2d, _func_c128), onp.Array2D[npc.inexact64 | npc.inexact32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.Array3D[np.float64 | np.complex128]](funm(_py_f_3d, _func_c128))
assert_subtype[onp.Array3D[np.float64 | np.complex128]](funm(_f64_3d, _func_c128))
assert_subtype[onp.Array3D[np.complex128]](funm(_c128_3d, _func_c128))

assert_subtype[onp.ArrayND[np.float64 | np.complex128]](funm(_f64_nd, _func_c128))
assert_subtype[onp.ArrayND[np.complex64]](funm(_c64_nd, _func_c64))
assert_subtype[onp.ArrayND[np.complex128]](funm(_c128_nd, _func_c128))
assert_type(funm(_c160_nd, _func_c128), onp.ArrayND[npc.inexact64 | npc.inexact32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[tuple[onp.Array2D[np.float64 | np.complex128], np.float64]](funm(_f64_2d, _func_c128, False))
assert_subtype[tuple[onp.Array2D[np.complex128], np.float64]](funm(_c128_2d, _func_c128, False))
assert_subtype[tuple[onp.ArrayND[np.float64 | np.complex128], np.float64]](funm(_f64_nd, _func_c128, False))
assert_subtype[tuple[onp.ArrayND[np.complex128], np.float64]](funm(_c128_nd, _func_c128, False))
assert_subtype[tuple[onp.Array2D[np.float32 | np.complex64], np.float32]](funm(_f32_2d, _func_c64, False))
assert_subtype[tuple[onp.ArrayND[np.complex64], np.float32]](funm(_c64_nd, _func_c64, False))
assert_subtype[tuple[onp.Array2D[np.float64 | np.complex128], np.float64]](funm(_i32_2d, _func_c128, False))
assert_type(funm(_f64_3d, np.sin, False)[1], np.float64 | Any)
assert_type(funm(_f32_2d, np.sin, False)[1], np.float32 | Any)
assert_type(funm(_c128_3d, np.sin, False)[1], np.float64 | Any)
assert_type(funm(_c64_nd, np.sin, False)[1], np.float32 | Any)
assert_subtype[onp.Array3D[np.complex128]](funm(_py_c_3d, _func_c128))
assert_type(funm(_py_c_2d, np.sin, False)[1], np.float64 | Any)

###
# khatri_rao

assert_subtype[onp.Array2D[npc.integer]](khatri_rao(_i32_2d, _i32_2d))
assert_type(khatri_rao(_f32_2d, _f32_2d), onp.Array2D[np.float32])
assert_type(khatri_rao(_f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(khatri_rao(_c64_2d, _c64_2d), onp.Array2D[np.complex64])
assert_type(khatri_rao(_c128_2d, _c128_2d), onp.Array2D[np.complex128])

assert_type(khatri_rao(_f64_2d, _f64_3d), onp.Array3D[np.float64])
assert_type(khatri_rao(_f64_3d, _f64_3d), onp.Array3D[np.float64])
assert_type(khatri_rao(_f64_3d, _f64_2d), onp.Array3D[np.float64])
assert_type(khatri_rao(_c128_3d, _c128_3d), onp.Array3D[np.complex128])

assert_subtype[onp.ArrayND[np.int32 | np.int64]](khatri_rao(_i32_nd, _i32_nd))
assert_type(khatri_rao(_f32_nd, _f32_nd), onp.ArrayND[np.float32])
assert_type(khatri_rao(_f64_nd, _f64_2d), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float64]](khatri_rao(_f64_2d, _f64_nd))
assert_type(khatri_rao(_c64_nd, _c64_nd), onp.ArrayND[np.complex64])
assert_type(khatri_rao(_c128_nd, _c128_nd), onp.ArrayND[np.complex128])

assert_subtype[onp.ArrayND[np.float64]](khatri_rao(_f32_2d, _f64_2d))
assert_type(khatri_rao(_f64_2d, _f32_2d), onp.ArrayND[np.float64])
assert_type(khatri_rao(_i32_2d, _u64_2d), onp.ArrayND[np.int_ | Any])
assert_type(khatri_rao(_i32_2d, _f32_2d), onp.ArrayND[np.float64 | Any])
assert_type(khatri_rao(_c64_2d, _c128_2d), onp.ArrayND[np.complex128])
assert_type(khatri_rao(_c64_2d, _f64_2d), onp.ArrayND[np.complex128 | Any])

assert_type(khatri_rao(_py_i_2d, _py_i_2d), onp.Array2D[np.int_])
assert_type(khatri_rao(_py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(khatri_rao(_py_c_2d, _py_c_2d), onp.Array2D[np.complex128])
assert_type(khatri_rao(_py_f_2d, _py_c_2d), onp.ArrayND[np.complex128])

assert_type(khatri_rao(_py_i_3d, _py_i_3d), onp.Array3D[np.int_])
assert_type(khatri_rao(_py_f_3d, _py_f_3d), onp.Array3D[np.float64])
assert_type(khatri_rao(_py_c_3d, _py_c_3d), onp.Array3D[np.complex128])

assert_type(khatri_rao(_bool_2d, _f64_2d), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(khatri_rao(_f64_2d, _f16_2d), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(khatri_rao(_f80_2d, _f64_2d), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(khatri_rao(_c160_nd, _c128_2d), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(khatri_rao(_i8_2d, _f32_2d), onp.ArrayND[np.float32])
assert_type(khatri_rao(_f32_2d, _i8_2d), onp.ArrayND[np.float32])
assert_type(khatri_rao(_f32_2d, _c64_2d), onp.ArrayND[np.complex64])
assert_type(khatri_rao(_c64_2d, _f32_2d), onp.ArrayND[np.complex64])
assert_type(khatri_rao(_c128_2d, _c64_2d), onp.ArrayND[np.complex128])
assert_type(khatri_rao(_f64_2d, _c64_2d), onp.ArrayND[np.complex128 | Any])
assert_type(khatri_rao(xp.eye(3), xp.eye(3)), Array)

###
# fractional_matrix_power

assert_type(fractional_matrix_power(_i32_2d, 2), onp.Array2D[np.int32])
assert_type(fractional_matrix_power(_f32_2d, 2), onp.Array2D[np.float32])
assert_type(fractional_matrix_power(_f64_2d, 2), onp.Array2D[np.float64])
assert_type(fractional_matrix_power(_c64_2d, 2), onp.Array2D[np.complex64])
assert_type(fractional_matrix_power(_c128_2d, 2), onp.Array2D[np.complex128])
assert_type(fractional_matrix_power(_bool_2d, 2), onp.Array2D[np.bool_])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fractional_matrix_power(_f16_2d, 2), onp.Array2D[np.float16])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fractional_matrix_power(_f80_2d, 2), onp.Array2D[np.float128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(fractional_matrix_power(_f32_2d, -1), onp.Array2D[np.float32])
assert_type(fractional_matrix_power(_c128_2d, -1), onp.Array2D[np.complex128])
assert_type(fractional_matrix_power(_i32_2d, -1), onp.Array2D[np.int32 | np.float64])
assert_type(fractional_matrix_power(_bool_2d, -1), onp.Array2D[np.bool_ | np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(fractional_matrix_power(_i32_2d, 0.5), onp.Array2D[np.float64 | np.complex128])
assert_type(fractional_matrix_power(_f32_2d, 0.5), onp.Array2D[np.float32 | np.complex64])
assert_type(fractional_matrix_power(_f64_2d, 0.5), onp.Array2D[np.float64 | np.complex128])
assert_type(fractional_matrix_power(_c64_2d, 0.5), onp.Array2D[np.complex64])
assert_type(fractional_matrix_power(_c128_2d, 0.5), onp.Array2D[np.complex128])
assert_type(fractional_matrix_power(_bool_2d, 0.5), onp.Array2D[np.float64 | np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fractional_matrix_power(_f16_2d, 0.5), onp.Array2D[np.float32 | np.complex64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fractional_matrix_power(_f80_2d, 0.5), onp.Array2D[np.longdouble | np.clongdouble])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_type(fractional_matrix_power(_py_f_2d, 2), onp.Array2D[np.float64])
assert_type(fractional_matrix_power(_py_f_2d, 0.5), onp.Array2D[np.float64 | np.complex128])
assert_type(fractional_matrix_power(_py_c_2d, 0.5), onp.Array2D[np.complex128])
assert_type(fractional_matrix_power(_py_f_3d, 2), onp.Array3D[np.float64])
assert_type(fractional_matrix_power(_py_f_3d, 0.5), onp.Array3D[np.float64 | np.complex128])
assert_type(fractional_matrix_power(_py_c_3d, 2), onp.Array3D[np.complex128])

assert_type(fractional_matrix_power(_i32_nd, 2), onp.ArrayND[np.int32])
assert_type(fractional_matrix_power(_f32_nd, 2), onp.ArrayND[np.float32])
assert_type(fractional_matrix_power(_f64_nd, 2), onp.ArrayND[np.float64])
assert_type(fractional_matrix_power(_f64_nd, 0.5), onp.ArrayND[np.float64 | np.complex128])
assert_type(fractional_matrix_power(_c128_nd, np.float64(1.0)), onp.ArrayND[np.complex128])
assert_type(fractional_matrix_power(_c160_nd, 2), onp.ArrayND[np.complex256])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fractional_matrix_power(xp.eye(3), 0.5), Array)
