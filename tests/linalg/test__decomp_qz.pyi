# type-tests for `linalg/_decomp_qz.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import ordqz, qz

###

type _Tuple4[T] = tuple[T, T, T, T]
type _Tuple2C3[T, CT] = tuple[T, T, CT, T, T, T]

###

_bool_2d: onp.Array2D[np.bool]
_i8_2d: onp.Array2D[np.int8]
_i32_2d: onp.Array2D[np.int32]
_f16_2d: onp.Array2D[np.float16]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f80_2d: onp.Array2D[np.float128]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]
_c160_2d: onp.Array2D[np.complex256]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]
_any_2d: onp.Array2D[Any]

def _sort(alpha: onp.ArrayND[np.complex128], beta: onp.ArrayND[np.float64], /) -> onp.ArrayND[np.bool]: ...

###
# qz

assert_type(qz(_i8_2d, _i8_2d), _Tuple4[onp.ArrayND[np.float32]])
assert_type(qz(_f32_2d, _f32_2d), _Tuple4[onp.ArrayND[np.float32]])
assert_type(qz(_i32_2d, _f32_2d), _Tuple4[onp.ArrayND[np.float64]])
assert_type(qz(_f32_2d, _f64_2d), _Tuple4[onp.ArrayND[np.float64]])
assert_type(qz(_f64_2d, _f32_2d), _Tuple4[onp.ArrayND[np.float64]])
assert_type(qz(_f64_2d, _f64_2d), _Tuple4[onp.ArrayND[np.float64]])
assert_type(qz(_f64_3d, _f64_3d), _Tuple4[onp.ArrayND[np.float64]])
assert_type(qz(_py_f_2d, _py_f_2d), _Tuple4[onp.ArrayND[np.float64]])
assert_type(qz(_c64_2d, _c64_2d), _Tuple4[onp.ArrayND[np.complex64]])
assert_type(qz(_c64_2d, _f32_2d), _Tuple4[onp.ArrayND[np.complex64]])
assert_type(qz(_f32_2d, _c64_2d), _Tuple4[onp.ArrayND[np.complex64]])
assert_type(qz(_c64_2d, _f64_2d), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_f64_2d, _c64_2d), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_c128_2d, _f32_2d), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_f32_2d, _c128_2d), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_c128_2d, _c128_2d), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_py_c_2d, _py_c_2d), _Tuple4[onp.ArrayND[np.complex128]])

assert_type(qz(_i8_2d, _i8_2d, "complex"), _Tuple4[onp.ArrayND[np.complex64]])
assert_type(qz(_f32_2d, _f32_2d, "complex"), _Tuple4[onp.ArrayND[np.complex64]])
assert_type(qz(_c64_2d, _f32_2d, "complex"), _Tuple4[onp.ArrayND[np.complex64]])
assert_type(qz(_f32_2d, _f64_2d, "complex"), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_f64_2d, _f64_2d, output="complex"), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_c128_2d, _c64_2d, "complex"), _Tuple4[onp.ArrayND[np.complex128]])
assert_type(qz(_py_c_2d, _py_c_2d, "complex"), _Tuple4[onp.ArrayND[np.complex128]])

assert_type(qz(_bool_2d, _f64_2d), _Tuple4[onp.ArrayND[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(qz(_f16_2d, _f16_2d), _Tuple4[onp.ArrayND[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(qz(_f64_2d, _f80_2d), _Tuple4[onp.ArrayND[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(qz(_c160_2d, _c160_2d), _Tuple4[onp.ArrayND[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(qz(_f80_2d, _f80_2d, "complex"), _Tuple4[onp.ArrayND[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[_Tuple4[onp.ArrayND[np.float64]]](qz(_any_2d, _any_2d))
assert_subtype[_Tuple4[onp.ArrayND[np.complex128]]](qz(_any_2d, _any_2d, "complex"))
assert_type(qz(xp.eye(3), xp.eye(3)), _Tuple4[Array])
assert_type(qz(_f64_2d, _f64_2d, lwork=None), _Tuple4[onp.ArrayND[np.float64 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

###
# ordqz

assert_type(ordqz(_i8_2d, _i8_2d), _Tuple2C3[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(ordqz(_f32_2d, _f32_2d), _Tuple2C3[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(ordqz(_i32_2d, _f32_2d), _Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(ordqz(_f32_2d, _f64_2d), _Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(ordqz(_f64_2d, _f32_2d), _Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(ordqz(_f64_2d, _f64_2d), _Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(ordqz(_f64_3d, _f64_3d), _Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(ordqz(_py_f_2d, _py_f_2d), _Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(ordqz(_c64_2d, _c64_2d), _Tuple2C3[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(ordqz(_c64_2d, _f32_2d), _Tuple2C3[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(ordqz(_f32_2d, _c64_2d), _Tuple2C3[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(ordqz(_c64_2d, _f64_2d), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_f64_2d, _c64_2d), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_c128_2d, _f32_2d), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_f32_2d, _c128_2d), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_c128_2d, _c128_2d), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_py_c_2d, _py_c_2d), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])

assert_type(ordqz(_f32_2d, _f32_2d, "lhp", "complex"), _Tuple2C3[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(ordqz(_c64_2d, _i8_2d, output="complex"), _Tuple2C3[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(ordqz(_f32_2d, _f64_2d, "lhp", "complex"), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_c128_2d, _c64_2d, "lhp", "complex"), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_c128_2d, _c128_2d, output="complex"), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(ordqz(_py_c_2d, _py_c_2d, output="complex"), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])

assert_type(ordqz(_bool_2d, _f64_2d), _Tuple2C3[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.complex128 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(ordqz(_f16_2d, _f16_2d), _Tuple2C3[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.complex128 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(ordqz(_f64_2d, _f80_2d), _Tuple2C3[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.complex128 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(ordqz(_c160_2d, _c160_2d), _Tuple2C3[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.complex128 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(ordqz(_f80_2d, _f80_2d, "lhp", "complex"), _Tuple2C3[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.complex128 | Any]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[_Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]]](ordqz(_any_2d, _any_2d))
assert_subtype[_Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]](ordqz(_any_2d, _any_2d, "lhp", "complex"))
assert_subtype[_Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]](ordqz(_any_2d, _any_2d, output="complex"))

assert_type(ordqz(_f64_2d, _f64_2d, _sort), _Tuple2C3[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(ordqz(_f64_2d, _c128_2d, output="complex"), _Tuple2C3[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
