# type-tests for `linalg/_solvers.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import (
    solve_continuous_are,
    solve_continuous_lyapunov,
    solve_discrete_are,
    solve_discrete_lyapunov,
    solve_lyapunov,
    solve_sylvester,
)

###

_bool_nd: onp.ArrayND[np.bool]
_i8_nd: onp.ArrayND[np.int8]
_i32_nd: onp.ArrayND[np.int32]
_f16_nd: onp.ArrayND[np.float16]
_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_f80_nd: onp.ArrayND[np.float128]
_c64_nd: onp.ArrayND[np.complex64]
_c128_nd: onp.ArrayND[np.complex128]
_c160_nd: onp.ArrayND[np.complex256]
_any_nd: onp.ArrayND[Any]
_py_f: float
_py_c: complex
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

###
# solve_sylvester

assert_type(solve_sylvester(_f32_nd, _f32_nd, _f32_nd), onp.ArrayND[np.float32])
assert_type(solve_sylvester(_f32_nd, _f32_nd, _i8_nd), onp.ArrayND[np.float32])
assert_type(solve_sylvester(_f32_nd, _f32_nd, _i32_nd), onp.ArrayND[np.float64])
assert_type(solve_sylvester(_i8_nd, _f32_nd, _f32_nd), onp.ArrayND[np.float64 | Any])
assert_type(solve_sylvester(_f32_nd, _f64_nd, _f32_nd), onp.ArrayND[np.float64])
assert_type(solve_sylvester(_f32_nd, _f32_nd, _py_f_2d), onp.ArrayND[np.float64])
assert_type(solve_sylvester(_i8_nd, _i8_nd, _i8_nd), onp.ArrayND[np.float64 | Any])
assert_type(solve_sylvester(_i8_nd, _f64_nd, _f32_nd), onp.ArrayND[np.float64])
assert_type(solve_sylvester(_i8_nd, _f32_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_sylvester(_f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_sylvester(_py_f_2d, _py_f_2d, _py_f_2d), onp.ArrayND[np.float64])

assert_type(solve_sylvester(_c64_nd, _c64_nd, _c64_nd), onp.ArrayND[np.complex64])
assert_type(solve_sylvester(_c64_nd, _f32_nd, _i8_nd), onp.ArrayND[np.complex64])
assert_type(solve_sylvester(_f32_nd, _c64_nd, _i8_nd), onp.ArrayND[np.complex64])
assert_type(solve_sylvester(_f32_nd, _f32_nd, _c64_nd), onp.ArrayND[np.complex64])
assert_type(solve_sylvester(_c64_nd, _c64_nd, _i32_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_c64_nd, _c64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_c64_nd, _f64_nd, _f32_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_f64_nd, _c64_nd, _f32_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_f64_nd, _f32_nd, _c64_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_c64_nd, _f32_nd, _py_f_2d), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_c128_nd, _c64_nd, _c64_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_c128_nd, _f64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_f64_nd, _c128_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_f64_nd, _f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_f32_nd, _f32_nd, _py_c_2d), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_py_c_2d, _py_c_2d, _py_c_2d), onp.ArrayND[np.complex128])

assert_type(solve_sylvester(_bool_nd, _f64_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_sylvester(_f64_nd, _f16_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_sylvester(_f64_nd, _f64_nd, _f80_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_sylvester(_c160_nd, _c160_nd, _c160_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](solve_sylvester(_any_nd, _any_nd, _any_nd))
assert_type(solve_sylvester(_f32_nd, _c64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(_f32_nd, _f64_nd, _c64_nd), onp.ArrayND[np.complex128])
assert_type(solve_sylvester(xp.eye(3), xp.eye(3), xp.eye(3)), Array)

###
# solve_continuous_lyapunov

assert_type(solve_continuous_lyapunov(_f32_nd, _f32_nd), onp.ArrayND[np.float32])
assert_type(solve_continuous_lyapunov(_f32_nd, _i8_nd), onp.ArrayND[np.float32])
assert_type(solve_continuous_lyapunov(_f32_nd, _i32_nd), onp.ArrayND[np.float64])
assert_type(solve_continuous_lyapunov(_i8_nd, _f32_nd), onp.ArrayND[np.float64 | Any])
assert_type(solve_continuous_lyapunov(_i8_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_continuous_lyapunov(_f32_nd, _py_f_2d), onp.ArrayND[np.float64])
assert_type(solve_continuous_lyapunov(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_continuous_lyapunov(_py_f_2d, _py_f_2d), onp.ArrayND[np.float64])
assert_type(solve_continuous_lyapunov(_py_f, _py_f), onp.ArrayND[np.float64 | Any])

assert_type(solve_continuous_lyapunov(_c64_nd, _c64_nd), onp.ArrayND[np.complex64])
assert_type(solve_continuous_lyapunov(_c64_nd, _i8_nd), onp.ArrayND[np.complex64])
assert_type(solve_continuous_lyapunov(_f32_nd, _c64_nd), onp.ArrayND[np.complex64])
assert_type(solve_continuous_lyapunov(_c64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_lyapunov(_f64_nd, _c64_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_lyapunov(_c128_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_lyapunov(_f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_lyapunov(_py_c_2d, _py_c_2d), onp.ArrayND[np.complex128])
assert_type(solve_continuous_lyapunov(_py_c, _py_f), onp.ArrayND[np.complex128 | Any])

assert_type(solve_continuous_lyapunov(_bool_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_lyapunov(_f64_nd, _f16_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_lyapunov(_f80_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_lyapunov(_c160_nd, _c160_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](solve_continuous_lyapunov(_any_nd, _any_nd))
assert_type(solve_continuous_lyapunov(xp.eye(3), xp.eye(3)), Array)

###
# solve_discrete_lyapunov

assert_type(solve_discrete_lyapunov(_f32_nd, _f32_nd), onp.ArrayND[np.float64 | Any])
assert_type(solve_discrete_lyapunov(_i8_nd, _i8_nd), onp.ArrayND[np.float64 | Any])
assert_type(solve_discrete_lyapunov(_f64_nd, _f64_nd, "bilinear"), onp.ArrayND[np.float64])
assert_type(solve_discrete_lyapunov(_py_f_2d, _py_f_2d), onp.ArrayND[np.float64])
assert_type(solve_discrete_lyapunov(_c64_nd, _c64_nd), onp.ArrayND[np.complex128 | Any])
assert_type(solve_discrete_lyapunov(_f32_nd, _c64_nd), onp.ArrayND[np.complex128 | Any])
assert_type(solve_discrete_lyapunov(_c128_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_lyapunov(_f64_nd, _c128_nd, method="direct"), onp.ArrayND[np.complex128])
assert_type(solve_discrete_lyapunov(_py_c_2d, _py_c_2d), onp.ArrayND[np.complex128])

assert_type(solve_discrete_lyapunov(_bool_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_lyapunov(_f64_nd, _f16_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_lyapunov(_f80_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_lyapunov(_c160_nd, _c160_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](solve_discrete_lyapunov(_any_nd, _any_nd))
assert_type(solve_discrete_lyapunov(xp.zeros((3, 3)), xp.eye(3)), Array)

###
# solve_continuous_are

assert_type(solve_continuous_are(_f32_nd, _f32_nd, _f32_nd, _f32_nd), onp.ArrayND[np.float64])
assert_type(solve_continuous_are(_i8_nd, _i8_nd, _i8_nd, _i8_nd), onp.ArrayND[np.float64])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_continuous_are(_py_f_2d, _py_f_2d, _py_f_2d, _py_f_2d), onp.ArrayND[np.float64])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _py_f), onp.ArrayND[np.float64])

assert_type(solve_continuous_are(_c64_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_c128_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _c128_nd, _f64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _c128_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, e=_c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, s=_c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_py_c_2d, _py_c_2d, _py_c_2d, _py_c_2d), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_c128_nd, _f64_nd, _f64_nd, _py_f), onp.ArrayND[np.complex128])
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _py_c), onp.ArrayND[np.complex128])

assert_type(solve_continuous_are(_f16_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_are(_f64_nd, _bool_nd, _f64_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f80_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _c160_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f16_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd, _f80_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_continuous_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, s=_f80_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](solve_continuous_are(_any_nd, _any_nd, _any_nd, _any_nd))
assert_type(solve_continuous_are(xp.eye(3), xp.eye(3), xp.eye(3), xp.eye(3)), Array)

###
# solve_discrete_are

assert_type(solve_discrete_are(_f32_nd, _f32_nd, _f32_nd, _f32_nd), onp.ArrayND[np.float64])
assert_type(solve_discrete_are(_i8_nd, _i8_nd, _i8_nd, _i8_nd), onp.ArrayND[np.float64])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_discrete_are(_py_f_2d, _py_f_2d, _py_f_2d, _py_f_2d), onp.ArrayND[np.float64])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _py_f), onp.ArrayND[np.float64])

assert_type(solve_discrete_are(_c64_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_c128_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _c128_nd, _f64_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _c128_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, e=_c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd, _c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, s=_c128_nd), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_py_c_2d, _py_c_2d, _py_c_2d, _py_c_2d), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_c128_nd, _f64_nd, _f64_nd, _py_f), onp.ArrayND[np.complex128])
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _py_c), onp.ArrayND[np.complex128])

assert_type(solve_discrete_are(_f16_nd, _f64_nd, _f64_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_are(_f64_nd, _bool_nd, _f64_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f80_nd, _f64_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _c160_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f16_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, _f64_nd, _f80_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(solve_discrete_are(_f64_nd, _f64_nd, _f64_nd, _f64_nd, s=_f80_nd), onp.ArrayND[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](solve_discrete_are(_any_nd, _any_nd, _any_nd, _any_nd))
assert_type(solve_discrete_are(xp.eye(3), xp.eye(3), xp.eye(3), xp.eye(3)), Array)

###
# solve_lyapunov  (alias for solve_continuous_lyapunov)

assert_type(solve_lyapunov(_f32_nd, _f32_nd), onp.ArrayND[np.float32])
assert_type(solve_lyapunov(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(solve_lyapunov(_c64_nd, _c64_nd), onp.ArrayND[np.complex64])
assert_type(solve_lyapunov(_c128_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(solve_lyapunov(_f64_nd, _c128_nd), onp.ArrayND[np.complex128])
