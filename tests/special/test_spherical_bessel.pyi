from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.special import spherical_in, spherical_jn, spherical_kn, spherical_yn

###

type _FloatND = onp.ArrayND[np.float64]

###

_n_scalar: int
_n_arr: onp.ArrayND[np.intp]
_z_float: float
_z_float_arr: onp.ArrayND[np.float64]
_z_f64_1d: onp.Array1D[np.float64]
_z_f32: np.float32
_z_f32_arr: onp.ArrayND[np.float32]
_z_f32_can: onp.CanArrayND[np.float32]
_z_c64: np.complex64
_z_any_arr: onp.ArrayND[Any]
_z_i8: np.int8
_z_i64: np.int64
_z_i32_arr: onp.ArrayND[np.int32]
_z_complex: complex
_z_complex_arr: onp.ArrayND[np.complex128]
_py_c_1d: list[complex]

###

# spherical_jn
assert_type(spherical_jn(_n_scalar, _z_float), np.float64)
assert_type(spherical_jn(_n_scalar, _z_float_arr), _FloatND)
assert_type(spherical_jn(_n_scalar, _z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_jn(_n_arr, _z_float), _FloatND)
assert_type(spherical_jn(_n_scalar, _z_complex), np.complex128 | Any)
assert_type(spherical_jn(_n_scalar, _z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_jn(_n_arr, _z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_jn(_n_scalar, _z_f32), np.float32)
assert_type(spherical_jn(_n_scalar, _z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_jn(_n_scalar, _z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_jn(_n_arr, _z_f32), onp.ArrayND[np.float32])
assert_type(spherical_jn(_n_scalar, _z_c64), np.complex64)
assert_subtype[onp.ArrayND[Any]](spherical_jn(_n_scalar, _z_any_arr))
assert_type(spherical_jn(_n_scalar, _z_i8), np.complex128 | Any)
assert_type(spherical_jn(_n_scalar, _z_i64), np.float64)
assert_type(spherical_jn(_n_scalar, _z_i32_arr), _FloatND)
assert_type(spherical_jn(_n_scalar, [1.0, 2.0]), _FloatND)
assert_type(spherical_jn(_n_scalar, _py_c_1d), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_jn(1, xp.ones(3)), Array)
assert_type(spherical_jn(xp.arange(3), 1.0), Array)

# spherical_yn
assert_type(spherical_yn(_n_scalar, _z_float), np.float64)
assert_type(spherical_yn(_n_scalar, _z_float_arr), _FloatND)
assert_type(spherical_yn(_n_scalar, _z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_yn(_n_arr, _z_float), _FloatND)
assert_type(spherical_yn(_n_scalar, _z_complex), np.complex128 | Any)
assert_type(spherical_yn(_n_scalar, _z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_yn(_n_arr, _z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_yn(_n_scalar, _z_f32), np.float32)
assert_type(spherical_yn(_n_scalar, _z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_yn(_n_scalar, _z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_yn(_n_arr, _z_f32), onp.ArrayND[np.float32])
assert_type(spherical_yn(_n_scalar, [1.0, 2.0]), _FloatND)
assert_type(spherical_yn(_n_scalar, _py_c_1d), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_yn(1, xp.ones(3)), Array)
assert_type(spherical_yn(xp.arange(3), 1.0), Array)

# spherical_in
assert_type(spherical_in(_n_scalar, _z_float), np.float64)
assert_type(spherical_in(_n_scalar, _z_float_arr), _FloatND)
assert_type(spherical_in(_n_scalar, _z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_in(_n_arr, _z_float), _FloatND)
assert_type(spherical_in(_n_scalar, _z_complex), np.complex128 | Any)
assert_type(spherical_in(_n_scalar, _z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_in(_n_arr, _z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_in(_n_scalar, _z_f32), np.float32)
assert_type(spherical_in(_n_scalar, _z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_in(_n_scalar, _z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_in(_n_arr, _z_f32), onp.ArrayND[np.float32])
assert_type(spherical_in(_n_scalar, [1.0, 2.0]), _FloatND)
assert_type(spherical_in(_n_scalar, _py_c_1d), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_in(1, xp.ones(3)), Array)
assert_type(spherical_in(xp.arange(3), 1.0), Array)

# spherical_kn
assert_type(spherical_kn(_n_scalar, _z_float), np.float64)
assert_type(spherical_kn(_n_scalar, _z_float_arr), _FloatND)
assert_type(spherical_kn(_n_scalar, _z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_kn(_n_arr, _z_float), _FloatND)
assert_type(spherical_kn(_n_scalar, _z_complex), np.complex128 | Any)
assert_type(spherical_kn(_n_scalar, _z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_kn(_n_arr, _z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_kn(_n_scalar, _z_f32), np.float32)
assert_type(spherical_kn(_n_scalar, _z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_kn(_n_scalar, _z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_kn(_n_arr, _z_f32), onp.ArrayND[np.float32])
assert_type(spherical_kn(_n_scalar, [1.0, 2.0]), _FloatND)
assert_type(spherical_kn(_n_scalar, _py_c_1d), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_kn(1, xp.ones(3)), Array)
assert_type(spherical_kn(xp.arange(3), 1.0), Array)
