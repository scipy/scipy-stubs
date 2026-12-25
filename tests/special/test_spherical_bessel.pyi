from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.special import spherical_in, spherical_jn, spherical_kn, spherical_yn

###

type _FloatND = onp.ArrayND[np.float64]

###

n_scalar: int
n_arr: onp.ArrayND[np.intp]
z_float: float
z_float_arr: onp.ArrayND[np.float64]
z_f64_1d: onp.Array1D[np.float64]
z_f32: np.float32
z_f32_arr: onp.ArrayND[np.float32]
z_f32_can: onp.CanArrayND[np.float32]
z_c64: np.complex64
z_any_arr: onp.ArrayND[Any]
z_i8: np.int8
z_i64: np.int64
z_i32_arr: onp.ArrayND[np.int32]
z_complex: complex
z_complex_arr: onp.ArrayND[np.complex128]

###

# spherical_jn
assert_type(spherical_jn(n_scalar, z_float), np.float64)
assert_type(spherical_jn(n_scalar, z_float_arr), _FloatND)
assert_type(spherical_jn(n_scalar, z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_jn(n_arr, z_float), _FloatND)
assert_type(spherical_jn(n_scalar, z_complex), np.complex128 | Any)
assert_type(spherical_jn(n_scalar, z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_jn(n_arr, z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_jn(n_scalar, z_f32), np.float32)
assert_type(spherical_jn(n_scalar, z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_jn(n_scalar, z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_jn(n_arr, z_f32), onp.ArrayND[np.float32])
assert_type(spherical_jn(n_scalar, z_c64), np.complex64)
assert_subtype[onp.ArrayND[Any]](spherical_jn(n_scalar, z_any_arr))
assert_type(spherical_jn(n_scalar, z_i8), np.complex128 | Any)
assert_type(spherical_jn(n_scalar, z_i64), np.float64)
assert_type(spherical_jn(n_scalar, z_i32_arr), _FloatND)
assert_type(spherical_jn(n_scalar, [1.0, 2.0]), _FloatND)

# spherical_yn
assert_type(spherical_yn(n_scalar, z_float), np.float64)
assert_type(spherical_yn(n_scalar, z_float_arr), _FloatND)
assert_type(spherical_yn(n_scalar, z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_yn(n_arr, z_float), _FloatND)
assert_type(spherical_yn(n_scalar, z_complex), np.complex128 | Any)
assert_type(spherical_yn(n_scalar, z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_yn(n_arr, z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_yn(n_scalar, z_f32), np.float32)
assert_type(spherical_yn(n_scalar, z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_yn(n_scalar, z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_yn(n_arr, z_f32), onp.ArrayND[np.float32])

# spherical_in
assert_type(spherical_in(n_scalar, z_float), np.float64)
assert_type(spherical_in(n_scalar, z_float_arr), _FloatND)
assert_type(spherical_in(n_scalar, z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_in(n_arr, z_float), _FloatND)
assert_type(spherical_in(n_scalar, z_complex), np.complex128 | Any)
assert_type(spherical_in(n_scalar, z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_in(n_arr, z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_in(n_scalar, z_f32), np.float32)
assert_type(spherical_in(n_scalar, z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_in(n_scalar, z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_in(n_arr, z_f32), onp.ArrayND[np.float32])

# spherical_kn
assert_type(spherical_kn(n_scalar, z_float), np.float64)
assert_type(spherical_kn(n_scalar, z_float_arr), _FloatND)
assert_type(spherical_kn(n_scalar, z_f64_1d), onp.Array1D[np.float64])
assert_type(spherical_kn(n_arr, z_float), _FloatND)
assert_type(spherical_kn(n_scalar, z_complex), np.complex128 | Any)
assert_type(spherical_kn(n_scalar, z_complex_arr), onp.ArrayND[np.complex128])
assert_type(spherical_kn(n_arr, z_complex), onp.ArrayND[np.complex128 | Any])
assert_type(spherical_kn(n_scalar, z_f32), np.float32)
assert_type(spherical_kn(n_scalar, z_f32_arr), onp.ArrayND[np.float32])
assert_type(spherical_kn(n_scalar, z_f32_can), onp.ArrayND[np.float32])
assert_type(spherical_kn(n_arr, z_f32), onp.ArrayND[np.float32])
