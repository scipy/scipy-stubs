# type-tests for `linalg/_decomp_update.pyi`

from typing import assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.linalg import qr_delete, qr_insert, qr_update

###

_i64_1d: onp.Array1D[np.int64]

_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_c64_nd: onp.ArrayND[np.complex64]
_c128_nd: onp.ArrayND[np.complex128]

_py_float_2d: list[list[float]]
_py_complex_2d: list[list[complex]]

type _QRf32 = tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]]
type _QRf64 = tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]
type _QRc64 = tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]]
type _QRc128 = tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]

###
# qr_delete

assert_type(qr_delete(_f32_nd, _f32_nd, 0), _QRf32)
assert_type(qr_delete(_f64_nd, _f64_nd, 0), _QRf64)
assert_type(qr_delete(_c64_nd, _c64_nd, 0), _QRc64)
assert_type(qr_delete(_c128_nd, _c128_nd, 0), _QRc128)
assert_type(qr_delete(_py_float_2d, _py_float_2d, 0), _QRf64)
assert_type(qr_delete(_py_complex_2d, _py_complex_2d, 0), _QRc128)
assert_type(qr_delete(_f64_nd, _f64_nd, _i64_1d), _QRf64)
assert_type(qr_delete(xp.eye(3), xp.eye(3), 0), tuple[Array, Array])

###
# qr_insert

assert_type(qr_insert(_f32_nd, _f32_nd, _f32_nd, 0), _QRf32)
assert_type(qr_insert(_f64_nd, _f64_nd, _f64_nd, 0), _QRf64)
assert_type(qr_insert(_c64_nd, _c64_nd, _c64_nd, 0), _QRc64)
assert_type(qr_insert(_c128_nd, _c128_nd, _c128_nd, 0), _QRc128)
assert_type(qr_insert(_py_float_2d, _py_float_2d, _py_float_2d, 0), _QRf64)
assert_type(qr_insert(_py_complex_2d, _py_complex_2d, _py_complex_2d, 0), _QRc128)
assert_type(qr_insert(_f64_nd, _f64_nd, _f64_nd, _i64_1d), _QRf64)
assert_type(qr_insert(xp.eye(3), xp.eye(3), xp.ones(3), 0), tuple[Array, Array])

###
# qr_update

assert_type(qr_update(_f32_nd, _f32_nd, _f32_nd, _f32_nd), _QRf32)
assert_type(qr_update(_f64_nd, _f64_nd, _f64_nd, _f64_nd), _QRf64)
assert_type(qr_update(_c64_nd, _c64_nd, _c64_nd, _c64_nd), _QRc64)
assert_type(qr_update(_c128_nd, _c128_nd, _c128_nd, _c128_nd), _QRc128)
assert_type(qr_update(_py_float_2d, _py_float_2d, _py_float_2d, _py_float_2d), _QRf64)
assert_type(qr_update(_py_complex_2d, _py_complex_2d, _py_complex_2d, _py_complex_2d), _QRc128)
assert_type(qr_update(xp.eye(3), xp.eye(3), xp.ones(3), xp.ones(3)), tuple[Array, Array])
