# type-tests for `linalg/_expm_frechet.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import expm_cond, expm_frechet

###

_i32_2d: onp.Array2D[np.int32]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]
_any_2d: onp.Array2D[Any]

###
# expm_frechet

assert_type(expm_frechet(_f64_2d, _f64_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(expm_frechet(_f32_2d, _f32_2d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(expm_frechet(_c64_2d, _c64_2d), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(expm_frechet(_c128_2d, _c128_2d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(expm_frechet(_i32_2d, _f32_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(expm_frechet(_f64_2d, _c128_2d), tuple[onp.ArrayND[Any], onp.ArrayND[Any]])
assert_type(expm_frechet(_c64_2d, _f32_2d), tuple[onp.ArrayND[Any], onp.ArrayND[Any]])
assert_subtype[tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]]](expm_frechet(_any_2d, _any_2d))

assert_type(expm_frechet(_f64_2d, _f64_2d, "SPS", False), onp.ArrayND[np.float64])
assert_type(expm_frechet(_f32_2d, _f32_2d, "SPS", False), onp.ArrayND[np.float32])
assert_type(expm_frechet(_c64_2d, _c64_2d, "SPS", False), onp.ArrayND[np.complex64])
assert_type(expm_frechet(_c128_2d, _c128_2d, "SPS", False), onp.ArrayND[np.complex128])
assert_type(expm_frechet(_i32_2d, _f32_2d, "SPS", False), onp.ArrayND[np.float64])
assert_type(expm_frechet(_f64_2d, _c128_2d, "SPS", False), onp.ArrayND[Any])
assert_type(expm_frechet(_f32_2d, _f64_2d, "SPS", False), onp.ArrayND[Any])
assert_type(expm_frechet(_c64_2d, _f32_2d, "SPS", False), onp.ArrayND[Any])

assert_type(expm_frechet(_f64_2d, _f64_2d, compute_expm=False), onp.ArrayND[np.float64])
assert_type(expm_frechet(_f32_2d, _f32_2d, compute_expm=False), onp.ArrayND[np.float32])
assert_type(expm_frechet(_c64_2d, _c64_2d, compute_expm=False), onp.ArrayND[np.complex64])
assert_type(expm_frechet(_c128_2d, _c128_2d, compute_expm=False), onp.ArrayND[np.complex128])
assert_type(expm_frechet(_i32_2d, _f32_2d, compute_expm=False), onp.ArrayND[np.float64])
assert_type(expm_frechet(_f64_2d, _c128_2d, compute_expm=False), onp.ArrayND[Any])
assert_type(expm_frechet(_f32_2d, _f64_2d, compute_expm=False), onp.ArrayND[Any])
assert_type(expm_frechet(_c64_2d, _f32_2d, compute_expm=False), onp.ArrayND[Any])
assert_type(expm_frechet(xp.eye(3), xp.eye(3)), tuple[Array, Array])
assert_type(expm_frechet(xp.eye(3), xp.eye(3), compute_expm=False), Array)

###
# expm_cond

assert_type(expm_cond(_f64_2d), np.float64)
assert_type(expm_cond(_f32_2d), np.float32)
assert_type(expm_cond(_f64_3d), onp.Array1D[np.float64 | Any])
assert_subtype[np.float64 | Any](expm_cond(_f64_nd))
assert_type(expm_cond(_c64_2d), np.float32)
assert_type(expm_cond(_c128_2d), np.float64)
assert_type(expm_cond(xp.eye(3)), Array)
