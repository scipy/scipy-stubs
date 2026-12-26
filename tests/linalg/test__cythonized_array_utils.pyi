# type-tests for `linalg/_cythonized_array_utils.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import ishermitian, issymmetric

###

_f32: np.float32

_bool_2d: onp.Array2D[np.bool]
_f64_2d: onp.Array2D[np.float64]
_c128_2d: onp.Array2D[np.complex128]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

###
# issymmetric

assert_type(issymmetric(_bool_2d), bool)
assert_type(issymmetric(_f64_2d), bool)
assert_type(issymmetric(_f64_2d, atol=1e-6), bool)
assert_type(issymmetric(_f64_2d, rtol=1e-6), bool)
assert_type(issymmetric(_f64_2d, atol=_f32, rtol=_f32), bool)
assert_type(issymmetric(_f64_3d), onp.ArrayND[np.bool])
assert_subtype[bool | Any](issymmetric(_f64_nd))
assert_type(issymmetric(xp.eye(3)), Array)

###
# ishermitian

assert_type(ishermitian(_bool_2d), bool)
assert_type(ishermitian(_c128_2d), bool)
assert_type(ishermitian(_c128_2d, atol=1e-6), bool)
assert_type(ishermitian(_c128_2d, rtol=1e-6), bool)
assert_type(ishermitian(_c128_2d, atol=_f32, rtol=_f32), bool)
assert_type(ishermitian(_f64_3d), onp.ArrayND[np.bool])
assert_subtype[bool | Any](ishermitian(_f64_nd))
assert_type(ishermitian(xp.eye(3)), Array)
