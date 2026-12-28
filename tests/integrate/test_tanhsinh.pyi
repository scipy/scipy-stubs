from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.integrate import nsum, tanhsinh

def _integrand_f(x: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def _integrand_c(x: onp.ArrayND[np.float64 | np.complex128]) -> onp.ArrayND[np.complex128]: ...
def _integrand_f32(x: onp.ArrayND[np.float32]) -> onp.ArrayND[np.float32]: ...
def _integrand_f16_c64(x: onp.ArrayND[np.float16]) -> onp.ArrayND[np.complex64]: ...
def _integrand_fp(x: onp.ArrayND[np.float64], p: onp.ArrayND[np.int64]) -> onp.ArrayND[np.float64]: ...
def _integrand_fl(x: onp.ArrayND[np.float64]) -> list[onp.ArrayND[np.float64]]: ...
def _integrand_cl(x: onp.ArrayND[np.float64 | np.complex128]) -> list[onp.ArrayND[np.complex128]]: ...
def _integrand_f_0nd(x: float | onp.ArrayND[np.float64]) -> float | onp.ArrayND[np.float64]: ...
def _integrand_c_0nd(x: complex | onp.ArrayND[np.float64 | np.complex128]) -> complex | onp.ArrayND[np.complex128]: ...
def _integrand_b(x: onp.ArrayND[np.float64]) -> onp.ArrayND[np.bool]: ...

_f16: np.float16
_f32: np.float32
_f32_1d: onp.Array1D[np.float32]
_i64_1d: onp.Array1D[np.int64]
_tolerances: dict[str, float]

###
# tanhsinh

assert_type(tanhsinh(_integrand_f, 0.0, 1.0).integral, np.float64)
assert_type(tanhsinh(_integrand_c, 0.0, 1.0).integral, np.complex128)

assert_type(tanhsinh(_integrand_f32, _f32, 1.0).integral, np.float32)
assert_type(tanhsinh(_integrand_f16_c64, _f16, 1.0).integral, np.complex64)
assert_type(tanhsinh(_integrand_f32, _f32_1d, 1.0).integral, onp.ArrayND[np.float32] | Any)

assert_type(tanhsinh(_integrand_f, 0.0, 1.0, preserve_shape=True).integral, onp.ArrayND[np.float64] | Any)
assert_type(tanhsinh(_integrand_c, 0.0, 1.0, preserve_shape=True).integral, onp.ArrayND[np.complex128] | Any)

assert_type(tanhsinh(_integrand_f, [0.0, 0.5], 1.0).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_c, [0.0, 0.5], 1.0).error, onp.ArrayND[np.complex128])
assert_type(tanhsinh(_integrand_f, [0.0, 0.5], 1.0, preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_c, [0.0, 0.5], 1.0, preserve_shape=True).error, onp.ArrayND[np.complex128])

assert_type(tanhsinh(_integrand_f, 0.0, [1.0, 2.0]).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_c, 0.0, [1.0, 2.0]).error, onp.ArrayND[np.complex128])
assert_type(tanhsinh(_integrand_f, 0.0, [1.0, 2.0], preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_c, 0.0, [1.0, 2.0], preserve_shape=True).error, onp.ArrayND[np.complex128])

assert_type(tanhsinh(_integrand_f, [0.0, 1.0], [1.0, 2.0]).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_c, [0.0, 1.0], [1.0, 2.0]).error, onp.ArrayND[np.complex128])
assert_type(tanhsinh(_integrand_f, [0.0, 1.0], [1.0, 2.0], preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_c, [0.0, 1.0], [1.0, 2.0], preserve_shape=True).error, onp.ArrayND[np.complex128])

assert_type(tanhsinh(_integrand_fl, [0.0, 0.5], 1.0, preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_cl, [0.0, 0.5], 1.0, preserve_shape=True).integral, onp.ArrayND[np.complex128])

assert_type(tanhsinh(_integrand_f_0nd, 0.0, 1.0).integral, np.float64)
assert_type(tanhsinh(_integrand_c_0nd, 0.0, 1.0).integral, np.complex128)

assert_subtype[np.float64](tanhsinh(lambda x: x, 0.0, 1.0).integral)
assert_type(tanhsinh(xp.sin, xp.asarray(0.0), 1.0).integral, Array)
assert_type(tanhsinh(xp.sin, 0.0, xp.asarray(1.0)).integral, Array)

###
# nsum (only reals)

assert_type(nsum(_integrand_f, 0.0, 1.0).sum, np.float64)
assert_type(nsum(_integrand_f, 0.0, 1.0, maxterms=1e3).sum, np.float64)
assert_type(nsum(_integrand_f, [0.0], 1.0).sum, onp.ArrayND[np.float64])
assert_type(nsum(_integrand_f, 0.0, [1.0]).sum, onp.ArrayND[np.float64])
assert_type(nsum(_integrand_f, [0.0], [1.0]).sum, onp.ArrayND[np.float64])
assert_type(nsum(_integrand_f, 0.0, 1.0, step=[1, 2]).sum, onp.ArrayND[np.float64])
assert_type(nsum(_integrand_f, [0.0], [1.0], step=[1, 2]).sum, onp.ArrayND[np.float64])
assert_type(nsum(_integrand_fp, 1, np.inf, args=(_i64_1d,)).sum, onp.ArrayND[np.float64] | Any)
assert_type(nsum(_integrand_fp, 1, np.inf, args=2).sum, np.float64)
assert_type(nsum(_integrand_fp, [1.0], np.inf, args=2).sum, onp.ArrayND[np.float64])
assert_type(nsum(_integrand_f, 0.0, 1.0, tolerances=_tolerances).sum, np.float64)
assert_type(nsum(_integrand_f_0nd, 0.0, 1.0).sum, np.float64)
assert_type(nsum(_integrand_b, 0.0, 1.0).sum, np.float64)
assert_type(nsum(lambda k: 1 / k**2, 1, np.inf).sum, np.float64)
assert_type(nsum(lambda k: 1 / k**2, xp.asarray(1.0), np.inf).sum, Array)
assert_type(nsum(lambda k: 1 / k**2, 1.0, xp.asarray(9.0)).sum, Array)
