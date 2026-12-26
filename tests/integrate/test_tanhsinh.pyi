from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.integrate import nsum, tanhsinh

def integrand_f(x: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def integrand_c(x: onp.ArrayND[np.float64 | np.complex128]) -> onp.ArrayND[np.complex128]: ...
def _integrand_fp(x: onp.ArrayND[np.float64], p: onp.ArrayND[np.int64]) -> onp.ArrayND[np.float64]: ...
def _integrand_fl(x: onp.ArrayND[np.float64]) -> list[onp.ArrayND[np.float64]]: ...
def _integrand_cl(x: onp.ArrayND[np.float64 | np.complex128]) -> list[onp.ArrayND[np.complex128]]: ...
def _integrand_f16(x: onp.ArrayND[np.float16]) -> onp.ArrayND[np.float16]: ...
def _integrand_f32(x: onp.ArrayND[np.float32]) -> onp.ArrayND[np.float32]: ...
def _integrand_f32p(x: onp.ArrayND[np.float32], p: onp.ArrayND[np.int32]) -> onp.ArrayND[np.float32]: ...
def _integrand_f32l(x: onp.ArrayND[np.float32]) -> list[onp.ArrayND[np.float32]]: ...
def _integrand_c64(x: onp.ArrayND[np.float32 | np.complex64]) -> onp.ArrayND[np.complex64]: ...
def _integrand_any_f32(x: onp.ArrayND[np.float32 | np.float64]) -> onp.ArrayND[np.float32]: ...
def _integrand_any_f64(x: onp.ArrayND[np.float32 | np.float64]) -> onp.ArrayND[np.float64]: ...
def _integrand_any_c64(x: onp.ArrayND[np.float32 | np.float64 | np.complex64 | np.complex128]) -> onp.ArrayND[np.complex64]: ...

_f16_0d: np.float16
_f32_0d: np.float32
_f64_0d: np.float64
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_i32_1d: onp.Array1D[np.int32]
_i64_1d: onp.Array1D[np.int64]
_tolerances: dict[str, float]

###
# tanhsinh

assert_type(tanhsinh(integrand_f, 0.0, 1.0).integral, np.float64)
assert_type(tanhsinh(integrand_c, 0.0, 1.0).integral, np.complex128)

assert_type(tanhsinh(integrand_f, 0.0, 1.0, preserve_shape=True).integral, onp.ArrayND[np.float64] | Any)
assert_type(tanhsinh(integrand_c, 0.0, 1.0, preserve_shape=True).integral, onp.ArrayND[np.complex128] | Any)

assert_type(tanhsinh(integrand_f, [0.0, 0.5], 1.0).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(integrand_c, [0.0, 0.5], 1.0).error, onp.ArrayND[np.complex128])
assert_type(tanhsinh(integrand_f, [0.0, 0.5], 1.0, preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(integrand_c, [0.0, 0.5], 1.0, preserve_shape=True).error, onp.ArrayND[np.complex128])

assert_type(tanhsinh(integrand_f, 0.0, [1.0, 2.0]).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(integrand_c, 0.0, [1.0, 2.0]).error, onp.ArrayND[np.complex128])
assert_type(tanhsinh(integrand_f, 0.0, [1.0, 2.0], preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(integrand_c, 0.0, [1.0, 2.0], preserve_shape=True).error, onp.ArrayND[np.complex128])

assert_type(tanhsinh(integrand_f, [0.0, 1.0], [1.0, 2.0]).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(integrand_c, [0.0, 1.0], [1.0, 2.0]).error, onp.ArrayND[np.complex128])
assert_type(tanhsinh(integrand_f, [0.0, 1.0], [1.0, 2.0], preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(integrand_c, [0.0, 1.0], [1.0, 2.0], preserve_shape=True).error, onp.ArrayND[np.complex128])

assert_type(tanhsinh(_integrand_fl, [0.0, 0.5], 1.0, preserve_shape=True).integral, onp.ArrayND[np.float64])
assert_type(tanhsinh(_integrand_cl, [0.0, 0.5], 1.0, preserve_shape=True).integral, onp.ArrayND[np.complex128])

assert_subtype[np.float64](tanhsinh(lambda x: x, 0.0, 1.0).integral)
assert_type(tanhsinh(xp.sin, xp.asarray(0.0), 1.0).integral, Array)
assert_type(tanhsinh(xp.sin, 0.0, xp.asarray(1.0)).integral, Array)

assert_type(tanhsinh(_integrand_f16, _f16_0d, _f16_0d).integral, np.float16)
assert_type(tanhsinh(_integrand_f16, _f16_0d, _f16_0d).error, np.float16)
assert_type(tanhsinh(_integrand_f16, _f16_1d, _f16_0d).integral, onp.ArrayND[np.float16])
assert_type(tanhsinh(_integrand_f16, _f16_0d, _f16_1d).error, onp.ArrayND[np.float16])
assert_type(tanhsinh(_integrand_f16, _f16_1d, _f16_1d).integral, onp.ArrayND[np.float16])
assert_type(tanhsinh(_integrand_f16, _f16_0d, _f16_0d, preserve_shape=True).integral, onp.ArrayND[np.float16] | Any)

assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_0d).integral, np.float32)
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_0d).error, np.float32)
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_0d).success, np.bool)
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_0d).status, np.int32)
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_0d).nfev, np.int32)
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_0d).maxlevel, np.int64)
assert_type(tanhsinh(_integrand_f32, _f32_0d, 1.0).integral, np.float32)
assert_type(tanhsinh(_integrand_f32, 0.0, _f32_0d).integral, np.float32)
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f16_0d).integral, np.float32)
assert_type(tanhsinh(_integrand_f32, _f16_0d, _f32_0d).integral, np.float32)
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_0d, preserve_shape=True).integral, onp.ArrayND[np.float32] | Any)
assert_type(tanhsinh(_integrand_f32, _f32_1d, _f32_0d).integral, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32, _f32_0d, _f32_1d).error, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32, _f32_1d, _f32_1d).integral, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32, _f32_1d, 1.0).integral, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32, 0.0, _f32_1d).integral, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32, [_f32_0d], 1.0).integral, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32, _f32_1d, _f32_1d, preserve_shape=True).integral, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32l, _f32_1d, _f32_0d, preserve_shape=True).integral, onp.ArrayND[np.float32])
assert_type(tanhsinh(_integrand_f32p, _f32_0d, _f32_0d, args=(_i32_1d,)).integral, onp.ArrayND[np.float32] | Any)
assert_subtype[np.float32](tanhsinh(lambda x: x, _f32_0d, _f32_0d).integral)
assert_subtype[onp.ArrayND[np.float32]](tanhsinh(lambda x: x, _f32_1d, _f32_1d).integral)

assert_type(tanhsinh(_integrand_any_f32, _f32_0d, _f32_0d).integral, np.float32)
assert_type(tanhsinh(_integrand_any_f32, _f32_0d, _f64_0d).integral, np.float64)
assert_type(tanhsinh(_integrand_any_f64, _f32_0d, _f32_0d).integral, np.float64)
assert_type(tanhsinh(_integrand_any_f64, _f32_1d, _f32_1d).integral, onp.ArrayND[np.float64])

assert_type(tanhsinh(_integrand_c64, _f32_0d, _f32_0d).integral, np.complex64)
assert_type(tanhsinh(_integrand_c64, _f32_0d, _f32_0d).error, np.complex64)
assert_type(tanhsinh(_integrand_c64, _f32_1d, _f32_0d).integral, onp.ArrayND[np.complex64])
assert_type(tanhsinh(_integrand_c64, _f32_0d, _f32_1d).error, onp.ArrayND[np.complex64])
assert_type(tanhsinh(_integrand_c64, _f32_1d, _f32_1d).integral, onp.ArrayND[np.complex64])
assert_type(tanhsinh(_integrand_c64, _f32_0d, _f32_0d, preserve_shape=True).integral, onp.ArrayND[np.complex64] | Any)
assert_type(tanhsinh(_integrand_any_c64, _f32_0d, _f32_0d).integral, np.complex64)
assert_type(tanhsinh(_integrand_any_c64, 0.0, 1.0).integral, np.complex128)

###
# nsum (only reals)

assert_type(nsum(integrand_f, 0.0, 1.0).sum, np.float64)
assert_type(nsum(integrand_f, 0.0, 1.0, maxterms=1e3).sum, np.float64)
assert_type(nsum(integrand_f, [0.0], 1.0).sum, onp.ArrayND[np.float64])
assert_type(nsum(integrand_f, 0.0, [1.0]).sum, onp.ArrayND[np.float64])
assert_type(nsum(integrand_f, [0.0], [1.0]).sum, onp.ArrayND[np.float64])
assert_type(nsum(integrand_f, 0.0, 1.0, step=[1, 2]).sum, onp.ArrayND[np.float64])
assert_type(nsum(integrand_f, [0.0], [1.0], step=[1, 2]).sum, onp.ArrayND[np.float64])
assert_type(nsum(_integrand_fp, 1, np.inf, args=(_i64_1d,)).sum, onp.ArrayND[np.float64] | Any)
assert_type(nsum(_integrand_fp, 1, np.inf, args=2).sum, np.float64)
assert_type(nsum(_integrand_fp, [1.0], np.inf, args=2).sum, onp.ArrayND[np.float64])
assert_type(nsum(integrand_f, 0.0, 1.0, tolerances=_tolerances).sum, np.float64)
assert_type(nsum(lambda k: 1 / k**2, 1, np.inf).sum, np.float64)
assert_type(nsum(lambda k: 1 / k**2, xp.asarray(1.0), np.inf).sum, Array)
assert_type(nsum(lambda k: 1 / k**2, 1.0, xp.asarray(9.0)).sum, Array)
