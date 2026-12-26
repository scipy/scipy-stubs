from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.special import lambertw

_k_arr: onp.ArrayND[np.intp]
_z_arr: onp.ArrayND[np.float64]

assert_type(lambertw(1.0), np.complex128)
assert_type(lambertw(1j), np.complex128)
assert_type(lambertw(1.0, k=0), np.complex128)
assert_type(lambertw(1.0, _k_arr), onp.ArrayND[np.complex128])
assert_type(lambertw(_z_arr), onp.ArrayND[np.complex128])
assert_type(lambertw(1.0, tol=np.float32(1e-6)), np.complex128)
assert_type(lambertw(1.0, _k_arr, np.float32(1e-6)), onp.ArrayND[np.complex128])
assert_type(lambertw(_z_arr, tol=np.float32(1e-6)), onp.ArrayND[np.complex128])
