from concurrent.futures import ThreadPoolExecutor
from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.integrate import quad_vec

###

_ex: ThreadPoolExecutor
_f32: np.float32
_f64_nd: onp.ArrayND[np.float64]

def _norm(x: onp.ArrayND[np.float64]) -> np.float64: ...
def _f_float(x: float) -> float: ...

assert_type(quad_vec(_f_float, 0.0, 1.0), tuple[float, float])
assert_type(quad_vec(_f_float, 0, _f32), tuple[float, float])
assert_type(quad_vec(_f_float, 0.0, 1.0, full_output=True)[0], float)
assert_type(quad_vec(_f_float, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_float, 0.0, 1.0, full_output=True)[2].integrals, onp.Array1D[np.float64])

def _f_complex(x: float) -> complex: ...

assert_type(quad_vec(_f_complex, 0.0, 1.0), tuple[complex, float])
assert_type(quad_vec(_f_complex, 0.0, 1.0, full_output=True)[0], complex)
assert_type(quad_vec(_f_complex, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_complex, 0.0, 1.0, full_output=True)[2].integrals, onp.Array1D[np.complex128])

def _f_i64(x: float) -> np.int64: ...

assert_type(quad_vec(_f_i64, 0.0, 1.0), tuple[np.float64, float])
assert_type(quad_vec(_f_i64, 0.0, 1.0, full_output=True)[0], np.float64)
assert_type(quad_vec(_f_i64, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_i64, 0.0, 1.0, full_output=True)[2].integrals, onp.Array1D[np.float64])

def _f_i64_1(x: float) -> onp.Array1D[np.int64]: ...

assert_type(quad_vec(_f_i64_1, 0.0, 1.0), tuple[onp.Array1D[np.float64], float])
assert_type(quad_vec(_f_i64_1, 0.0, 1.0, full_output=True)[0], onp.Array1D[np.float64])
assert_type(quad_vec(_f_i64_1, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_i64_1, 0.0, 1.0, full_output=True)[2].integrals, onp.Array2D[np.float64])

def _f_i64_2(x: float) -> onp.Array2D[np.int64]: ...

assert_type(quad_vec(_f_i64_2, 0.0, 1.0), tuple[onp.Array2D[np.float64], float])
assert_type(quad_vec(_f_i64_2, 0.0, 1.0, full_output=True)[0], onp.Array2D[np.float64])
assert_type(quad_vec(_f_i64_2, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_i64_2, 0.0, 1.0, full_output=True)[2].integrals, onp.Array3D[np.float64])

def _f_i64_n(x: float) -> npt.NDArray[np.int64]: ...

assert_type(quad_vec(_f_i64_n, 0.0, 1.0), tuple[onp.ArrayND[np.float64] | Any, float])
assert_type(quad_vec(_f_i64_n, 0.0, 1.0, full_output=True)[0], onp.ArrayND[np.float64] | Any)
assert_type(quad_vec(_f_i64_n, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_i64_n, 0.0, 1.0, full_output=True)[2].integrals, onp.ArrayND[np.float64])

def _f_f32(x: float) -> np.float32: ...

assert_type(quad_vec(_f_f32, 0.0, 1.0), tuple[np.float32, float])
assert_type(quad_vec(_f_f32, 0.0, 1.0, full_output=True)[0], np.float32)
assert_type(quad_vec(_f_f32, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f32, 0.0, 1.0, full_output=True)[2].integrals, onp.Array1D[np.float32])

def _f_f32_1(x: float) -> onp.Array1D[np.float32]: ...

assert_type(quad_vec(_f_f32_1, 0.0, 1.0), tuple[onp.Array1D[np.float32], float])
assert_type(quad_vec(_f_f32_1, 0.0, 1.0, full_output=True)[0], onp.Array1D[np.float32])
assert_type(quad_vec(_f_f32_1, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f32_1, 0.0, 1.0, full_output=True)[2].integrals, onp.Array2D[np.float32])

def _f_f32_2(x: float) -> onp.Array2D[np.float32]: ...

assert_type(quad_vec(_f_f32_2, 0.0, 1.0), tuple[onp.Array2D[np.float32], float])
assert_type(quad_vec(_f_f32_2, 0.0, 1.0, full_output=True)[0], onp.Array2D[np.float32])
assert_type(quad_vec(_f_f32_2, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f32_2, 0.0, 1.0, full_output=True)[2].integrals, onp.Array3D[np.float32])

def _f_f32_n(x: float) -> npt.NDArray[np.float32]: ...

assert_type(quad_vec(_f_f32_n, 0.0, 1.0), tuple[onp.ArrayND[np.float32] | Any, float])
assert_type(quad_vec(_f_f32_n, 0.0, 1.0, full_output=True)[0], onp.ArrayND[np.float32] | Any)
assert_type(quad_vec(_f_f32_n, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f32_n, 0.0, 1.0, full_output=True)[2].integrals, onp.ArrayND[np.float32])

def _f_f64(x: float) -> np.float64: ...

assert_type(quad_vec(_f_f64, 0.0, 1.0), tuple[np.float64, float])
assert_type(quad_vec(_f_f64, 0.0, 1.0, full_output=True)[0], np.float64)
assert_type(quad_vec(_f_f64, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f64, 0.0, 1.0, full_output=True)[2].integrals, onp.Array1D[np.float64])

def _f_f64_1(x: float) -> onp.Array1D[np.float64]: ...

assert_type(quad_vec(_f_f64_1, 0.0, 1.0), tuple[onp.Array1D[np.float64], float])
assert_type(quad_vec(_f_f64_1, 0.0, 1.0, full_output=True)[0], onp.Array1D[np.float64])
assert_type(quad_vec(_f_f64_1, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f64_1, 0.0, 1.0, full_output=True)[2].integrals, onp.Array2D[np.float64])

def _f_f64_2(x: float) -> onp.Array2D[np.float64]: ...

assert_type(quad_vec(_f_f64_2, 0.0, 1.0), tuple[onp.Array2D[np.float64], float])
assert_type(quad_vec(_f_f64_2, 0.0, 1.0, full_output=True)[0], onp.Array2D[np.float64])
assert_type(quad_vec(_f_f64_2, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f64_2, 0.0, 1.0, full_output=True)[2].integrals, onp.Array3D[np.float64])

def _f_f64_n(x: float) -> npt.NDArray[np.float64]: ...

assert_type(quad_vec(_f_f64_n, 0.0, 1.0), tuple[onp.ArrayND[np.float64] | Any, float])
assert_type(quad_vec(_f_f64_n, 0.0, 1.0, full_output=True)[0], onp.ArrayND[np.float64] | Any)
assert_type(quad_vec(_f_f64_n, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_f64_n, 0.0, 1.0, full_output=True)[2].integrals, onp.ArrayND[np.float64])

def _f_f64_0n(x: float) -> np.float64 | npt.NDArray[np.float64]: ...

assert_type(quad_vec(_f_f64_0n, 0.0, 1.0), tuple[onp.ArrayND[np.float64] | Any, float])
assert_type(quad_vec(_f_f64_0n, 0.0, 1.0, full_output=True)[0], onp.ArrayND[np.float64] | Any)

def _f_float_0n(x: float) -> float | npt.NDArray[np.float64]: ...

assert_type(quad_vec(_f_float_0n, 0.0, 1.0), tuple[onp.ArrayND[np.float64] | Any, float])
assert_type(quad_vec(_f_float_0n, 0.0, 1.0, full_output=True)[0], onp.ArrayND[np.float64] | Any)

def _f_c64(x: float) -> np.complex64: ...

assert_type(quad_vec(_f_c64, 0.0, 1.0), tuple[np.complex64, float])
assert_type(quad_vec(_f_c64, 0.0, 1.0, full_output=True)[0], np.complex64)
assert_type(quad_vec(_f_c64, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c64, 0.0, 1.0, full_output=True)[2].integrals, onp.Array1D[np.complex64])

def _f_c64_1(x: float) -> onp.Array1D[np.complex64]: ...

assert_type(quad_vec(_f_c64_1, 0.0, 1.0), tuple[onp.Array1D[np.complex64], float])
assert_type(quad_vec(_f_c64_1, 0.0, 1.0, full_output=True)[0], onp.Array1D[np.complex64])
assert_type(quad_vec(_f_c64_1, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c64_1, 0.0, 1.0, full_output=True)[2].integrals, onp.Array2D[np.complex64])

def _f_c64_2(x: float) -> onp.Array2D[np.complex64]: ...

assert_type(quad_vec(_f_c64_2, 0.0, 1.0), tuple[onp.Array2D[np.complex64], float])
assert_type(quad_vec(_f_c64_2, 0.0, 1.0, full_output=True)[0], onp.Array2D[np.complex64])
assert_type(quad_vec(_f_c64_2, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c64_2, 0.0, 1.0, full_output=True)[2].integrals, onp.Array3D[np.complex64])

def _f_c64_n(x: float) -> npt.NDArray[np.complex64]: ...

assert_type(quad_vec(_f_c64_n, 0.0, 1.0), tuple[onp.ArrayND[np.complex64] | Any, float])
assert_type(quad_vec(_f_c64_n, 0.0, 1.0, full_output=True)[0], onp.ArrayND[np.complex64] | Any)
assert_type(quad_vec(_f_c64_n, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c64_n, 0.0, 1.0, full_output=True)[2].integrals, onp.ArrayND[np.complex64])

def _f_c128(x: float) -> np.complex128: ...

assert_type(quad_vec(_f_c128, 0.0, 1.0), tuple[np.complex128, float])
assert_type(quad_vec(_f_c128, 0.0, 1.0, full_output=True)[0], np.complex128)
assert_type(quad_vec(_f_c128, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c128, 0.0, 1.0, full_output=True)[2].integrals, onp.Array1D[np.complex128])

def _f_c128_1(x: float) -> onp.Array1D[np.complex128]: ...

assert_type(quad_vec(_f_c128_1, 0.0, 1.0), tuple[onp.Array1D[np.complex128], float])
assert_type(quad_vec(_f_c128_1, 0.0, 1.0, full_output=True)[0], onp.Array1D[np.complex128])
assert_type(quad_vec(_f_c128_1, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c128_1, 0.0, 1.0, full_output=True)[2].integrals, onp.Array2D[np.complex128])

def _f_c128_2(x: float) -> onp.Array2D[np.complex128]: ...

assert_type(quad_vec(_f_c128_2, 0.0, 1.0), tuple[onp.Array2D[np.complex128], float])
assert_type(quad_vec(_f_c128_2, 0.0, 1.0, full_output=True)[0], onp.Array2D[np.complex128])
assert_type(quad_vec(_f_c128_2, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c128_2, 0.0, 1.0, full_output=True)[2].integrals, onp.Array3D[np.complex128])

def _f_c128_n(x: float) -> npt.NDArray[np.complex128]: ...

assert_type(quad_vec(_f_c128_n, 0.0, 1.0), tuple[onp.ArrayND[np.complex128] | Any, float])
assert_type(quad_vec(_f_c128_n, 0.0, 1.0, full_output=True)[0], onp.ArrayND[np.complex128] | Any)
assert_type(quad_vec(_f_c128_n, 0.0, 1.0, full_output=True)[1], float)
assert_type(quad_vec(_f_c128_n, 0.0, 1.0, full_output=True)[2].integrals, onp.ArrayND[np.complex128])

def _f_any(x: float) -> Any: ...

assert_type(quad_vec(_f_any, 0.0, 1.0)[0], Any)
assert_type(quad_vec(_f_any, 0.0, 1.0, full_output=True)[0], Any)

def _f_any_n(x: float) -> npt.NDArray[Any]: ...

assert_subtype[onp.ArrayND[Any]](quad_vec(_f_any_n, 0.0, 1.0)[0])

assert_type(quad_vec(_f_f64_1, 0.0, 1.0, workers=_ex.map), tuple[onp.Array1D[np.float64], float])
assert_type(quad_vec(_f_f64_1, 0.0, 1.0, norm=_norm), tuple[onp.Array1D[np.float64], float])
assert_subtype[tuple[onp.ArrayND[np.float64], float]](quad_vec(lambda x: x * _f64_nd, 0.0, 1.0))

def _f_xp(x: float) -> Array: ...

assert_type(quad_vec(_f_xp, 0.0, 1.0), tuple[Array, float])
