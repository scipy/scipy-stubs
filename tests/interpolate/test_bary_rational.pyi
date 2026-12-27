# type-tests for `interpolate/_bary_rational.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.interpolate import AAA, FloaterHormannInterpolator

###

_i64_1d: onp.Array1D[np.int64]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f32_nd: onp.ArrayND[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_f80_1d: onp.Array1D[npc.floating80]
_c64_1d: onp.Array1D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]
_c128_nd: onp.ArrayND[np.complex128]
_c160_1d: onp.Array1D[npc.complexfloating160]
_f16_0d: np.float16
_f32_0d: np.float32
_c64_0d: np.complex64
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]

###

# AAA

_aaa: AAA[np.float32]

assert_type(AAA(_i64_1d, _i64_1d), AAA[np.float64])
assert_type(AAA(_i64_1d, _f32_1d), AAA[np.float64])
assert_type(AAA(_f32_1d, _i64_1d), AAA[np.float64])
assert_type(AAA(_f16_1d, _f16_1d), AAA[np.float64])
assert_type(AAA(_f32_1d, _f32_1d), AAA[np.float32])
assert_type(AAA(_f64_1d, _f64_1d), AAA[np.float64])
assert_type(AAA(_f80_1d, _f80_1d), AAA[npc.floating80])
assert_type(AAA(_c64_1d, _c64_1d), AAA[np.complex64])
assert_type(AAA(_c128_1d, _c128_1d), AAA[np.complex128])
assert_type(AAA(_c160_1d, _c160_1d), AAA[npc.complexfloating160])
assert_type(AAA(_i64_1d, _c64_1d), AAA[Any])
assert_type(AAA(_f64_1d, _c64_1d), AAA[Any])
assert_type(AAA(_f64_1d, _f64_1d, return_best=True), AAA[np.float64])
assert_type(AAA(_f64_1d, _c128_1d), AAA[np.complex128])

assert_type(_aaa(1), onp.ArrayND[np.float64])
assert_type(_aaa([1]), onp.ArrayND[np.float64])
assert_type(_aaa(1.0), onp.ArrayND[np.float64])
assert_type(_aaa(1j), onp.ArrayND[np.complex128])

assert_type(_aaa.weights, onp.Array1D[np.float32])
assert_type(_aaa.support_points, onp.Array1D[np.float32])
assert_type(_aaa.support_values, onp.Array1D[np.float32])
assert_type(_aaa.residues(), onp.Array1D[np.complex64])
assert_type(_aaa.poles(), onp.Array1D[np.complex64])
assert_type(_aaa.roots(), onp.Array1D[np.complex64])
assert_type(_aaa.errors, onp.Array1D[np.float64 | Any])
assert_type(AAA(_f64_1d, _f64_1d).residues(), onp.Array1D[np.complex128])
assert_type(AAA(_f80_1d, _f80_1d).residues(), onp.Array1D[np.complex128 | Any])
assert_type(AAA(_f80_1d, _f80_1d).poles(), onp.Array1D[np.complex128])
assert_type(AAA(_f80_1d, _f80_1d).roots(), onp.Array1D[np.complex128])
assert_type(AAA(_f64_1d, _f64_1d)(1.0), onp.ArrayND[np.float64])
assert_type(AAA(_c128_1d, _c128_1d)(1j), onp.ArrayND[np.complex128])
assert_type(_aaa(_f32_0d), onp.ArrayND[np.float32])
assert_type(_aaa(_f16_0d), onp.ArrayND[np.float32])
assert_type(AAA(_f80_1d, _f80_1d)(1.0), onp.ArrayND[np.longdouble])
assert_type(AAA(_c64_1d, _c64_1d)(_c64_0d), onp.ArrayND[np.complex64])
assert_type(AAA(_c64_1d, _c64_1d)(1), onp.ArrayND[np.complex128])
assert_type(AAA(_c64_1d, _c64_1d)([1j]), onp.ArrayND[np.complex128])
assert_type(AAA(_c64_1d, _c64_1d)(_f16_0d), onp.ArrayND[np.complex64])
assert_type(AAA(_c64_1d, _c64_1d)(1j), onp.ArrayND[np.complex128])
assert_type(AAA(_c160_1d, _c160_1d)(1j), onp.ArrayND[np.clongdouble])

# FloaterHormannInterpolator

_fhi: FloaterHormannInterpolator[np.float32, tuple[int, int]]

assert_type(FloaterHormannInterpolator(_i64_1d, _i64_1d), FloaterHormannInterpolator[np.float64, tuple[int]])
assert_type(FloaterHormannInterpolator(_f16_1d, _f16_1d), FloaterHormannInterpolator[np.float16, tuple[int]])
assert_type(FloaterHormannInterpolator(_f32_1d, _f32_1d), FloaterHormannInterpolator[np.float32, tuple[int]])
assert_type(FloaterHormannInterpolator(_f64_1d, _f64_1d), FloaterHormannInterpolator[np.float64, tuple[int]])
assert_type(FloaterHormannInterpolator(_f80_1d, _f80_1d), FloaterHormannInterpolator[npc.floating80, tuple[int]])
assert_type(FloaterHormannInterpolator(_c64_1d, _c64_1d), FloaterHormannInterpolator[np.complex64, tuple[int]])
assert_type(FloaterHormannInterpolator(_c128_1d, _c128_1d), FloaterHormannInterpolator[np.complex128, tuple[int]])
assert_type(FloaterHormannInterpolator(_c160_1d, _c160_1d), FloaterHormannInterpolator[npc.complexfloating160, tuple[int]])
assert_type(FloaterHormannInterpolator(_f32_1d, _py_f_1d), FloaterHormannInterpolator[np.float64, tuple[int]])
assert_type(FloaterHormannInterpolator([0, 1, 2], _f32_1d), FloaterHormannInterpolator[np.float64, tuple[int]])
assert_type(FloaterHormannInterpolator(_f64_1d, _py_f_2d), FloaterHormannInterpolator[np.float64, tuple[int, int]])
assert_type(FloaterHormannInterpolator(_f64_1d, _py_c_1d), FloaterHormannInterpolator[np.complex128, tuple[int]])
assert_type(FloaterHormannInterpolator(_f64_1d, _py_c_2d), FloaterHormannInterpolator[np.complex128, tuple[int, int]])
assert_type(FloaterHormannInterpolator(_f64_1d, _f32_1d), FloaterHormannInterpolator[np.float64, tuple[int]])
assert_type(FloaterHormannInterpolator(_f64_1d, _c128_1d), FloaterHormannInterpolator[np.complex128, tuple[int]])
assert_type(FloaterHormannInterpolator(_f32_1d, _f16_1d), FloaterHormannInterpolator[np.float32, tuple[int]])
assert_type(FloaterHormannInterpolator(_f16_1d, _f32_1d), FloaterHormannInterpolator[np.float32, tuple[int]])
assert_type(FloaterHormannInterpolator(_f32_1d, _c64_1d), FloaterHormannInterpolator[Any])
assert_type(FloaterHormannInterpolator(_f64_1d, _f64_nd), FloaterHormannInterpolator[np.float64])
assert_type(FloaterHormannInterpolator(_f64_1d, _f32_nd), FloaterHormannInterpolator[np.float64])
assert_type(FloaterHormannInterpolator(_i64_1d, _f32_nd), FloaterHormannInterpolator[Any])
assert_type(FloaterHormannInterpolator(_i64_1d, _f64_nd), FloaterHormannInterpolator[np.float64])
assert_type(FloaterHormannInterpolator(_f64_1d, _c128_nd), FloaterHormannInterpolator[np.complex128])

assert_type(FloaterHormannInterpolator(_f64_1d, _f64_nd)(_f64_1d), onp.ArrayND[np.float64])

assert_type(_fhi(1), onp.ArrayND[np.float64])
assert_type(_fhi(1.0), onp.ArrayND[np.float64])
assert_type(_fhi(1j), onp.ArrayND[np.complex128])
assert_type(FloaterHormannInterpolator(_f16_1d, _f16_1d)(1.0), onp.ArrayND[np.float64 | Any])
assert_type(FloaterHormannInterpolator(_f16_1d, _f16_1d)(1j), onp.ArrayND[np.complex128 | Any])

assert_type(_fhi.residues(), onp.Array2D[np.complex64])
assert_type(_fhi.poles(), onp.Array1D[np.complex64])
assert_type(_fhi.roots(), onp.Array2D[np.complex64])
assert_type(_fhi.weights, onp.Array1D[np.float32])
assert_type(FloaterHormannInterpolator(_f64_1d, _py_f_2d).poles(), onp.Array1D[np.complex128])
