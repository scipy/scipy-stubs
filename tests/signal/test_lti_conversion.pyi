# type-tests for `signal/_lti_conversion.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.signal import abcd_normalize, cont2discrete, dlti, lti, ss2tf, ss2zpk, tf2ss, zpk2ss
from scipy.signal._ltisys import (
    StateSpaceContinuous,
    StateSpaceDiscrete,
    TransferFunctionContinuous,
    TransferFunctionDiscrete,
    ZerosPolesGainContinuous,
    ZerosPolesGainDiscrete,
)

###

_i64_2d: onp.Array2D[np.int64]
_f16_2d: onp.Array2D[np.float16]
_f32: np.float32
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f64: np.float64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_c64: np.complex64
_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_py_f: float
_py_f_1d: list[float]
_py_c: complex
_py_c_1d: list[complex]

_tf_c_f64: TransferFunctionContinuous[np.float64]
_zpk_c_i64: ZerosPolesGainContinuous[np.int64, np.int64]
_zpk_c_f64: ZerosPolesGainContinuous[np.float64, np.float64]
_ss_c_f64: StateSpaceContinuous[np.float64, np.float64]
_lti_c_f64: lti[np.float64, np.float64]

###

# abcd_normalize

assert_type(
    abcd_normalize(_f64_2d, _f64_2d, _f64_2d, _f64_2d),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    abcd_normalize(_c128_2d, _c128_2d, _c128_2d, _c128_2d),
    tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array2D[np.complex128]],
)
assert_type(
    abcd_normalize(_f32_2d, _f32_2d, _f32_2d),
    tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32]],
)
assert_type(
    abcd_normalize(_f64_2d, _c128_2d, _f64_2d, _f64_2d),
    tuple[onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any]],
)
assert_type(
    abcd_normalize(_f32, _f32, _f32, _f32),
    tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32]],
)
assert_type(abcd_normalize(_f32, _c64, _f32, _f32), tuple[onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any]])
assert_type(
    abcd_normalize(_f32_2d, _f64, _f32_2d, _f32_2d), tuple[onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any]]
)
assert_type(abcd_normalize(xp.eye(2), xp.eye(2), xp.eye(2), xp.eye(2)), tuple[Array, Array, Array, Array])

# tf2ss

assert_type(
    tf2ss(_f64_2d, _f32_1d),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    tf2ss(_f64_2d, _py_f),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    tf2ss(_c128_2d, _f64_1d),
    tuple[
        onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64], onp.Array2D[np.complex128 | Any], onp.Array2D[np.complex128]
    ],
)
assert_type(
    tf2ss(_c128_2d, _c64_1d),
    tuple[
        onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64], onp.Array2D[np.complex128 | Any], onp.Array2D[np.complex128]
    ],
)
assert_type(
    tf2ss(_c128_2d, _py_c),
    tuple[
        onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64], onp.Array2D[np.complex128 | Any], onp.Array2D[np.complex128]
    ],
)
assert_type(
    tf2ss(_py_f, _f32_1d),
    tuple[onp.Array2D[np.float64 | Any], onp.Array2D[np.float64], onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any]],
)
assert_type(
    tf2ss(_py_c, _c64_1d),
    tuple[
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.float64],
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.complex128 | Any],
    ],
)
assert_type(tf2ss(_py_c, _py_f), tuple[onp.Array2D[Any], onp.Array2D[np.float64], onp.Array2D[Any], onp.Array2D[Any]])

# ss2tf

assert_type(ss2tf(_f64_2d, _f64_2d, _py_f_1d, _py_f), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(ss2tf(_c128_2d, _c128_2d, _py_c_1d, _py_c), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128 | Any]])
assert_type(ss2tf(_f32_2d, _f64_2d, _f32_2d, _py_f), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(ss2tf(_f32_2d, _f32_2d, _py_f_1d, _py_f), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(ss2tf(_f32_2d, _f32_2d, _f32_2d, _py_f_1d), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(ss2tf(_f32_2d, _f32_2d, _f32_2d, _py_f), tuple[onp.Array2D[np.float64 | Any], onp.Array1D[np.float64 | Any]])
assert_type(ss2tf(_c64_2d, _c128_2d, _c64_2d, _py_c), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128 | Any]])
assert_type(ss2tf(_c64_2d, _c64_2d, _py_c_1d, _py_c), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128 | Any]])
assert_type(ss2tf(_c64_2d, _c64_2d, _c64_2d, _py_c_1d), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128 | Any]])
assert_type(ss2tf(_f64_2d, _c128_2d, _f64_2d, _f64_2d), tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128 | Any]])
assert_type(ss2tf(_c64_2d, _c64_2d, _c64_2d, _py_c), tuple[onp.Array2D[np.complex128 | Any], onp.Array1D[np.complex128 | Any]])

# zpk2ss

assert_type(
    zpk2ss(_f64_1d, _f64_1d, 1),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    zpk2ss(_c128_1d, _c128_1d, 1),
    tuple[
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.float64],
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.complex128 | Any],
    ],
)
assert_type(
    zpk2ss(_py_f, _py_f, 1),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    zpk2ss(_py_c, _py_f, 1),
    tuple[
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.float64],
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.complex128 | Any],
    ],
)
assert_type(
    zpk2ss(_f64_1d, _f64_1d, _f32),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    zpk2ss(_f64_1d, _f64_1d, _c64),
    tuple[
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.float64],
        onp.Array2D[np.complex128 | Any],
        onp.Array2D[np.complex128 | Any],
    ],
)
assert_type(
    zpk2ss(_f32_1d, _f64_1d, 1),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    zpk2ss(_f32_1d, _f32_1d, 1),
    tuple[onp.Array2D[np.float64 | Any], onp.Array2D[np.float64], onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any]],
)

# ss2zpk

assert_type(
    ss2zpk(_f64_2d, _f64_2d, _py_f_1d, _py_f),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64],
)
assert_type(
    ss2zpk(_c128_2d, _c128_2d, _py_c_1d, _py_c), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]
)
assert_type(
    ss2zpk(_f32_2d, _f64_2d, _f32_2d, _py_f),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64],
)
assert_type(
    ss2zpk(_f32_2d, _f32_2d, _py_f_1d, _py_f),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64],
)
assert_type(
    ss2zpk(_f32_2d, _f32_2d, _f32_2d, _py_f_1d),
    tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64],
)
assert_type(
    ss2zpk(_f32_2d, _f32_2d, _f32_2d, _py_f),
    tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.float64 | Any], np.float64 | Any],
)
assert_type(
    ss2zpk(_c64_2d, _c128_2d, _c64_2d, _py_c), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]
)
assert_type(
    ss2zpk(_c64_2d, _c64_2d, _py_c_1d, _py_c), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]
)
assert_type(
    ss2zpk(_c64_2d, _c64_2d, _c64_2d, _py_c_1d), tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]
)
assert_type(
    ss2zpk(_c64_2d, _c64_2d, _c64_2d, _py_c),
    tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.complex128 | Any], np.complex128 | Any],
)

# cont2discrete

assert_type(cont2discrete((_f64_2d, _f64_1d), 0.01), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], float])
assert_type(
    cont2discrete((_f64_1d, _f64_1d, 0.5), 0.01),
    tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.float64 | Any], np.float64, float],
)
assert_type(
    cont2discrete((_f32_1d, _f32_1d, _f32), 0.01),
    tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.float64 | Any], np.float64, float],
)
assert_type(
    cont2discrete((_f64_2d, _f64_2d, _f64_2d, _f64_2d), 0.01),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], float],
)
assert_type(
    cont2discrete((_c128_2d, _c128_1d), 0.01), tuple[onp.Array2D[np.complex128 | Any], onp.Array1D[np.float64 | Any], float]
)
assert_type(
    cont2discrete((_c128_1d, _c128_1d, 1j), 0.01),
    tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.complex128 | Any], np.complex128 | Any, float],
)
assert_type(
    cont2discrete((_c64_1d, _c64_1d, _c64), 0.01),
    tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.complex128 | Any], np.complex128 | Any, float],
)

assert_type(
    cont2discrete((_f16_2d, _f16_2d, _f16_2d, _f16_2d), 0.01),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float16], onp.Array2D[np.float16], float],
)
assert_type(
    cont2discrete((_f32_2d, _f32_2d, _f32_2d, _f32_2d), 0.01),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float32], onp.Array2D[np.float32], float],
)
assert_type(
    cont2discrete((_c64_2d, _c64_2d, _c64_2d, _c64_2d), 0.01),
    tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array2D[np.complex64], onp.Array2D[np.complex64], float],
)
assert_type(
    cont2discrete((_c128_2d, _c128_2d, _c128_2d, _c128_2d), 0.01),
    tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array2D[np.complex128], float],
)
assert_type(
    cont2discrete((_c128_2d, _f64_2d, _f64_2d, _f64_2d), 0.01),
    tuple[onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], float],
)
assert_type(
    cont2discrete((_i64_2d, _i64_2d, _f64_2d, _f64_2d), 0.01),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], float],
)
assert_type(
    cont2discrete((_f64_2d, _f64_2d, _i64_2d, _i64_2d), 0.01),
    tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any], float],
)
assert_type(
    cont2discrete((_f32_2d, _f32_2d, _f32_2d, _f32_2d), 0.01, "bilinear"),
    tuple[onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], float],
)
assert_type(
    cont2discrete((_c64_2d, _c64_2d, _c64_2d, _c64_2d), 0.01, "impulse"),
    tuple[onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], onp.Array2D[Any], float],
)

assert_type(cont2discrete(_tf_c_f64, 0.01), TransferFunctionDiscrete[np.float64, float])
assert_type(cont2discrete(_zpk_c_i64, 0.01), ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float])
assert_type(cont2discrete(_zpk_c_f64, 0.01), ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float])
assert_type(cont2discrete(_ss_c_f64, 0.01), StateSpaceDiscrete[np.float64, np.float64, float])
assert_type(cont2discrete(_lti_c_f64, 0.01), dlti[np.float64, np.float64, float])
assert_type(cont2discrete((_py_f_1d, _py_f_1d), 0.01), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], float])
assert_type(
    cont2discrete((_py_c_1d, _py_f_1d), 0.01), tuple[onp.Array2D[np.complex128 | Any], onp.Array1D[np.float64 | Any], float]
)
