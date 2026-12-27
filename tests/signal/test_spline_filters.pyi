# type-tests for `signal/_spline_filters.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.signal import (
    cspline1d,
    cspline1d_eval,
    cspline2d,
    gauss_spline,
    qspline1d,
    qspline1d_eval,
    qspline2d,
    spline_filter,
    symiirorder1,
    symiirorder2,
)

###

type _F64_1D = onp.Array1D[np.float64]
type _F64_2D = onp.Array2D[np.float64]
type _F32_1D = onp.Array1D[np.float32]
type _F32_2D = onp.Array2D[np.float32]
type _F16_1D = onp.Array1D[np.float16]
type _FQ_1D = onp.Array1D[np.float64 | np.longdouble]
type _FQ_2D = onp.Array2D[np.float64 | np.longdouble]
type _FQ_3D = onp.Array3D[np.float64 | np.longdouble]
type _FQ_ND = onp.ArrayND[np.float64 | np.longdouble, tuple[int] | tuple[Any, ...]]
type _F80_1D = onp.Array1D[npc.floating80]
type _LD_1D = onp.Array1D[np.longdouble]
type _C64_2D = onp.Array2D[np.complex64]
type _C128_1D = onp.Array1D[np.complex128]
type _C128_2D = onp.Array2D[np.complex128]
type _CQ_1D = onp.Array1D[np.complex128 | np.clongdouble]
type _CQ_2D = onp.Array2D[np.complex128 | np.clongdouble]
type _CQ_3D = onp.Array3D[np.complex128 | np.clongdouble]
type _CQ_ND = onp.ArrayND[np.complex128 | np.clongdouble]
type _C160_1D = onp.Array1D[npc.complexfloating160]

###

_i64_1d: onp.Array1D[np.int64]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_c64_2d: _C64_2D
_f64_1d: _F64_1D
_f80_1d: _F80_1D
_any_nd: onp.ArrayND[Any]
_c128_1d: _C128_1D
_c160_1d: _C160_1D

_f64_2d: _F64_2D
_c128_2d: _C128_2D
_n: onp.ToFloat
_c: onp.ToComplex
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_f_3d: list[list[list[float]]]
_py_c_1d: list[complex]
_py_c_2d: list[list[complex]]
_py_c_3d: list[list[list[complex]]]
_f_nd_like: onp.ToFloatND
_c_nd_like: onp.ToJustComplexND

###

# cspline1d

assert_type(cspline1d(_i64_1d), _FQ_1D)
assert_type(cspline1d(_f64_1d), _F64_1D)
assert_type(cspline1d(_f80_1d), _F80_1D)
assert_type(cspline1d(_c128_1d), _C128_1D)
assert_type(cspline1d(_c160_1d), _C160_1D)
assert_type(cspline1d(xp.ones(3)), Array)

# cspline1d_eval

assert_type(cspline1d_eval(_f64_1d, _i64_1d), _F64_1D)
assert_type(cspline1d_eval(_f64_1d, _f64_1d), _F64_1D)
assert_type(cspline1d_eval(_f80_1d, _f64_1d), _F80_1D)
assert_type(cspline1d_eval(_c128_1d, _f64_1d), _C128_1D)
assert_type(cspline1d_eval(_c160_1d, _f64_1d), _C160_1D)
assert_type(cspline1d_eval(_f64_1d, _f64_2d), _F64_2D)
assert_type(cspline1d_eval(_f64_1d, 1.5), onp.ArrayND[np.float64, tuple[int] | tuple[Any, ...]])
assert_type(cspline1d_eval(xp.ones(3), xp.ones(2)), Array)

# cspline2d

assert_type(cspline2d(_i64_1d), _F64_2D)
assert_type(cspline2d(_f64_1d), _F64_1D)
assert_type(cspline2d(_f64_2d), _F64_2D)
assert_type(cspline2d(_c128_1d), _C128_1D)
assert_type(cspline2d(_c128_2d), _C128_2D)
assert_type(cspline2d(_f32_2d), _F32_2D)
assert_type(cspline2d(_c64_2d), _C64_2D)
assert_type(cspline2d(_py_c_2d), onp.Array2D[np.complex128])
assert_type(cspline2d(xp.ones((64, 64))), Array)

# gauss_spline

assert_type(gauss_spline(0.0, _n), np.float64)
assert_type(gauss_spline(_i64_1d, _n), _F64_1D)
assert_type(gauss_spline(_f16_1d, _n), _F16_1D)
assert_type(gauss_spline(_f32_1d, _n), _F32_1D)
assert_type(gauss_spline(_f32_2d, _n), _F32_2D)
assert_type(gauss_spline(_f64_1d, _n), _F64_1D)
assert_type(gauss_spline(_f80_1d, _n), _F80_1D)
assert_type(gauss_spline(_f64_2d, _n), _F64_2D)
assert_type(gauss_spline(_c128_1d, _n), _C128_1D)
assert_type(gauss_spline(_c128_2d, _n), _C128_2D)
assert_type(gauss_spline(_c160_1d, _n), _C160_1D)
assert_type(gauss_spline(_py_f_1d, _n), _FQ_1D)
assert_type(gauss_spline(_py_f_2d, _n), _FQ_2D)
assert_type(gauss_spline(_py_f_3d, _n), _FQ_3D)
assert_type(gauss_spline(_f_nd_like, _n), _FQ_ND)
assert_type(gauss_spline(_py_c_1d, _n), _CQ_1D)
assert_type(gauss_spline(_py_c_2d, _n), _CQ_2D)
assert_type(gauss_spline(_py_c_3d, _n), _CQ_3D)
assert_type(gauss_spline(_c_nd_like, _n), _CQ_ND)
assert_type(gauss_spline(xp.ones(3), 3), Array)

# spline_filter

assert_type(spline_filter(_f32_1d, _n), _F32_2D)
assert_type(spline_filter(_f32_2d, _n), _F32_2D)
assert_type(spline_filter(_f64_1d, _n), _F64_2D)
assert_type(spline_filter(_f64_2d, _n), _F64_2D)
assert_type(spline_filter(_c64_2d, 0), _C64_2D)
assert_type(spline_filter(_c128_2d, 0), _C128_2D)
assert_type(spline_filter(_py_f_2d, 0.1), _F64_2D)
assert_type(spline_filter(xp.ones((64, 64))), Array)

# qspline1d

assert_type(qspline1d(_i64_1d, _n), _FQ_1D)
assert_type(qspline1d(_f64_1d, _n), _F64_1D)
assert_type(qspline1d(_f80_1d, _n), _F80_1D)
assert_type(qspline1d(_c128_1d, _n), _C128_1D)
assert_type(qspline1d(_c160_1d, _n), _C160_1D)
assert_type(qspline1d(_py_f_1d, _n), _FQ_1D)
assert_type(qspline1d(_py_c_1d, _n), _CQ_1D)
assert_type(qspline1d(_f_nd_like, _n), _FQ_1D)
assert_type(qspline1d(_c_nd_like, _n), _CQ_1D)
assert_type(qspline1d(_f32_2d, _n), _FQ_1D)
assert_type(qspline1d(_c64_2d, _n), _CQ_1D)
assert_type(qspline1d(xp.ones(3)), Array)

# qspline1d_eval

assert_type(qspline1d_eval(_f64_1d, _i64_1d), _F64_1D)
assert_type(qspline1d_eval(_f64_1d, _f64_1d), _F64_1D)
assert_type(qspline1d_eval(_f32_1d, _f64_1d), _F64_1D)
assert_type(qspline1d_eval(_i64_1d, _f64_1d), _F64_1D)
assert_type(qspline1d_eval(_f80_1d, _f64_1d), _F64_1D)
assert_type(qspline1d_eval(_f64_1d, _f32_1d), _F32_1D)
assert_type(qspline1d_eval(_f64_1d, _f80_1d), _LD_1D)
assert_type(qspline1d_eval(_f64_1d, _f32_2d), _F32_2D)
assert_type(qspline1d_eval(_f64_1d, 1.5), onp.ArrayND[np.float64, tuple[int] | tuple[Any, ...]])
assert_type(qspline1d_eval(_f64_1d, _f16_1d), onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]])
assert_subtype[onp.ArrayND[np.float64]](qspline1d_eval(_f64_1d, _any_nd))
assert_type(qspline1d_eval(xp.ones(3), xp.ones(2)), Array)

# qspline2d

assert_type(qspline2d(_i64_1d, _n), _F64_2D)
assert_type(qspline2d(_f64_1d, _n), _F64_1D)
assert_type(qspline2d(_f64_2d, _n), _F64_2D)
assert_type(qspline2d(_c128_1d, _n), _C128_1D)
assert_type(qspline2d(_c128_2d, _n), _C128_2D)
assert_type(qspline2d(_py_f_2d, _n), _F64_2D)
assert_type(qspline2d(_f32_2d, _n), _F32_2D)
assert_type(qspline2d(_c64_2d, _n), _C64_2D)
assert_type(qspline2d(xp.ones((64, 64))), Array)

# symiirorder1

assert_type(symiirorder1(_f32_1d, _c, _c, _n), _F32_1D)
assert_type(symiirorder1(_f64_1d, _c, _c, _n), _F64_1D)
assert_type(symiirorder1(_c64_2d, _c, _c, _n), _C64_2D)
assert_type(symiirorder1(_c128_1d, _c, _c, _n), _C128_1D)
assert_type(symiirorder1(_i64_1d, _n, _n, _n), _F64_1D)
assert_type(symiirorder1(xp.ones(64), 0.5, 0.2), Array)

# symiirorder2

assert_type(symiirorder2(_f32_2d, _n, _n, _n), _F32_2D)
assert_type(symiirorder2(_f64_1d, _n, _n, _n), _F64_1D)
assert_type(symiirorder2(_f64_2d, _n, _n, _n), _F64_2D)
assert_type(symiirorder2(_i64_1d, _n, _n, _n), _F64_1D)
assert_type(symiirorder2(xp.ones(64), 0.5, 0.2), Array)
