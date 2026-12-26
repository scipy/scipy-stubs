from collections.abc import Sequence
from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from .test_basic import (
    c64_1d,
    c64_2d,
    c128_1d,
    c128_2d,
    c160_1d,
    c160_2d,
    complex_1d,
    complex_2d,
    f32_1d,
    f32_2d,
    f64_1d,
    f64_2d,
    f80_1d,
    f80_2d,
    float_1d,
    float_2d,
    i16_1d,
    i16_2d,
    int_1d,
    int_2d,
)
from scipy.fft import dct, dctn, dst, dstn, idct, idctn, idst, idstn

_i64: np.int64
_b_1d: onp.Array1D[np.bool]
_f_nd: onp.ArrayND[npc.floating]
_c64_1d_list: list[onp.Array1D[np.complex64]]
_py_c_seq: Sequence[complex]
_any_nd_list: list[onp.ArrayND[Any]]

###
# NOTE: the signatures are practically equivalent

# dct
assert_subtype[onp.Array1D[np.float64]](dct(int_1d))
assert_subtype[onp.Array1D[np.float64]](dct(float_1d))
assert_subtype[onp.Array1D[np.float64]](dct(float_1d))
assert_subtype[onp.Array1D[np.complex128]](dct(complex_1d))
assert_subtype[onp.Array1D[np.float64]](dct(i16_1d))
assert_subtype[onp.Array1D[np.float32]](dct(f32_1d))
assert_subtype[onp.Array1D[np.float64]](dct(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dct(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dct(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dct(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dct(c160_1d))
assert_subtype[onp.Array2D[np.float64]](dct(int_2d))
assert_subtype[onp.Array2D[np.float64]](dct(float_2d))
assert_subtype[onp.Array2D[np.complex128]](dct(complex_2d))
assert_subtype[onp.Array2D[np.float64]](dct(i16_2d))
assert_subtype[onp.Array2D[np.float32]](dct(f32_2d))
assert_subtype[onp.Array2D[np.float64]](dct(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dct(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dct(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dct(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dct(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dct(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dct(_py_c_seq))
assert_subtype[onp.ArrayND[np.float64]](dct(_any_nd_list))
assert_type(dct(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dct(_b_1d))
assert_type(dct(f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(dct(f64_1d, workers=_i64), onp.Array1D[np.float64])
assert_type(dct(xp.ones(3)), Array)
# idct
assert_subtype[onp.Array1D[np.float64]](idct(int_1d))
assert_subtype[onp.Array1D[np.float64]](idct(float_1d))
assert_subtype[onp.Array1D[np.float64]](idct(float_1d))
assert_subtype[onp.Array1D[np.complex128]](idct(complex_1d))
assert_subtype[onp.Array1D[np.float64]](idct(i16_1d))
assert_subtype[onp.Array1D[np.float32]](idct(f32_1d))
assert_subtype[onp.Array1D[np.float64]](idct(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idct(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idct(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idct(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idct(c160_1d))
assert_subtype[onp.Array2D[np.float64]](idct(int_2d))
assert_subtype[onp.Array2D[np.float64]](idct(float_2d))
assert_subtype[onp.Array2D[np.complex128]](idct(complex_2d))
assert_subtype[onp.Array2D[np.float64]](idct(i16_2d))
assert_subtype[onp.Array2D[np.float32]](idct(f32_2d))
assert_subtype[onp.Array2D[np.float64]](idct(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idct(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idct(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idct(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idct(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idct(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idct(_py_c_seq))
assert_type(idct(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idct(_b_1d))
assert_type(idct(f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(idct(xp.ones(3)), Array)

# dst
assert_subtype[onp.Array1D[np.float64]](dst(int_1d))
assert_subtype[onp.Array1D[np.float64]](dst(float_1d))
assert_subtype[onp.Array1D[np.float64]](dst(float_1d))
assert_subtype[onp.Array1D[np.complex128]](dst(complex_1d))
assert_subtype[onp.Array1D[np.float64]](dst(i16_1d))
assert_subtype[onp.Array1D[np.float32]](dst(f32_1d))
assert_subtype[onp.Array1D[np.float64]](dst(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dst(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dst(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dst(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dst(c160_1d))
assert_subtype[onp.Array2D[np.float64]](dst(int_2d))
assert_subtype[onp.Array2D[np.float64]](dst(float_2d))
assert_subtype[onp.Array2D[np.complex128]](dst(complex_2d))
assert_subtype[onp.Array2D[np.float64]](dst(i16_2d))
assert_subtype[onp.Array2D[np.float32]](dst(f32_2d))
assert_subtype[onp.Array2D[np.float64]](dst(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dst(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dst(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dst(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dst(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dst(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dst(_py_c_seq))
assert_type(dst(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dst(_b_1d))
assert_type(dst(f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(dst(xp.ones(3)), Array)
# idst
assert_subtype[onp.Array1D[np.float64]](idst(int_1d))
assert_subtype[onp.Array1D[np.float64]](idst(float_1d))
assert_subtype[onp.Array1D[np.float64]](idst(float_1d))
assert_subtype[onp.Array1D[np.complex128]](idst(complex_1d))
assert_subtype[onp.Array1D[np.float64]](idst(i16_1d))
assert_subtype[onp.Array1D[np.float32]](idst(f32_1d))
assert_subtype[onp.Array1D[np.float64]](idst(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idst(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idst(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idst(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idst(c160_1d))
assert_subtype[onp.Array2D[np.float64]](idst(int_2d))
assert_subtype[onp.Array2D[np.float64]](idst(float_2d))
assert_subtype[onp.Array2D[np.complex128]](idst(complex_2d))
assert_subtype[onp.Array2D[np.float64]](idst(i16_2d))
assert_subtype[onp.Array2D[np.float32]](idst(f32_2d))
assert_subtype[onp.Array2D[np.float64]](idst(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idst(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idst(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idst(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idst(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idst(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idst(_py_c_seq))
assert_type(idst(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idst(_b_1d))
assert_type(idst(f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(idst(xp.ones(3)), Array)

# dctn
assert_subtype[onp.Array1D[np.float64]](dctn(int_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(float_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(float_1d))
assert_subtype[onp.Array1D[np.complex128]](dctn(complex_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(i16_1d))
assert_subtype[onp.Array1D[np.float32]](dctn(f32_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dctn(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dctn(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dctn(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dctn(c160_1d))
assert_subtype[onp.Array2D[np.float64]](dctn(int_2d))
assert_subtype[onp.Array2D[np.float64]](dctn(float_2d))
assert_subtype[onp.Array2D[np.complex128]](dctn(complex_2d))
assert_subtype[onp.Array2D[np.float64]](dctn(i16_2d))
assert_subtype[onp.Array2D[np.float32]](dctn(f32_2d))
assert_subtype[onp.Array2D[np.float64]](dctn(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dctn(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dctn(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dctn(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dctn(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dctn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dctn(_py_c_seq))
assert_type(dctn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dctn(_b_1d))
assert_type(dctn(xp.ones(3)), Array)
# idctn
assert_subtype[onp.Array1D[np.float64]](idctn(int_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(float_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(float_1d))
assert_subtype[onp.Array1D[np.complex128]](idctn(complex_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(i16_1d))
assert_subtype[onp.Array1D[np.float32]](idctn(f32_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idctn(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idctn(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idctn(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idctn(c160_1d))
assert_subtype[onp.Array2D[np.float64]](idctn(int_2d))
assert_subtype[onp.Array2D[np.float64]](idctn(float_2d))
assert_subtype[onp.Array2D[np.complex128]](idctn(complex_2d))
assert_subtype[onp.Array2D[np.float64]](idctn(i16_2d))
assert_subtype[onp.Array2D[np.float32]](idctn(f32_2d))
assert_subtype[onp.Array2D[np.float64]](idctn(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idctn(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idctn(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idctn(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idctn(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idctn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idctn(_py_c_seq))
assert_type(idctn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idctn(_b_1d))
assert_type(idctn(xp.ones(3)), Array)

# dstn
assert_subtype[onp.Array1D[np.float64]](dstn(int_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(float_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(float_1d))
assert_subtype[onp.Array1D[np.complex128]](dstn(complex_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(i16_1d))
assert_subtype[onp.Array1D[np.float32]](dstn(f32_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dstn(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dstn(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dstn(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dstn(c160_1d))
assert_subtype[onp.Array2D[np.float64]](dstn(int_2d))
assert_subtype[onp.Array2D[np.float64]](dstn(float_2d))
assert_subtype[onp.Array2D[np.complex128]](dstn(complex_2d))
assert_subtype[onp.Array2D[np.float64]](dstn(i16_2d))
assert_subtype[onp.Array2D[np.float32]](dstn(f32_2d))
assert_subtype[onp.Array2D[np.float64]](dstn(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dstn(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dstn(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dstn(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dstn(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dstn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dstn(_py_c_seq))
assert_type(dstn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dstn(_b_1d))
assert_type(dstn(xp.ones(3)), Array)
# idstn
assert_subtype[onp.Array1D[np.float64]](idstn(int_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(float_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(float_1d))
assert_subtype[onp.Array1D[np.complex128]](idstn(complex_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(i16_1d))
assert_subtype[onp.Array1D[np.float32]](idstn(f32_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idstn(f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idstn(c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idstn(c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idstn(c160_1d))
assert_subtype[onp.Array2D[np.float64]](idstn(int_2d))
assert_subtype[onp.Array2D[np.float64]](idstn(float_2d))
assert_subtype[onp.Array2D[np.complex128]](idstn(complex_2d))
assert_subtype[onp.Array2D[np.float64]](idstn(i16_2d))
assert_subtype[onp.Array2D[np.float32]](idstn(f32_2d))
assert_subtype[onp.Array2D[np.float64]](idstn(f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idstn(f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idstn(c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idstn(c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idstn(c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idstn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idstn(_py_c_seq))
assert_type(idstn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idstn(_b_1d))
assert_type(idstn(xp.ones(3)), Array)
