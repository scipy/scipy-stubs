from collections.abc import Sequence
from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from .test_basic import (
    _c64_1d,
    _c64_2d,
    _c128_1d,
    _c128_2d,
    _c160_1d,
    _c160_2d,
    _complex_1d,
    _complex_2d,
    _f32_1d,
    _f32_2d,
    _f64_1d,
    _f64_2d,
    _f80_1d,
    _f80_2d,
    _float_1d,
    _float_2d,
    _i16_1d,
    _i16_2d,
    _int_1d,
    _int_2d,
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
assert_subtype[onp.Array1D[np.float64]](dct(_int_1d))
assert_subtype[onp.Array1D[np.float64]](dct(_float_1d))
assert_subtype[onp.Array1D[np.float64]](dct(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](dct(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](dct(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](dct(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](dct(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dct(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dct(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dct(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dct(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](dct(_int_2d))
assert_subtype[onp.Array2D[np.float64]](dct(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](dct(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](dct(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](dct(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](dct(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dct(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dct(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dct(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dct(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dct(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dct(_py_c_seq))
assert_subtype[onp.ArrayND[np.float64]](dct(_any_nd_list))
assert_type(dct(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dct(_b_1d))
assert_type(dct(_f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(dct(_f64_1d, workers=_i64), onp.Array1D[np.float64])
assert_type(dct(xp.ones(3)), Array)
# idct
assert_subtype[onp.Array1D[np.float64]](idct(_int_1d))
assert_subtype[onp.Array1D[np.float64]](idct(_float_1d))
assert_subtype[onp.Array1D[np.float64]](idct(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](idct(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](idct(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](idct(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](idct(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idct(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idct(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idct(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idct(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](idct(_int_2d))
assert_subtype[onp.Array2D[np.float64]](idct(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](idct(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](idct(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](idct(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](idct(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idct(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idct(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idct(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idct(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idct(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idct(_py_c_seq))
assert_type(idct(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idct(_b_1d))
assert_type(idct(_f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(idct(xp.ones(3)), Array)

# dst
assert_subtype[onp.Array1D[np.float64]](dst(_int_1d))
assert_subtype[onp.Array1D[np.float64]](dst(_float_1d))
assert_subtype[onp.Array1D[np.float64]](dst(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](dst(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](dst(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](dst(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](dst(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dst(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dst(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dst(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dst(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](dst(_int_2d))
assert_subtype[onp.Array2D[np.float64]](dst(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](dst(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](dst(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](dst(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](dst(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dst(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dst(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dst(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dst(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dst(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dst(_py_c_seq))
assert_type(dst(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dst(_b_1d))
assert_type(dst(_f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(dst(xp.ones(3)), Array)
# idst
assert_subtype[onp.Array1D[np.float64]](idst(_int_1d))
assert_subtype[onp.Array1D[np.float64]](idst(_float_1d))
assert_subtype[onp.Array1D[np.float64]](idst(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](idst(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](idst(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](idst(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](idst(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idst(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idst(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idst(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idst(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](idst(_int_2d))
assert_subtype[onp.Array2D[np.float64]](idst(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](idst(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](idst(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](idst(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](idst(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idst(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idst(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idst(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idst(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idst(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idst(_py_c_seq))
assert_type(idst(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idst(_b_1d))
assert_type(idst(_f64_1d, n=_i64), onp.Array1D[np.float64])
assert_type(idst(xp.ones(3)), Array)

# dctn
assert_subtype[onp.Array1D[np.float64]](dctn(_int_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(_float_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](dctn(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](dctn(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](dctn(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dctn(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dctn(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dctn(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dctn(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](dctn(_int_2d))
assert_subtype[onp.Array2D[np.float64]](dctn(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](dctn(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](dctn(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](dctn(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](dctn(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dctn(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dctn(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dctn(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dctn(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dctn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dctn(_py_c_seq))
assert_type(dctn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dctn(_b_1d))
assert_type(dctn(xp.ones(3)), Array)
# idctn
assert_subtype[onp.Array1D[np.float64]](idctn(_int_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(_float_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](idctn(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](idctn(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](idctn(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idctn(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idctn(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idctn(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idctn(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](idctn(_int_2d))
assert_subtype[onp.Array2D[np.float64]](idctn(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](idctn(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](idctn(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](idctn(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](idctn(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idctn(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idctn(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idctn(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idctn(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idctn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idctn(_py_c_seq))
assert_type(idctn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idctn(_b_1d))
assert_type(idctn(xp.ones(3)), Array)

# dstn
assert_subtype[onp.Array1D[np.float64]](dstn(_int_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(_float_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](dstn(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](dstn(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](dstn(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](dstn(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](dstn(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](dstn(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](dstn(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](dstn(_int_2d))
assert_subtype[onp.Array2D[np.float64]](dstn(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](dstn(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](dstn(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](dstn(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](dstn(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](dstn(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](dstn(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](dstn(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](dstn(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](dstn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](dstn(_py_c_seq))
assert_type(dstn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](dstn(_b_1d))
assert_type(dstn(xp.ones(3)), Array)
# idstn
assert_subtype[onp.Array1D[np.float64]](idstn(_int_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(_float_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(_float_1d))
assert_subtype[onp.Array1D[np.complex128]](idstn(_complex_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(_i16_1d))
assert_subtype[onp.Array1D[np.float32]](idstn(_f32_1d))
assert_subtype[onp.Array1D[np.float64]](idstn(_f64_1d))
assert_subtype[onp.Array1D[np.longdouble]](idstn(_f80_1d))
assert_subtype[onp.Array1D[np.complex64]](idstn(_c64_1d))
assert_subtype[onp.Array1D[np.complex128]](idstn(_c128_1d))
assert_subtype[onp.Array1D[np.clongdouble]](idstn(_c160_1d))
assert_subtype[onp.Array2D[np.float64]](idstn(_int_2d))
assert_subtype[onp.Array2D[np.float64]](idstn(_float_2d))
assert_subtype[onp.Array2D[np.complex128]](idstn(_complex_2d))
assert_subtype[onp.Array2D[np.float64]](idstn(_i16_2d))
assert_subtype[onp.Array2D[np.float32]](idstn(_f32_2d))
assert_subtype[onp.Array2D[np.float64]](idstn(_f64_2d))
assert_subtype[onp.Array2D[np.longdouble]](idstn(_f80_2d))
assert_subtype[onp.Array2D[np.complex64]](idstn(_c64_2d))
assert_subtype[onp.Array2D[np.complex128]](idstn(_c128_2d))
assert_subtype[onp.Array2D[np.clongdouble]](idstn(_c160_2d))
assert_subtype[onp.ArrayND[np.float64 | Any]](idstn(_c64_1d_list))
assert_subtype[onp.ArrayND[np.complex128]](idstn(_py_c_seq))
assert_type(idstn(_f_nd), onp.ArrayND[npc.floating])
assert_subtype[onp.Array1D[np.float64]](idstn(_b_1d))
assert_type(idstn(xp.ones(3)), Array)
