# type-tests for `interpolate/_fitpack_py.pyi`

from typing import Any, LiteralString, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.interpolate import (
    BSpline,
    bisplev,
    bisplrep,
    insert,
    make_interp_spline,
    spalde,
    splantider,
    splder,
    splev,
    splint,
    splprep,
    splrep,
    sproot,
)

###

_i64: np.int64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]

type _Float1D = onp.Array1D[np.float64]
type _Float2D = onp.Array2D[np.float64]
type _FloatND = onp.ArrayND[np.float64]
type _TCK1D = tuple[_Float1D, _Float1D, int]
type _TCK2D = tuple[_Float1D, list[_Float1D], int]
type _TCKND = tuple[_Float1D, _FloatND, int]
type _OutTCK2 = list[Any]
type _OutTCKU1 = tuple[list[Any], _Float1D]

_tck_1d: _TCK1D
_tck_2d: _TCK2D
_tck_a2d: tuple[_Float1D, _Float2D, int]
_tck_and: _TCKND
_tck_nd: list[_Float1D | list[_Float1D] | int]
_tck_any: tuple[Any, Any, Any]
tck_prep, _ = splprep(_f64_2d)
_bspl: BSpline[np.float64]
_bspl_c: BSpline[np.complex128]
_bspl_xp = make_interp_spline(xp.arange(8.0), xp.arange(8.0))

###
# splev

assert_type(splev(2.5, _bspl), _FloatND)
assert_type(splev(_f64_1d, _bspl), _FloatND)
assert_type(splev(_f64_1d, _bspl_c), onp.ArrayND[np.complex128])
assert_type(splev(2.5, _tck_1d), _FloatND)
assert_type(splev(2.5, _tck_1d, _i64), _FloatND)
assert_type(splev(_f64_1d, _tck_1d), _FloatND)
assert_type(splev(2.5, _tck_2d), list[_FloatND])
assert_type(splev(_f64_1d, _tck_2d), list[_FloatND])
assert_type(splev(_f64_1d, tck_prep), list[_FloatND])
assert_type(splev(_f64_1d, _tck_nd), _FloatND | Any)
assert_type(splev(_f64_1d, [_f64_1d, _f64_1d, 3]), _FloatND | Any)
assert_type(splev(_f64_1d, _tck_any), Any)
assert_type(splev(2.5, _bspl_xp), Array)

###
# splint

assert_type(splint(0.0, 1.0, _bspl), onp.Array0D[np.float64])
assert_type(splint(0.0, 1.0, _bspl, full_output=False), onp.Array0D[np.float64])
assert_type(splint(0.0, 1.0, _tck_1d), float)
assert_type(splint(0.0, 1.0, _tck_1d, full_output=True), tuple[float, None])
assert_type(splint(0.0, 1.0, _tck_2d), list[float])
assert_type(splint(0.0, 1.0, _tck_2d, full_output=True), list[float])
assert_type(splint(0.0, 1.0, tck_prep), list[float])
assert_type(splint(0.0, 1.0, _tck_nd), float | list[float])
assert_type(splint(0.0, 1.0, _tck_nd, full_output=True), tuple[float, None] | list[float])
assert_type(splint(0.0, 1.0, _tck_any), Any)
assert_type(splint(0.0, 1.0, _bspl_xp), Array)

###
# sproot

assert_type(sproot(_bspl), _Float1D)
assert_type(sproot(_tck_1d), _Float1D)
assert_type(sproot(_tck_1d, _i64), _Float1D)
assert_type(sproot(_tck_2d), list[_Float1D])
assert_type(sproot(tck_prep), list[_Float1D])
assert_type(sproot(_tck_nd), _Float1D | list[_Float1D])
assert_type(sproot(_tck_any), Any)

###
# spalde

assert_type(spalde(0.5, _tck_1d), _Float1D)
assert_type(spalde(0.5, _tck_2d), list[_Float1D])
assert_type(spalde(_f64_1d, _tck_1d), list[_Float1D])
assert_type(spalde(_f64_1d, _tck_2d), list[list[_Float1D]])
assert_type(spalde(_f64_2d, _tck_1d), list[list[_Float1D]])
assert_type(spalde(_f64_2d, _tck_2d), list[list[list[_Float1D]]])
assert_type(spalde(0.5, tck_prep), list[_Float1D])
assert_type(spalde(_f64_1d, tck_prep), list[list[_Float1D]])
assert_type(spalde(_f64_2d, tck_prep), list[list[list[_Float1D]]])
assert_type(spalde(0.5, _tck_nd), _Float1D | list[_Float1D])
assert_type(spalde(_f64_1d, _tck_nd), list[_Float1D] | list[list[_Float1D]])
assert_type(spalde(_f64_2d, _tck_nd), list[list[_Float1D]] | list[list[list[_Float1D]]])
assert_type(spalde(0.5, _tck_any), Any)

###
# insert

assert_type(insert(0.5, _bspl), BSpline[np.float64])
assert_type(insert(0.5, _tck_1d), _TCK1D)
assert_type(insert(0.5, _tck_1d, _i64), _TCK1D)
assert_type(insert(0.5, _tck_2d), _TCK2D)
assert_type(insert(0.5, tck_prep), _TCK2D)
assert_type(insert(0.5, _tck_nd), _TCK1D | _TCK2D)
assert_type(insert(0.5, _tck_any), Any)

###
# splder / splantider

assert_type(splder(_bspl), BSpline[np.float64])
assert_type(splder(_bspl_c), BSpline[np.complex128])
assert_type(splder(_bspl_xp), BSpline[Any, Array])
assert_type(splder(_tck_1d), _TCK1D)
assert_type(splder(_tck_1d, _i64), _TCK1D)
assert_type(splder(_tck_a2d), _TCKND)
assert_subtype[_TCKND](splder(_tck_and))

assert_type(splantider(_bspl), BSpline[np.float64])
assert_type(splantider(_bspl_c), BSpline[np.complex128])
assert_type(splantider(_bspl_xp), BSpline[Any, Array])
assert_type(splantider(_tck_1d), _TCK1D)
assert_type(splantider(_tck_1d, _i64), _TCK1D)
assert_type(splantider(_tck_a2d), _TCKND)
assert_subtype[_TCKND](splantider(_tck_and))

###
# splrep

assert_type(splrep(_f64_1d, _f64_1d), _TCK1D)
assert_type(splrep(_f64_1d, _f64_1d, full_output=True), tuple[_TCK1D, float, int, LiteralString])

###
# splprep

assert_subtype[_OutTCKU1](splprep(_f64_2d))
assert_subtype[_OutTCKU1](splprep(_f64_2d, k=_i64, nest=_i64))
assert_subtype[tuple[_OutTCKU1, float, int, LiteralString]](splprep(_f64_2d, full_output=True))
BSpline(tck_prep[0], tck_prep[1], tck_prep[2])

###
# bisplrep

assert_type(bisplrep(_f64_1d, _f64_1d, _f64_1d), _OutTCK2)
assert_type(bisplrep(_f64_1d, _f64_1d, _f64_1d, kx=_i64, ky=_i64), _OutTCK2)
assert_type(bisplrep(_f64_1d, _f64_1d, _f64_1d, full_output=True), tuple[_OutTCK2, float, int, LiteralString])

###
# bisplev

assert_type(bisplev(2.5, 2.5, _tck_1d), np.float64)
assert_type(bisplev(2.5, 2.5, _tck_1d, _i64, _i64), np.float64)
assert_type(bisplev(2.5, _f64_1d, _tck_1d), _Float1D)
assert_type(bisplev(_f64_1d, 2.5, _tck_1d), _Float2D)
assert_type(bisplev(_f64_1d, _f64_1d, _tck_1d), _Float2D)
