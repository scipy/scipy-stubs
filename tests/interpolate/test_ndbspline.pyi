# type-tests for `interpolate/_ndbspline.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.interpolate import NdBSpline, make_lsq_ndbspline
from scipy.interpolate._ndbspline import make_ndbspl
from scipy.sparse.linalg import gcrotmk, spsolve

###

_py_i_1d: list[int]
_i64_1d: onp.Array1D[np.int64]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_c128_nd: onp.ArrayND[np.complex128]
_f64_c128_nd: onp.ArrayND[np.float64 | np.complex128]

_knots: tuple[onp.Array1D[np.float64], ...]

_ndbspl_f64: NdBSpline[np.float64]
_ndbspl_c128: NdBSpline[np.complex128]

assert_type(NdBSpline(_knots, _f64_nd, 3), NdBSpline[np.float64])
assert_type(NdBSpline(_knots, _f64_nd, _py_i_1d), NdBSpline[np.float64])
assert_type(NdBSpline(_knots, _f64_nd, _i64_1d), NdBSpline[np.float64])
assert_type(_ndbspl_f64(_f64_nd), onp.ArrayND[np.float64])
assert_type(_ndbspl_f64.derivative(_i64_1d), NdBSpline[np.float64])
assert_type(_ndbspl_f64.k, tuple[np.int64, ...])
assert_type(_ndbspl_f64.t, tuple[onp.Array1D[np.float64], ...])
assert_type(_ndbspl_f64.c, onp.ArrayND[np.float64])

assert_type(NdBSpline(_knots, _c128_nd, 3), NdBSpline[np.complex128])
assert_type(_ndbspl_c128(_f64_nd), onp.ArrayND[np.complex128])
assert_type(_ndbspl_c128.derivative(_i64_1d), NdBSpline[np.complex128])
assert_type(_ndbspl_c128.k, tuple[np.int64, ...])
assert_type(_ndbspl_c128.t, tuple[onp.Array1D[np.float64], ...])
assert_type(_ndbspl_c128.c, onp.ArrayND[np.complex128])

assert_type(NdBSpline(_knots, _f64_c128_nd, 3), NdBSpline[Any])

###
# make_lsq_ndbspline

assert_type(make_lsq_ndbspline(_f64_2d, _f64_nd, _knots), NdBSpline[np.float64])
assert_type(make_lsq_ndbspline((_f64_1d, _f64_1d), _c128_nd, _knots, grid=True), NdBSpline[np.complex128])
assert_type(make_lsq_ndbspline(_f64_2d, _f64_c128_nd, _knots), NdBSpline[Any])

###
# make_ndbspl

assert_type(make_ndbspl(_knots, _f64_nd, solver=gcrotmk), NdBSpline[np.float64])
assert_type(make_ndbspl(_knots, _c128_nd, solver=spsolve), NdBSpline[np.complex128])
assert_type(make_ndbspl(_knots, _f64_c128_nd), NdBSpline[Any])
