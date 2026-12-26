# type-tests for `interpolate/_ndgriddata.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator, NearestNDInterpolator, griddata
from scipy.spatial import Delaunay, KDTree

###

pts_2d: onp.Array2D[np.float64]
vals_f: onp.Array1D[np.float64]
vals_c: onp.Array1D[np.complex128]
_c64_1d: onp.Array1D[np.complex64]
xi: onp.Array2D[np.float64]
_tri: Delaunay
_f: float
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

###
# NearestNDInterpolator

nn_f = NearestNDInterpolator(pts_2d, _py_f_2d)
assert_type(nn_f, NearestNDInterpolator[np.float64])

nn_c = NearestNDInterpolator(pts_2d, _py_c_2d)
assert_type(nn_c, NearestNDInterpolator[np.complex128])

assert_type(NearestNDInterpolator(_tri, _py_f_2d), NearestNDInterpolator[np.float64])
assert_type(NearestNDInterpolator(_tri, _py_c_2d), NearestNDInterpolator[np.complex128])
assert_type(NearestNDInterpolator(pts_2d, vals_c), NearestNDInterpolator[np.complex128])
assert_type(NearestNDInterpolator(pts_2d, _c64_1d), NearestNDInterpolator[Any])
assert_type(NearestNDInterpolator(pts_2d, vals_f, tree_options={"boxsize": 1.0}), NearestNDInterpolator[np.float64])

assert_type(nn_f(_f, _f), onp.ArrayND[np.float64])
assert_type(nn_f.tree, KDTree)
assert_type(nn_f.points, onp.Array2D[np.float64])
assert_type(nn_f.values, onp.ArrayND[np.float64])
assert_type(nn_c.values, onp.ArrayND[np.complex128])
assert_type(nn_f.scale, onp.Array1D[np.float64] | None)
assert_type(nn_f.offset, onp.Array1D[np.float64])
assert_type(nn_f.tri, Delaunay | None)
assert_type(nn_f.fill_value, float | Any)
assert_type(nn_f.is_complex, bool)
assert_type(nn_f.values_shape, tuple[Any, ...])

###
# LinearNDInterpolator

ln_f = LinearNDInterpolator(pts_2d, vals_f)
assert_type(ln_f, LinearNDInterpolator[np.float64])

ln_c = LinearNDInterpolator(pts_2d, vals_c)
assert_type(ln_c, LinearNDInterpolator[np.complex128])
assert_type(ln_f(_f, _f), onp.ArrayND[np.float64])
assert_type(ln_f.tri, Delaunay)

###
# CloughTocher2DInterpolator

ct_f = CloughTocher2DInterpolator(pts_2d, vals_f)
assert_type(ct_f, CloughTocher2DInterpolator[np.float64])

ct_c = CloughTocher2DInterpolator(pts_2d, vals_c)
assert_type(ct_c, CloughTocher2DInterpolator[np.complex128])
assert_type(ct_f.tri, Delaunay)
assert_type(ct_f.grad, onp.Array3D[np.float64])
assert_type(ct_c.grad, onp.Array3D[np.complex128])

###
# griddata

assert_type(griddata(pts_2d, vals_f, (_f, _f)), onp.ArrayND[np.float64])
assert_type(griddata(pts_2d, vals_c, xi), onp.ArrayND[np.complex128])
assert_type(griddata(vals_f, vals_f, _py_f_1d), onp.ArrayND[np.float64])
assert_type(griddata(xp.arange(5.0), xp.arange(5.0), xp.arange(3.0)), Array)
