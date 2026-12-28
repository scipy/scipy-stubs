# type-tests for `interpolate/_ndgriddata.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator, NearestNDInterpolator, griddata
from scipy.spatial import Delaunay, KDTree

###

_pts_2d: onp.Array2D[np.float64]
_vals_f: onp.Array1D[np.float64]
_vals_c: onp.Array1D[np.complex128]
_vals_fc: onp.Array1D[np.float64 | np.complex128]
_f32_1d: onp.Array1D[np.float32]
_c64_1d: onp.Array1D[np.complex64]
_xi: onp.Array2D[np.float64]
_tri: Delaunay
_f: float
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

###
# NearestNDInterpolator

_nn_f = NearestNDInterpolator(_pts_2d, _py_f_2d)
assert_type(_nn_f, NearestNDInterpolator[np.float64])

_nn_c = NearestNDInterpolator(_pts_2d, _py_c_2d)
assert_type(_nn_c, NearestNDInterpolator[np.complex128])

assert_type(NearestNDInterpolator(_tri, _py_f_2d), NearestNDInterpolator[np.float64])
assert_type(NearestNDInterpolator(_tri, _py_c_2d), NearestNDInterpolator[np.complex128])
assert_type(NearestNDInterpolator(_pts_2d, _vals_c), NearestNDInterpolator[np.complex128])
assert_type(NearestNDInterpolator(_pts_2d, _c64_1d), NearestNDInterpolator[Any])
assert_type(NearestNDInterpolator(_pts_2d, _vals_f, tree_options={"boxsize": 1.0}), NearestNDInterpolator[np.float64])

assert_type(_nn_f(_f, _f), onp.ArrayND[np.float64])
assert_type(_nn_f.tree, KDTree)
assert_type(_nn_f.points, onp.Array2D[np.float64])
assert_type(_nn_f.values, onp.ArrayND[np.float64])
assert_type(_nn_c.values, onp.ArrayND[np.complex128])
assert_type(_nn_f.scale, onp.Array1D[np.float64] | None)
assert_type(_nn_f.offset, onp.Array1D[np.float64])
assert_type(_nn_f.tri, Delaunay | None)
assert_type(_nn_f.fill_value, float | Any)
assert_type(_nn_f.is_complex, bool)
assert_type(_nn_f.values_shape, tuple[Any, ...])

###
# LinearNDInterpolator

_ln_f = LinearNDInterpolator(_pts_2d, _vals_f)
assert_type(_ln_f, LinearNDInterpolator[np.float64])

_ln_c = LinearNDInterpolator(_pts_2d, _vals_c)
assert_type(_ln_c, LinearNDInterpolator[np.complex128])
assert_type(_ln_f(_f, _f), onp.ArrayND[np.float64])
assert_type(_ln_f.tri, Delaunay)
assert_type(LinearNDInterpolator(_pts_2d, _vals_fc), LinearNDInterpolator[Any])

###
# CloughTocher2DInterpolator

_ct_f = CloughTocher2DInterpolator(_pts_2d, _vals_f)
assert_type(_ct_f, CloughTocher2DInterpolator[np.float64])

_ct_c = CloughTocher2DInterpolator(_pts_2d, _vals_c)
assert_type(_ct_c, CloughTocher2DInterpolator[np.complex128])
assert_type(_ct_f.tri, Delaunay)
assert_type(_ct_f.grad, onp.Array3D[np.float64])
assert_type(_ct_c.grad, onp.Array3D[np.complex128])
assert_type(CloughTocher2DInterpolator(_pts_2d, _vals_fc), CloughTocher2DInterpolator[Any])

###
# griddata

assert_type(griddata(_pts_2d, _vals_f, (_f, _f)), onp.ArrayND[np.float64])
assert_type(griddata(_pts_2d, _vals_c, _xi), onp.ArrayND[np.complex128])
assert_type(griddata(_vals_f, _vals_f, _py_f_1d), onp.ArrayND[np.float64])
assert_type(griddata(_pts_2d, _vals_fc, _xi), onp.ArrayND[Any])
assert_type(griddata(xp.arange(5.0), xp.arange(5.0), xp.arange(3.0)), Array)
assert_type(griddata(_vals_f, _f32_1d, _vals_f, "nearest"), onp.ArrayND[np.float64 | Any])
assert_type(griddata(_vals_f, _f32_1d, _vals_f), onp.ArrayND[np.float64])
assert_type(griddata(_vals_f, _vals_f, _vals_f, "nearest"), onp.ArrayND[np.float64])
assert_type(griddata(_pts_2d, _f32_1d, _xi, method="cubic"), onp.ArrayND[np.float64])
