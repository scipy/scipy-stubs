# type-tests for `interpolate/_ndgriddata.pyi` and `interpolate/_interpnd.pyi`

from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator, NearestNDInterpolator, griddata
from scipy.spatial import KDTree

###

pts_2d: onp.Array2D[np.float64]
vals_f: onp.Array1D[np.float64]
vals_c: onp.Array1D[np.complex128]
xi: onp.Array2D[np.float64]
_f: float
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

###
# NearestNDInterpolator

nn_f = NearestNDInterpolator(pts_2d, _py_f_2d)
assert_type(nn_f, NearestNDInterpolator[np.float64])

nn_c = NearestNDInterpolator(pts_2d, _py_c_2d)
assert_type(nn_c, NearestNDInterpolator[np.complex128])
assert_type(nn_f(_f, _f), onp.ArrayND[np.float64])
assert_type(nn_f.tree, KDTree)

###
# LinearNDInterpolator

ln_f = LinearNDInterpolator(pts_2d, vals_f)
assert_type(ln_f, LinearNDInterpolator[np.float64])

ln_c = LinearNDInterpolator(pts_2d, vals_c)
assert_type(ln_c, LinearNDInterpolator[np.complex128])
assert_type(ln_f(_f, _f), onp.ArrayND[np.float64])

###
# CloughTocher2DInterpolator

ct_f = CloughTocher2DInterpolator(pts_2d, vals_f)
assert_type(ct_f, CloughTocher2DInterpolator[np.float64])

ct_c = CloughTocher2DInterpolator(pts_2d, vals_c)
assert_type(ct_c, CloughTocher2DInterpolator[np.complex128])

###
# griddata

assert_type(griddata(pts_2d, vals_f, (_f, _f)), onp.ArrayND[np.float64])
assert_type(griddata(pts_2d, vals_c, xi), onp.ArrayND[np.complex128])
