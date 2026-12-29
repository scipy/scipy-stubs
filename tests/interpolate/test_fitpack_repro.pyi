from collections.abc import Generator
from typing import assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.interpolate import BSpline, generate_knots, make_splprep, make_splrep

_i64: np.int64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]

###
# generate_knots

assert_type(generate_knots(_f64_1d, _f64_1d), Generator[onp.Array1D[np.float64]])
assert_type(generate_knots(_f64_1d, _f64_1d, k=_i64, nest=_i64), Generator[onp.Array1D[np.float64]])
assert_type(generate_knots(xp.arange(8.0), xp.arange(8.0)), Generator[Array])

###
# make_splrep

assert_type(make_splrep(_f64_1d, _f64_1d), BSpline[np.float64])
assert_type(make_splrep(_f64_1d, _f64_1d, k=_i64, nest=_i64), BSpline[np.float64])
assert_type(make_splrep(xp.arange(8.0), xp.arange(8.0)), BSpline[np.float64, Array])

###
# make_splprep

assert_type(make_splprep(_f64_2d), tuple[BSpline[np.float64], onp.Array1D[np.float64]])
assert_type(make_splprep(_f64_2d, k=_i64, nest=_i64), tuple[BSpline[np.float64], onp.Array1D[np.float64]])
assert_type(make_splprep([xp.arange(8.0), xp.arange(8.0)]), tuple[BSpline[np.float64, Array], Array])
