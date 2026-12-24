from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy import LowLevelCallable
from scipy.interpolate import RBFInterpolator

y2d: onp.Array2D[np.float64]
x2d: onp.Array2D[np.float64]
d1d_f: onp.Array1D[np.float64]
d1d_c: onp.Array1D[np.complex128]
d2d_f: onp.Array2D[np.float64]
d2d_c: onp.Array2D[np.complex128]
dnd_f: onp.ArrayND[np.float64]
dnd_c: onp.ArrayND[np.complex128]
dnd_n: onp.ArrayND[npc.number]
l1d_f: list[float]
l1d_c: list[complex]
l2d_f: list[list[float]]
l2d_c: list[list[complex]]
llc: LowLevelCallable

rbf_f1 = RBFInterpolator(y2d, d1d_f)
assert_type(rbf_f1, RBFInterpolator[np.float64, tuple[int]])
assert_type(rbf_f1(x2d), onp.ArrayND[np.float64])
assert_type(rbf_f1.d, onp.Array2D[np.float64])
assert_type(rbf_f1.d_shape, tuple[int, ...])
assert_type(rbf_f1.neighbors, int | None)
assert_type(rbf_f1.powers, onp.Array2D[np.int64])
assert_type(rbf_f1.__getstate__(), dict[str, Any])

rbf_c1 = RBFInterpolator(y2d, d1d_c)
assert_type(rbf_c1, RBFInterpolator[np.complex128, tuple[int]])
assert_type(rbf_c1(x2d), onp.ArrayND[np.complex128])

rbf_f2 = RBFInterpolator(y2d, d2d_f)
assert_type(rbf_f2, RBFInterpolator[np.float64, tuple[int, int]])
assert_type(rbf_f2(x2d), onp.ArrayND[np.float64])

rbf_c2 = RBFInterpolator(y2d, d2d_c)
assert_type(rbf_c2, RBFInterpolator[np.complex128, tuple[int, int]])
assert_type(rbf_c2(x2d), onp.ArrayND[np.complex128])

assert_type(RBFInterpolator(y2d, dnd_f), RBFInterpolator[np.float64])
assert_type(RBFInterpolator(y2d, dnd_c), RBFInterpolator[np.complex128])
assert_type(RBFInterpolator(y2d, dnd_n), RBFInterpolator[Any])
assert_type(RBFInterpolator(y2d, l1d_f), RBFInterpolator[np.float64, tuple[int]])
assert_type(RBFInterpolator(y2d, l1d_c), RBFInterpolator[np.complex128, tuple[int]])
assert_type(RBFInterpolator(y2d, l2d_f), RBFInterpolator[np.float64, tuple[int, int]])
assert_type(RBFInterpolator(y2d, l2d_c), RBFInterpolator[np.complex128, tuple[int, int]])

assert_type(RBFInterpolator(y2d, d1d_f, kernel="matern1_2", epsilon=1.0), RBFInterpolator[np.float64, tuple[int]])
assert_type(RBFInterpolator(y2d, d1d_f, kernel=llc, epsilon=1.0, degree=0), RBFInterpolator[np.float64, tuple[int]])
