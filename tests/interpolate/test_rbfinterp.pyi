from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy import LowLevelCallable
from scipy.interpolate import RBFInterpolator

_y2d: onp.Array2D[np.float64]
_x2d: onp.Array2D[np.float64]
_d1d_f: onp.Array1D[np.float64]
_d1d_c: onp.Array1D[np.complex128]
_d2d_f: onp.Array2D[np.float64]
_d2d_c: onp.Array2D[np.complex128]
_dnd_f: onp.ArrayND[np.float64]
_dnd_c: onp.ArrayND[np.complex128]
_dnd_n: onp.ArrayND[npc.number]
_l1d_f: list[float]
_l1d_c: list[complex]
_l2d_f: list[list[float]]
_l2d_c: list[list[complex]]
_l3d_f: list[list[list[float]]]
_l3d_c: list[list[list[complex]]]
_llc: LowLevelCallable

_rbf_f1 = RBFInterpolator(_y2d, _d1d_f)
assert_type(_rbf_f1, RBFInterpolator[np.float64, tuple[int]])
assert_type(_rbf_f1(_x2d), onp.ArrayND[np.float64])
assert_type(_rbf_f1.d, onp.Array2D[np.float64])
assert_type(_rbf_f1.d_shape, tuple[int, ...])
assert_type(_rbf_f1.neighbors, int | None)
assert_type(_rbf_f1.powers, onp.Array2D[np.int64])
assert_type(_rbf_f1.__getstate__(), dict[str, Any])

_rbf_c1 = RBFInterpolator(_y2d, _d1d_c)
assert_type(_rbf_c1, RBFInterpolator[np.complex128, tuple[int]])
assert_type(_rbf_c1(_x2d), onp.ArrayND[np.complex128])

_rbf_f2 = RBFInterpolator(_y2d, _d2d_f)
assert_type(_rbf_f2, RBFInterpolator[np.float64, tuple[int, int]])
assert_type(_rbf_f2(_x2d), onp.ArrayND[np.float64])

_rbf_c2 = RBFInterpolator(_y2d, _d2d_c)
assert_type(_rbf_c2, RBFInterpolator[np.complex128, tuple[int, int]])
assert_type(_rbf_c2(_x2d), onp.ArrayND[np.complex128])

assert_type(RBFInterpolator(_y2d, _dnd_f), RBFInterpolator[np.float64])
assert_type(RBFInterpolator(_y2d, _dnd_c), RBFInterpolator[np.complex128])
assert_type(RBFInterpolator(_y2d, _dnd_n), RBFInterpolator[Any])
assert_type(RBFInterpolator(_y2d, _l1d_f), RBFInterpolator[np.float64, tuple[int]])
assert_type(RBFInterpolator(_y2d, _l1d_c), RBFInterpolator[np.complex128, tuple[int]])
assert_type(RBFInterpolator(_y2d, _l2d_f), RBFInterpolator[np.float64, tuple[int, int]])
assert_type(RBFInterpolator(_y2d, _l2d_c), RBFInterpolator[np.complex128, tuple[int, int]])
assert_type(RBFInterpolator(_y2d, _l3d_f), RBFInterpolator[np.float64, tuple[int, int, int]])
assert_type(RBFInterpolator(_y2d, _l3d_c), RBFInterpolator[np.complex128, tuple[int, int, int]])

assert_type(RBFInterpolator(_y2d, _d1d_f, kernel="matern1_2", epsilon=1.0), RBFInterpolator[np.float64, tuple[int]])
assert_type(RBFInterpolator(_y2d, _d1d_f, kernel=_llc, epsilon=1.0, degree=0), RBFInterpolator[np.float64, tuple[int]])
